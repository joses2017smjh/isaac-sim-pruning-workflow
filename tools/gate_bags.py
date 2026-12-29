#!/usr/bin/env python3
"""Recorded runs as regression tests of the safety gate: a few bags, replayed through the C++ node in CI.

  scan    for each limit of the gate, find the recorded run that notices the smallest change of it (no ROS)
  write   write the chosen runs, and two with injected faults, as MCAP bags with the verdict of every cycle
  check   start the gate node, publish each bag's messages, and compare every verdict with the one in the bag. It
          also takes the bag that a live run records of itself (``gate_bag`` in the run's folder)

A bag holds the messages the gate receives and, on ``/pruning/regression/verdict``, what it decided when the bag was
written. ``check`` fails on any verdict that is not the same and names the bag and the cycle. The gate is started with
its own default limits, so a changed default is noticed. A change that is wanted needs new bags: run ``write`` again
and commit them with the reason.

``write`` and ``check`` need ROS 2 and the built packages. No image, mesh or texture is in a bag.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import gzip
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "source/isaaclab_pruning"))
import gate_replay  # noqa: E402

from isaaclab_pruning.task.jaw_reading import JawReadingConfig  # noqa: E402
from isaaclab_pruning.task.safety_gate import MINIMUM_CLEARANCE_M, SafetyGateReference  # noqa: E402

BAGS = ROOT / "ros2/pruning_sil_cpp/test/bags"
VERDICT_TOPIC, CASE_TOPIC = "/pruning/regression/verdict", "/pruning/regression/case"
#: The gate's limits as ROS parameters, with the values it starts with.
LIMITS = {
    "minimum_clearance_m": MINIMUM_CLEARANCE_M,
    "mouth_position_tolerance_m": 0.008,
    "alignment_tolerance_deg": 15.0,
    "max_branch_radius_m": 0.012,
    "vision_max_age_s": 0.25,
    "hazard_contact_force_n": 5.0,
}
STEPS = (0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 0.50)
#: Cycles kept before and after the one a bag is about.
BEFORE, AFTER = 25, 10


def verdicts(records, limits=None, *, ranges=False, per_sensor=None):
    """What the gate says on each record, by the Python reference with the node's own rule on the jaw."""
    limits = {**LIMITS, **(limits or {})}
    first = records[0]
    config = dataclasses.replace(
        gate_replay.demo_config(first["target"]["id"]),
        **{name: limits[name] for name in LIMITS if name not in ("minimum_clearance_m", "hazard_contact_force_n")},
    )
    options = {} if per_sensor is None else {"tof_sensor_missing_frames": per_sensor}
    gate = SafetyGateReference(
        config,
        minimum_clearance_m=limits["minimum_clearance_m"],
        jaw_reading=JawReadingConfig(centre_max_m=0.008) if ranges else None,
        **options,
    )
    gate.missing = gate_replay.seeded_missing(first)
    jaw, out = 0.0, []
    for record in records:
        cycle = gate_replay.cycle_of(record, ranges_key="jaw_ranges" if ranges else None)
        touched = float(record["contact_force_n"]) > limits["hazard_contact_force_n"]
        observation = dataclasses.replace(cycle.observation, hazard_contact=touched)
        held = bool(record.get("operator_hold"))
        said = gate.step(dataclasses.replace(cycle, observation=observation, operator_hold=held))
        passed, reason, latched, may_close = said.passed, said.reason, said.latched_reason, said.closure_authorized
        if passed:
            wanted = float(record["proposal"]["closure_progress"])
            if wanted > jaw and not may_close:
                passed, may_close = False, False
                reason = latched = gate.latched_reason = gate_replay.CLOSURE_WITHOUT_READY_GATE
            else:
                jaw = wanted
        out.append({"passed": passed, "reason": reason, "latched_reason": latched, "closure_authorized": may_close})
    return out


def first_difference(mine, theirs):
    return next((index for index, (a, b) in enumerate(zip(mine, theirs, strict=True)) if a != b), None)


def read_captures(path):
    captures = {}
    with gzip.open(path, "rt") as lines:
        for line in lines:
            record = json.loads(line)
            captures.setdefault(record["capture"], []).append(record)
    return captures


def _notices(item):
    """For one capture: the smallest step of each limit, down and up, that changes a verdict, and where."""
    name, records = item
    as_is, out = verdicts(records), {}
    for limit, value in LIMITS.items():
        for sign, direction in ((-1, "lower"), (1, "higher")):
            changed = lambda step, limit=limit, value=value, sign=sign: first_difference(  # noqa: E731
                as_is, verdicts(records, {limit: value * (1 + sign * step)})
            )
            if changed(STEPS[-1]) is None:
                continue
            for step in STEPS:
                where = changed(step)
                if where is not None:
                    out[f"{limit} {direction}"] = [step, where]
                    break
    return name, out


def scan(cycles, jobs=4):
    with ProcessPoolExecutor(jobs) as pool:
        found = dict(pool.map(_notices, sorted(read_captures(cycles).items()), chunksize=4))
    best = {}
    for name, noticed in found.items():
        for limit, (step, where) in noticed.items():
            if limit not in best or (step, name) < (best[limit]["step"], best[limit]["capture"]):
                best[limit] = {"step": step, "capture": name, "cycle": where}
    return {"captures": len(found), "steps": STEPS, "best": dict(sorted(best.items()))}


def window(records, cycle):
    return copy.deepcopy(records[max(0, cycle - BEFORE) : cycle + AFTER])


# --------------------------------------------------------------------------------------------- the bags
def blank(record, left=True, right=True):
    """The record with one range sensor, or both, seeing nothing."""
    if left:
        record["tof_left"] = [None] * len(record["tof_left"])
    if right:
        record["tof_right"] = [None] * len(record["tof_right"])


def dead_left(records):
    """Blind for one cycle less than the limit, back, and then blind for as many as the limit."""
    for index in (3, 4, 5, 9, 10, 11, 12):
        blank(records[index], right=False)


def dead_both(records):
    for index in (3, 4, 5, 9, 10, 11, 12):
        blank(records[index])


def old_picture(records):
    for index, seconds in ((4, 0.24), (8, 0.26)):
        records[index]["target"]["vision_time_s"] = records[index]["stamp_ns"] / 1e9 - seconds


def thick_branch(records):
    for index, radius in ((4, 0.0119), (8, 0.0121)):
        records[index]["target"]["radius_m"] = radius


def slanted_branch(records):
    """Where the jaw may close: the branch 14.8 and then 15.2 degrees from square to it."""
    import numpy as np

    ready = [index for index, verdict in enumerate(verdicts(records)) if verdict["closure_authorized"]]
    for index, degrees in zip(ready[:2], (14.8, 15.2), strict=True):
        target = records[index]["target"]
        closing = np.asarray(gate_replay.cycle_of(records[index]).observation.cutter_closing_axis_w)
        across = np.asarray(target["axis"]) - np.dot(target["axis"], closing) * closing
        across /= np.linalg.norm(across)
        angle = np.radians(degrees)
        target["axis"] = [float(v) for v in np.sin(angle) * closing + np.cos(angle) * across]


def person_holds(records):
    records[6]["operator_hold"] = True


#: name -> (what it shows, what is done to the approach). Recorded runs come nowhere near these limits.
INJECTED = {
    "injected_left_sensor_dead": ("one range sensor blind for 3 cycles, then for 4", dead_left),
    "injected_both_sensors_dead": ("both range sensors blind for 3 cycles, then for 4", dead_both),
    "injected_old_picture": ("a picture 0.24 s old, then one 0.26 s old", old_picture),
    "injected_thick_branch": ("a branch of 11.9 mm radius, then of 12.1 mm", thick_branch),
    "injected_slanted_branch": ("a branch 14.8 degrees from square, then 15.2", slanted_branch),
    "injected_person_holds": ("a person's hold for one cycle, which has to last", person_holds),
}


def start_of(record):
    """What the node is started with. The gate's limits are not in it, on purpose."""
    keys = ("target", "mouth_offset_tool_m", "closing_axis_tool", "prior_cut_phase", "prior_detached")
    return {**{key: record[key] for key in keys}, "missing": gate_replay.seeded_missing(record)}


def write_bag(path, name, about, source, records, ranges=False):
    """One MCAP bag, stamped with the recorded times."""
    import rosbag2_py
    import validate_safety_gate as harness
    from pruning_sil_msgs.msg import OperatorHold
    from rclpy.serialization import serialize_message
    from std_msgs.msg import String

    topics = {
        "tof_left": ("/pruning/tof/left/range_image", "sensor_msgs/msg/Image"),
        "tof_right": ("/pruning/tof/right/range_image", "sensor_msgs/msg/Image"),
        "tool_pose": ("/pruning/tool_pose", "geometry_msgs/msg/PoseStamped"),
        "contact": ("/pruning/contact/wrench", "geometry_msgs/msg/WrenchStamped"),
        "target": ("/pruning/perception/target", "pruning_sil_msgs/msg/TargetEstimate"),
        "proposal": ("/pruning/proposed/proposal", "pruning_sil_msgs/msg/ControllerProposal"),
        "jaw_ranges": ("/pruning/jaw/ranges", "pruning_sil_msgs/msg/JawRanges"),
        "operator_hold": ("/pruning/operator/hold", "pruning_sil_msgs/msg/OperatorHold"),
    }
    config = path.parent / "zstd.yaml"
    config.write_text('compression: "Zstd"\ncompressionLevel: "Slowest"\n')
    writer = rosbag2_py.SequentialWriter()
    writer.open(
        rosbag2_py.StorageOptions(uri=str(path), storage_id="mcap", storage_config_uri=str(config)),
        rosbag2_py.ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"),
    )
    for topic, kind in [*topics.values(), (VERDICT_TOPIC, "std_msgs/msg/String"), (CASE_TOPIC, "std_msgs/msg/String")]:
        writer.create_topic(rosbag2_py.TopicMetadata(name=topic, type=kind, serialization_format="cdr"))
    said = verdicts(records, ranges=ranges)
    case = {"name": name, "about": about, "source": source, "start": start_of(records[0]), "jaw_reading": ranges}
    writer.write(CASE_TOPIC, serialize_message(String(data=json.dumps(case))), records[0]["stamp_ns"])
    for record, verdict in zip(records, said, strict=True):
        messages = harness.cycle_messages(record)
        if ranges:
            messages["jaw_ranges"] = harness.ranges_message(record)
        if record.get("operator_hold"):
            hold = OperatorHold()
            hold.header.stamp = harness.to_time(record["stamp_ns"])
            hold.hold = True
            # The hold goes first: the gate decides when a cycle's other messages are complete.
            messages = {"operator_hold": hold, **messages}
        for key, message in messages.items():
            writer.write(topics[key][0], serialize_message(message), record["stamp_ns"])
        text = json.dumps({"index": record["index"], **verdict})
        writer.write(VERDICT_TOPIC, serialize_message(String(data=text)), record["stamp_ns"])
    del writer
    config.unlink()
    stop = next((v["reason"] for v in said if not v["passed"]), None)
    return {"name": name, "about": about, "source": source, "cycles": len(records), "first_stop": stop}


LIVE = "a live run"


def as_verdict(decision):
    return {
        "passed": decision.passed,
        "reason": decision.reason or None,
        "latched_reason": decision.latched_reason or None,
        "closure_authorized": decision.closure_authorized,
    }


def case_of_live_run(name, config):
    """How the gate was started, from the settings the simulator sent at the start of the run."""
    start = {
        "target": {"id": config["target_id"]},
        "mouth_offset_tool_m": config["mouth_offset_tool_m"],
        "closing_axis_tool": config["closing_axis_tool"],
        "prior_cut_phase": "approach",
        "prior_detached": False,
        "missing": 0,
    }
    return {
        "name": name,
        "about": LIVE,
        "source": name,
        "start": start,
        "jaw_reading": bool((config.get("jaw_reading") or {}).get("enabled")),
        "config": config,
    }


def without_gaps(cycles, topics):
    """The cycles the bag has in full. A recorder may start late or stop early, and must not have missed one between."""
    whole = [len(cycle["messages"]) == len(topics) and "verdict" in cycle for cycle in cycles]
    if True not in whole:
        raise ValueError("the bag has no complete cycle")
    first, last = whole.index(True), len(whole) - whole[::-1].index(True)
    if not all(whole[first:last]):
        raise ValueError(f"the bag has a gap: cycle {whole.index(False, first)} of {len(whole)} is not complete")
    return cycles[first:last], len(cycles) - (last - first)


def read_bag(path):
    """``(case, cycles)``: each cycle is its time, its messages in order, and the verdict it had."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(path), storage_id="mcap"),
        rosbag2_py.ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"),
    )
    kinds = {topic.name: get_message(topic.type) for topic in reader.get_all_topics_and_types()}
    live = CASE_TOPIC not in kinds
    case, cycles, published = None, {}, set()
    while reader.has_next():
        topic, data, stamp = reader.read_next()
        message = deserialize_message(data, kinds[topic])
        if topic == "/pruning/controller/config":
            config = json.loads(message.data)
            if "target_id" in config:
                case = case_of_live_run(Path(path).parent.name, config)
            continue
        if topic.startswith("/pruning/gated/"):
            continue
        if topic != "/pruning/operator/hold" and topic not in (CASE_TOPIC, VERDICT_TOPIC, "/pruning/safety/decision"):
            published.add(topic)
        if live:
            # A live bag is stamped with the clock on the wall. A cycle is told by the time in its messages.
            header = message.observation_stamp if hasattr(message, "observation_stamp") else message.header.stamp
            stamp = header.sec * 1_000_000_000 + header.nanosec
            if topic == "/pruning/safety/decision":
                cycle = cycles.setdefault(stamp, {"stamp_ns": stamp, "messages": []})
                cycle["verdict"] = {"index": stamp // 100_000_000 - 1, **as_verdict(message)}
                continue
        if topic == CASE_TOPIC:
            case = json.loads(message.data)
            continue
        cycle = cycles.setdefault(stamp, {"stamp_ns": stamp, "messages": []})
        if topic == VERDICT_TOPIC:
            cycle["verdict"] = json.loads(message.data)
        else:
            cycle["messages"].append((topic, message))
    cycles = [cycles[stamp] for stamp in sorted(cycles)]
    if live:
        cycles, case["cycles_not_complete"] = without_gaps(cycles, published)
    return case, cycles


def activate(node):
    """Take a managed gate through configure and activate. Until then it is silent."""
    import rclpy
    from lifecycle_msgs.msg import Transition
    from lifecycle_msgs.srv import ChangeState

    client = node.create_client(ChangeState, "/pruning_safety_gate_manager/change_state")
    if not client.wait_for_service(timeout_sec=20):
        raise SystemExit("the managed gate did not come up")
    for transition in (Transition.TRANSITION_CONFIGURE, Transition.TRANSITION_ACTIVATE):
        future = client.call_async(ChangeState.Request(transition=Transition(id=transition)))
        rclpy.spin_until_future_complete(node, future, timeout_sec=20)
        if not (future.done() and future.result().success):
            raise SystemExit("the managed gate refused to start")
    node.destroy_client(client)


def replay_bag(path, executable, node, extra=()):
    """Every cycle of one bag through a fresh gate node. Returns the cycles whose verdict is not the recorded one."""
    import subprocess

    import validate_safety_gate as harness
    from pruning_sil_msgs.msg import OperatorHold

    case, cycles = read_bag(path)
    start = case["start"]
    options, config = {}, case.get("config", {})
    if case["jaw_reading"]:
        stated = config.get("jaw_reading") or {"centre_max_m": 0.008}
        options["jaw_reading"] = JawReadingConfig(**{key: v for key, v in stated.items() if key != "enabled"})
    if config.get("tof_sensor_missing_frames") is not None:
        options["tof_sensor_missing_frames"] = config["tof_sensor_missing_frames"]
    managed = Path(executable).name.startswith("managed_")
    original = subprocess.Popen

    def started(command, **kw):
        # The harness builds the command line; a change goes at its end, where it wins.
        process = original([*command, *extra], **kw)
        if managed:
            activate(node)
        return process

    node.reset()
    harness.subprocess.Popen = started
    try:
        gate = harness.start_gate(executable, start, input_timeout_s=5.0, initial_missing=start["missing"], **options)
    finally:
        harness.subprocess.Popen = original
    publishers = {publisher.topic_name: publisher for publisher in (*node.pubs.values(), node.ranges_pub)}
    hold_topic = "/pruning/operator/hold"
    # The gate asks for a kept message, so that a hold sent before it starts still counts. A sender that outlived its
    # bag would therefore hold the next bag's gate as well.
    kept = harness.QoSProfile(
        history=harness.QoSHistoryPolicy.KEEP_LAST,
        depth=1,
        reliability=harness.QoSReliabilityPolicy.RELIABLE,
        durability=harness.QoSDurabilityPolicy.TRANSIENT_LOCAL,
    )
    hold = publishers[hold_topic] = node.create_publisher(OperatorHold, hold_topic, kept)
    changed = []
    try:
        ready = lambda: node.connected(need_ranges=case["jaw_reading"])  # noqa: E731
        if not node.spin_until(ready, 30.0):
            raise RuntimeError(f"{path.name}: the gate did not start: {harness.stop_gate(gate)[1]}")
        node.spin_until(lambda: False, harness.SETTLE_S)
        for cycle in cycles:
            for topic, message in cycle["messages"]:
                publishers[topic].publish(message)
                if topic == hold_topic:
                    node.spin_until(lambda: False, 0.1)
            stamp = cycle["stamp_ns"]
            node.spin_until(lambda stamp=stamp: stamp in node.decisions, 8.0)
            said, expected = node.decisions.get(stamp), dict(cycle["verdict"])
            index = expected.pop("index")
            got = None
            if said is not None:
                got = as_verdict(said)
            if got != expected:
                changed.append({"cycle": index, "expected": expected, "got": got})
    finally:
        harness.stop_gate(gate)
        node.destroy_publisher(hold)
    left_out = case.get("cycles_not_complete", 0)
    return {"bag": path.name, "cycles": len(cycles), "left_out": left_out, "changed": changed}


def in_words(verdict):
    if verdict is None:
        return "no answer"
    if not verdict["passed"]:
        return f"stop ({verdict['reason']})"
    return "go, and the jaw may close" if verdict["closure_authorized"] else "go"


def check(folder, executable, extra=()):
    import rclpy
    import validate_safety_gate as harness

    folder = Path(folder)
    one = (folder / "metadata.yaml").is_file()
    bags = [folder] if one else sorted(path for path in folder.iterdir() if path.is_dir())
    if not bags:
        raise SystemExit(f"no bags in {folder}")
    rclpy.init()
    node, rows = harness.Harness(), []
    try:
        for bag in bags:
            row = replay_bag(bag, executable, node, extra)
            rows.append(row)
            if row["changed"]:
                first = row["changed"][0]
                print(
                    f"CHANGED {row['bag']} at cycle {first['cycle']}: was {in_words(first['expected'])}, "
                    f"now {in_words(first['got'])} ({len(row['changed'])} of {row['cycles']} cycles differ)"
                )
            else:
                left_out = f", {row['left_out']} at its ends not complete" if row["left_out"] else ""
                print(f"same    {row['bag']}: {row['cycles']} cycles{left_out}")
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return rows


def ready_before_closing(records):
    """The first cycle from which the jaw may close and has not started to."""
    for index, (record, verdict) in enumerate(zip(records, verdicts(records), strict=True)):
        if verdict["closure_authorized"] and not float(record["proposal"]["closure_progress"]):
            return index
    raise ValueError("this run never gets ready to close")


def first_stop(captures, reason):
    """The first run, by name, that stops for this reason after enough cycles to fill a bag."""
    for name in sorted(captures):
        said = verdicts(captures[name])
        stop = next((k for k, verdict in enumerate(said) if not verdict["passed"]), 0)
        if stop >= BEFORE and said[stop]["reason"] == reason:
            return name, stop
    raise ValueError(f"no run stops for {reason}")


def cases(captures, best, whole, live):
    """name -> (about, source, records, whether the jaw's ranges are in it)."""
    out, seen = {}, {}
    for limit, row in best.items():
        source, cycle = row["capture"], row["cycle"]
        name = next((n for n, (s, c) in seen.items() if s == source and abs(c - cycle) < AFTER), None)
        if name:
            out[name] = (f"{out[name][0]}, {limit}", *out[name][1:])
            continue
        name = f"near_{limit.replace(' ', '_')}"
        seen[name] = (source, cycle)
        out[name] = (f"notices {limit}", source, window(captures[source], cycle), False)
    for name, about, reason in (
        ("tracker_lost", "the tracker loses the spur", "vision_invalid"),
        ("cut_pose_lost", "the cut pose is lost while the jaw closes", "gate_lost_during_closure"),
    ):
        source, stop = first_stop(captures, reason)
        out[name] = (about, source, window(captures[source], stop), False)
    out["whole_run"] = ("a whole run: approach, cut, release, return", whole, captures[whole], False)
    for name, (about, change) in INJECTED.items():
        first = ready_before_closing(captures[whole]) - 4 if change is slanted_branch else 0
        records = copy.deepcopy(captures[whole][first : first + 16])
        change(records)
        out[name] = (about, f"{whole}, changed by hand", records, False)
    out["other_wood_in_the_jaw"] = ("the jaw's own ranges refuse the cut", *live, True)
    return out


def live_records(run):
    """A live run with the jaw's range sensor, rebuilt with the readings the gate was sent, around its stop."""
    import export_gate_parity
    import score_jaw_reading_live as live

    report = json.loads((run / "report.json").read_text())
    frames = json.loads((run / "frames.json").read_text())["frames"]
    records, _, _ = export_gate_parity.capture_cycles(run)
    trace = live.gate_trace(report, frames)[1:]  # the preview has a reading and no cycle
    joined = [{**record, "jaw_ranges": reading} for record, (_, _, _, reading) in zip(records, trace, strict=True)]
    stop = next(k for k, verdict in enumerate(verdicts(joined, ranges=True)) if not verdict["passed"])
    return str(run.relative_to(ROOT)) if run.is_relative_to(ROOT) else run.name, window(joined, stop)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("scan")
    one.add_argument("--cycles", type=Path, required=True, help="cycles_all.jsonl.gz from export_gate_parity.py")
    one.add_argument("--jobs", type=int, default=4)
    one.add_argument("--output", type=Path, required=True)
    one = sub.add_parser("write")
    one.add_argument("--cycles", type=Path, required=True)
    one.add_argument("--scan", type=Path, required=True)
    one.add_argument("--whole", required=True, help="the capture that is kept as a whole run")
    one.add_argument("--live-run", type=Path, required=True, help="a run with the jaw's range sensor")
    one.add_argument("--output", type=Path, default=BAGS)
    one = sub.add_parser("check")
    one.add_argument("--gate", required=True, help="the installed safety_gate_node, or the managed one")
    one.add_argument("--bags", type=Path, default=BAGS)
    one.add_argument("--set", nargs="*", default=[], metavar="NAME:=VALUE", help="start the gate with a changed limit")
    one.add_argument("--expect-change", action="store_true", help="fail when no verdict differs")
    one.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.command == "scan":
        args.output.write_text(json.dumps(scan(args.cycles, args.jobs), indent=1) + "\n")
        return 0
    if args.command == "write":
        if args.output.exists():
            raise SystemExit(f"{args.output} exists")
        args.output.mkdir(parents=True)
        best = json.loads(args.scan.read_text())["best"]
        table = [
            write_bag(args.output / name, name, *case)
            for name, case in cases(read_captures(args.cycles), best, args.whole, live_records(args.live_run)).items()
        ]
        (args.output / "bags.json").write_text(json.dumps({"schema_version": 1, "bags": table}, indent=1) + "\n")
        print(json.dumps(table, indent=1))
        return 0
    extra = [part for value in args.set for part in ("-p", value)]
    rows = check(args.bags, args.gate, extra)
    if args.output:
        args.output.write_text(json.dumps({"set": args.set, "bags": rows}, indent=1) + "\n")
    changed = any(row["changed"] for row in rows)
    if args.expect_change:
        print("a changed limit is noticed" if changed else "NOTHING NOTICED THE CHANGE")
        return not changed
    print("a verdict changed" if changed else f"{len(rows)} bags, every verdict as recorded")
    return changed


if __name__ == "__main__":
    sys.exit(main())
