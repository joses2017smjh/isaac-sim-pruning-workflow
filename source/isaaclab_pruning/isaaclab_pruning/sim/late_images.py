"""Images that reach the controller late, as a camera or a driver can do it. A test fault, off by default.

Only the images are late. The robot's own state and the range sensors stay on time.

  delay:N  every image is N cycles old
  stall:N  after cycle N no new image comes, and the last one is given again

and what the image says about itself:

  true  the time, the camera pose and the jaw it was taken with. The gate can see its age
  now   the time, the camera pose and the jaw of now. Nothing says that it is old
"""

from __future__ import annotations

import re
from dataclasses import dataclass

STAMPS = ("true", "now")


@dataclass(frozen=True)
class Capture:
    """When an image was taken and how the tool and the jaw stood then."""

    time_s: float
    tool_pose_wxyz: tuple
    closure_progress: float


@dataclass(frozen=True)
class ImageFault:
    kind: str
    cycles: int
    stamp: str

    @classmethod
    def parse(cls, text):
        """``delay:2:true`` or ``stall:36:now``. ``0`` is no fault."""
        if text == "0":
            return None
        found = re.fullmatch(r"(delay|stall):([1-9]\d{0,3}):(true|now)", text)
        if not found:
            raise ValueError(f"{text!r} is not 0, delay:<cycles>:<true|now> or stall:<cycle>:<true|now>")
        return cls(found[1], int(found[2]), found[3])

    def taken_at(self, cycle):
        """The cycle in which the image of ``cycle`` was taken. Before 0 the robot stood still at its start."""
        return cycle - self.cycles if self.kind == "delay" else min(cycle, self.cycles)


class LateImages:
    """Keeps the images that are still needed. One call for every cycle, the first with the image of the start."""

    def __init__(self, fault, cycle_s):
        self.fault, self.cycle_s = fault, float(cycle_s)
        self.cycle, self.kept = -1, {}

    def __call__(self, rgb, depth, world_from_optical, time_s, tool_pose_wxyz, closure_progress):
        """The image, depth and camera pose the controller is given now, and the ``Capture`` that comes with them."""
        self.cycle += 1
        now = Capture(float(time_s), tuple(float(v) for v in tool_pose_wxyz), float(closure_progress))
        self.kept[self.cycle] = (rgb, depth, world_from_optical, now)
        wanted = self.fault.taken_at(self.cycle)
        for old in [key for key in self.kept if key < wanted]:
            del self.kept[old]
        rgb, depth, taken_from, taken = self.kept[max(0, wanted)]
        if self.fault.stamp == "now":
            return rgb, depth, world_from_optical, now
        if wanted < 0:
            taken = Capture(taken.time_s + wanted * self.cycle_s, taken.tool_pose_wxyz, taken.closure_progress)
        return rgb, depth, taken_from, taken
