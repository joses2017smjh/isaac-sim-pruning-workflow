"""Isaac sends crash dumps and anonymous usage data to its maker unless it is told not to.

On December 29, 27 dumps left the cluster that way, each with a command line that names the user's folders. Tried with
a crash on purpose and a dead address: without the first switch the reporter tried to send, with it it did not start.
"""

import re
from pathlib import Path

import pytest

HPC = Path(__file__).resolve().parents[1] / "hpc"
STARTS_ISAAC = {path.name for path in (HPC / "inner").glob("*.py") if "AppLauncher(" in path.read_text()}
SCRIPTS = [
    path
    for path in sorted([*HPC.glob("inner/*.sh"), *HPC.glob("slurm/*.sbatch")])
    if any(re.search(rf"^[^#]*inner/{re.escape(name)}", path.read_text(), re.M) for name in STARTS_ISAAC)
]


def test_the_search_finds_the_scripts():
    assert {"render_pruning_workflow.sh", "check_start_pose.sbatch", "smoke_env.sh"} <= {path.name for path in SCRIPTS}


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda path: path.name)
def test_a_script_that_starts_isaac_lets_it_send_nothing(path):
    text = path.read_text()
    assert re.search(r"^[^#]*OMNI_CRASHREPORTER_ENABLED=0", text, re.M)
    assert re.search(r"^[^#]*OMNI_TELEMETRY_DISABLE_ANONYMOUS_DATA=1", text, re.M)
