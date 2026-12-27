"""C-5：循环防护必须断方向。

真实回边来自 association → tracklets；只撤 tracker → tracklets 不构成保护。
本测试在新子进程里导入 tracker，断言 tracklets 不在 sys.modules 中。
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def test_importing_tracker_does_not_load_tracklets():
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(root / "src") + (os.pathsep + existing if existing else "")
    code = (
        "import sys; import drone_rescue.tracking.tracker; "
        "assert 'drone_rescue.temporal.tracklets' not in sys.modules, "
        "'tracker must not pull in tracklets'"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
