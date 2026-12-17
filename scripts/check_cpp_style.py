#!/usr/bin/env python3
"""Check Google formatting and compatible ROS cpplint rules."""
import importlib.util
from pathlib import Path
import subprocess
root = Path(__file__).resolve().parents[1]
files = sorted(str(path) for directory in ("include", "src", "test")
               for path in (root / directory).iterdir()
               if path.suffix in (".h", ".cc"))
subprocess.run(["clang-format", "--dry-run", "--Werror", "--style=file", *files],
               cwd=root, check=True)
spec = importlib.util.find_spec("ament_cpplint")
if spec is None:
    raise SystemExit("Source the ROS workspace to locate ament_cpplint")
linter = Path(spec.origin).parent / "cpplint.py"
subprocess.run(["python3", str(linter), "--root=" + str(root.parent),
                "--filter=-legal/copyright,-build/c++11,-runtime/references",
                *files], cwd=root, check=True)
