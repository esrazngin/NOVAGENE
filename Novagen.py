"""
novagen.py
==========
Root-level launcher for the Novagen pipeline.

Place this file at the project root (same level as data/ and src/).
Run from anywhere:

    python novagen.py
    python novagen.py --auto-deg
    python novagen.py --deg-method deseq2 --llm
    python novagen.py --help

This launcher exists because Python's import system resolves modules
relative to sys.path, not relative to the current working directory.
Running `python src/main.py` or `python main.py` from the wrong folder
causes ModuleNotFoundError for dataset_diagnostics, deg_method_selector,
and other src/ siblings.

This file uses runpy to execute src/main.py with the correct sys.path
already bootstrapped, so it always works regardless of CWD.
"""
import runpy
import sys
from pathlib import Path

# Absolute path to src/ — works from any CWD on any OS
_src = Path(__file__).resolve().parent / "src"

if not _src.exists():
    print(f"ERROR: src/ directory not found at expected path: {_src}")
    print("Make sure novagen.py is in the project root (alongside src/ and data/).")
    sys.exit(1)

# Inject src/ at the front of sys.path before any imports happen
if str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

# Execute src/main.py as __main__ — all sys.argv is forwarded automatically
runpy.run_path(str(_src / "main.py"), run_name="__main__")