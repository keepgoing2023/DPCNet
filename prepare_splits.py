"""Root-level wrapper for the dataset split helper."""

import importlib.util
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
CODE_DIR = ROOT_DIR / "slurpp"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

_SPEC = importlib.util.spec_from_file_location(
    "_nr_iqa_prepare_splits", CODE_DIR / "prepare_splits.py"
)
_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_MODULE)
main = _MODULE.main


if __name__ == "__main__":
    main()
