import importlib.util
import sys
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _source_tree_built() -> bool:
    return any((REPO_ROOT / "deep_symm" / "moe_ep" / f"_C{suffix}").exists() for suffix in EXTENSION_SUFFIXES)


# Native extensions such as deep_symm.moe_ep._C live inside the package, so an unbuilt source tree placed first
# on sys.path would shadow an installed wheel and fail to import them. Prefer the source tree only when it was
# built in place (`setup.py build_ext --inplace`) or when no deep_symm is installed at all.
if str(REPO_ROOT) not in sys.path and (_source_tree_built() or importlib.util.find_spec("deep_symm") is None):
    sys.path.insert(0, str(REPO_ROOT))
