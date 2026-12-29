"""Runtime safety guard and high-precision helpers for PC-155."""

import json
import os
import pathlib
import sys

sys.dont_write_bytecode = True


def enforce_no_optimize() -> None:
    """Refuse optimized Python execution (-O, -OO, or PYTHONOPTIMIZE)."""
    opt_env = os.environ.get("PYTHONOPTIMIZE", "")
    if (not __debug__) or (opt_env not in ("", "0")):
        sys.stderr.write(
            "ERROR: Optimized Python execution (-O / -OO / PYTHONOPTIMIZE) is refused.\n"
        )
        sys.exit(2)


enforce_no_optimize()

import flint  # noqa: E402
import mpmath  # noqa: E402

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"


def set_precision(dps: int = 80) -> None:
    flint.ctx.dps = dps
    mpmath.mp.dps = dps


def arb_str(x: flint.arb, digits: int = 18) -> str:
    return x.str(digits, radius=False)


def arb_rad_str(x: flint.arb) -> str:
    return f"{float(x.rad()):.3e}"


def load_inputs() -> dict:
    with open(DATA_DIR / "inputs_verified.json", "r", encoding="utf-8") as f:
        return json.load(f)


def write_json_deterministic(path: pathlib.Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    path.write_text(text, encoding="utf-8")
