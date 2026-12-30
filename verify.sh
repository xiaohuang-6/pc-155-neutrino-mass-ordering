#!/usr/bin/env bash
set -euo pipefail

# Refuse optimized Python environments immediately
if [ "${PYTHONOPTIMIZE:-0}" != "0" ] && [ -n "${PYTHONOPTIMIZE:-}" ]; then
  echo "ERROR: PYTHONOPTIMIZE=${PYTHONOPTIMIZE} is refused." >&2
  exit 2
fi

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

# Clean any stray bytecode before verification
find "$ROOT" \( -name "*.pyc" -o -name "*.pyo" -o -name "__pycache__" \) -exec rm -rf {} + 2>/dev/null || true

MODE="${1:-verify}"

echo "=== [1/7] Running Theorem 1..5 (SymPy + 80-dps python-flint Arb + mpmath) ==="
python3 -B scripts/prove_theorem_1.py
python3 -B scripts/prove_theorem_2.py
python3 -B scripts/prove_theorem_3.py
python3 -B scripts/prove_theorem_4.py
python3 -B scripts/prove_theorem_5.py

echo "=== [2/7] Compiling and running zero-dependency ISO C++17 cross-check ==="
g++ -std=c++17 -O2 -Wall -Wextra -Werror cpp/crosscheck.cpp -o cpp/crosscheck
./cpp/crosscheck > data/cpp_crosscheck.json
cat data/cpp_crosscheck.json

echo "=== [3/7] Running dynamic primary-source printed-PDF audit ==="
python3 -B scripts/audit_literature.py

echo "=== [4/7] Manifest build/check ==="
if [ "$MODE" = "build" ]; then
  python3 -B scripts/build_manifest.py build
else
  python3 -B scripts/build_manifest.py check
fi

echo "=== [5/7] Running 35-test adversarial tamper suite ==="
python3 -B scripts/tamper_tests.py

echo "=== [6/7] Running Python -O / PYTHONOPTIMIZE=1 refusal probes ==="
set +e
python3 -O scripts/prove_theorem_1.py >/dev/null 2>&1
RC_O=$?
PYTHONOPTIMIZE=1 python3 scripts/prove_theorem_2.py >/dev/null 2>&1
RC_OPT=$?
set -e
if [ "$RC_O" -ne 2 ] || [ "$RC_OPT" -ne 2 ]; then
  echo "ERROR: optimize refusal failed (RC_O=$RC_O, RC_OPT=$RC_OPT)" >&2
  exit 1
fi
echo "OPTIMIZE REFUSAL PASS (RC_O=$RC_O, RC_OPT=$RC_OPT)."

echo "=== [7/7] Cleaning binary & running hygiene/leak/math check ==="
rm -f cpp/crosscheck
python3 -B scripts/check_hygiene.py

echo "PC-155 VERIFY.SH COMPLETE: ALL GATES PASSED."
