#!/usr/bin/env bash
# Concise CPU-only InferenceBench demo (M11). No GPU required.
# Run from the InferForge repository root:
#   bash projects/02-inference-bench/examples/demo_cpu.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="$(mktemp -d "${TMPDIR:-/tmp}/inferforge-bench-demo.XXXXXX")"
trap 'rm -rf "$OUT"' EXIT

echo "== inferforge-bench version =="
uv run inferforge-bench version

echo
echo "== inspect (CPU path) =="
uv run inferforge-bench inspect | head -n 40

echo
echo "== CPU synthetic-matmul benchmark =="
uv run inferforge-bench benchmark \
  --workload synthetic-matmul \
  --backend cpu \
  --device cpu \
  --warmup-iterations 2 \
  --measurement-iterations 20 \
  --concurrency 1 \
  --matrix-size 32 \
  --output "$OUT/run.json" \
  --csv "$OUT/run.csv" \
  --csv-mode summary

echo
echo "== report =="
uv run inferforge-bench report "$OUT/run.json"

echo
echo "Artifacts: $OUT/run.json $OUT/run.csv"
echo "Demo complete (CPU-only; not Colab T4 evidence)."
