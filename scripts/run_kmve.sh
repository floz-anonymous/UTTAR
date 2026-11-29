#!/bin/bash
# UTTAR on KMVE, end to end. Usage: KMVE=/path/to/KMVE_ROOT UCLIP=/path/to/checkpoints.pt bash scripts/run_kmve.sh
set -euo pipefail
: "${KMVE:?set KMVE to the KMVE dataset folder}"
: "${UCLIP:?set UCLIP to the released Ultrasound-CLIP checkpoints.pt}"
cd "$(dirname "$0")/.."
OUT=${OUT:-runs}
PY=${PY:-python}

$PY uttar/cache_features.py --kmve "$KMVE" --ckpt "$UCLIP" --out $OUT/cache
$PY uttar/train.py --kmve "$KMVE" --patch-cache $OUT/cache --out $OUT/uttar
for S in val test; do
  $PY uttar/infer.py --kmve "$KMVE" --patch-cache $OUT/cache --run $OUT/uttar --split $S
  $PY uttar/render_qa.py --kmve "$KMVE" --pred $OUT/uttar/predictions_$S.jsonl
  $PY uttar/baselines.py --kmve "$KMVE" --ckpt "$UCLIP" --split $S --out $OUT/baselines
  $PY uttar/evaluate.py --kmve "$KMVE" --pred $OUT/uttar/predictions_$S.jsonl \
      --baseline $OUT/baselines/predictions_$S.jsonl --out $OUT/uttar/eval_$S.json
done
