#!/bin/bash
# Additional analyses of the author response, after scripts/run_kmve.sh.
# Usage: KMVE=... UCLIP=... DDTI=/path/to/DDTI BUSBRA=/path/to/BUS-BRA bash scripts/run_rebuttal.sh
set -euo pipefail
: "${KMVE:?}" "${UCLIP:?}"
cd "$(dirname "$0")/.."
OUT=${OUT:-runs}; PY=${PY:-python}; R=$OUT/uttar

# colour-Doppler content and per-study flags (R3-C2)
$PY scripts/check_doppler.py --kmve "$KMVE" --per-study $OUT/doppler.json
# verifier analyses: recall/FNR, Auto Hall. with CIs, coverage, thresholds, abstention, propagation, tail AUPRC
$PY uttar/analysis.py --kmve "$KMVE" --pred $R/predictions_test.jsonl --val $R/predictions_val.jsonl \
    --doppler $OUT/doppler.json --out $R/analysis_test.json
# inference with validation-tuned per-slot thresholds and the three-way (Uncertain) mode
$PY uttar/infer.py --kmve "$KMVE" --patch-cache $OUT/cache --run $R --split test --thresholds $R/thresholds.json
# direct multi-label classifiers over the same Z_v (R1-W5, R3-W3)
for H in pooled slotquery; do
  $PY uttar/mlc.py --kmve "$KMVE" --patch-cache $OUT/cache --run $R --head $H --out $OUT/mlc_$H \
      --uttar-pred "$R/predictions_{split}.jsonl"
done
$PY uttar/mlc.py --kmve "$KMVE" --patch-cache $OUT/cache --run $R --head slotquery --cons --out $OUT/mlc_slotquery_cons \
    --uttar-pred "$R/predictions_{split}.jsonl"
for M in mlc_pooled mlc_slotquery mlc_slotquery_cons; do
  $PY uttar/analysis.py --kmve "$KMVE" --pred $OUT/$M/predictions_test.jsonl --planned-only --out $OUT/$M/analysis_test.json
done
# external labelled sets (R1-W1, R1-W4)
if [ -n "${DDTI:-}" ]; then
  $PY uttar/external.py --kmve "$KMVE" --patch-cache $OUT/cache --ckpt "$UCLIP" --run $R --dataset ddti --root "$DDTI" --out $OUT/ddti_zeroshot.json
  for S in 0 1 2; do
    $PY uttar/external.py --kmve "$KMVE" --patch-cache $OUT/cache --ckpt "$UCLIP" --run $R --dataset ddti --root "$DDTI" --finetune --seed $S --out $OUT/ddti_ft_$S.json
  done
fi
if [ -n "${BUSBRA:-}" ]; then
  $PY uttar/external.py --kmve "$KMVE" --patch-cache $OUT/cache --ckpt "$UCLIP" --run $R --dataset busbra --root "$BUSBRA" --out $OUT/busbra_zeroshot.json
fi
# side questions (R1-W4): retrain with the two side questions added to the schema
# UTTAR_SIDE=1 $PY uttar/train.py --kmve "$KMVE" --patch-cache $OUT/cache --out $OUT/uttar_side
