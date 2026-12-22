#!/usr/bin/env bash
# Check a star corrector the agreed way: crux's own measurements (FWHM and
# eccentricity in a 3 × 3 grid, flux kept, dark rings) on M 17 H and the two held-out
# masters (STL-11000M NGC 6188 L, QHY9 NGC 3324 L), in both modes.
#
#   tools/ml/eval_sharpen.sh <run dir with sharpen.onnx> <crux.exe> <scratch dir> <train dir>
# <run dir> also needs model.pt.
# <train dir> holds masters/ and heldout/ (FITS, from `crux dev export-fits`).
set -euo pipefail
RUN=$(realpath "$1"); CRUX=$2; OUT=$3; TRAIN=$4
mkdir -p "$OUT/fits"
HERE=$(cd "$(dirname "$0")" && pwd)
PY="$HERE/../../.local/ml/venv/Scripts/python"
declare -A R=( [m17]=16 [ngc6188]=6 [qhy9]=16 )
declare -A M=(
  [m17]="$TRAIN/masters/M17_masterLight_M 17_H.fits"
  [ngc6188]="$TRAIN/heldout/masterLight_NGC6188_LUMINANCE.fits"
  [qhy9]="$TRAIN/heldout/masterLight_unknown_LUMINANCE.fits"
)
check() {
  local k=$1 m=${M[$1]} c f
  echo "== $k"
  local cp_list=("$m")
  for c in 0 1; do
    "$CRUX" dev denoise "$m" --model "$RUN/sharpen.onnx" --control $c --out "$OUT/${k}_c$c.xisf" > /dev/null 2>&1
    cp_list+=("$OUT/${k}_c$c.xisf")
  done
  for f in "${cp_list[@]}"; do
    printf '  %-14s ' "$(basename "${f%.*}" | cut -c1-14)"
    "$CRUX" info "$f" 2>&1 | grep -o "FWHM [0-9.]* HFR [0-9.]* ecc [0-9.]*" | tr '\n' ' '
    "$CRUX" info "$f" 2>&1 | grep -A3 "regions" | tail -3 | awk '{n = split($0, v, "/"); printf "|"; for (i = 2; i <= n; i++) printf " %s", substr(v[i], 2, 4)}'
    echo
  done
  "$CRUX" dev export-fits "${cp_list[@]}" --out-dir "$OUT/fits" --prefix "${k}_" > /dev/null
  local names=()
  for f in "${cp_list[@]}"; do names+=("$OUT/fits/${k}_$(basename "${f%.*}").fits"); done
  (cd "$HERE" && PYTHONIOENCODING=utf-8 PYTHONWARNINGS=ignore "$PY" starcheck.py "${names[@]}" --r ${R[$k]} | tail -2)
}
# Side by side, printed in order.
for k in m17 ngc6188 qhy9; do check $k > "$OUT/$k.txt" 2>&1 & done
wait
cat "$OUT"/{m17,ngc6188,qhy9}.txt
(cd "$HERE" && PYTHONIOENCODING=utf-8 PYTHONWARNINGS=ignore "$PY" faint_kept.py --runs "$RUN" --masters "${M[ngc6188]}" "${M[qhy9]}" "${M[m17]}" --fwhm "$TRAIN/fwhm.json")
