#!/usr/bin/env bash
# ============================================================================
#  dermtrust: ONE command for the whole experiment
#
#     cd ~/Downloads/dermtrust
#     caffeinate -i bash run_all.sh
#
#  It will:
#    1. create the Python environment (.venv) the first time, and install packages
#    2. check that the data is in place (and tell you exactly what is missing)
#    3. make the data splits                      (skipped if already done)
#    4. train the two models                      (skipped if already trained)
#    5. extract features for HAM10000, DDI, DDI-2
#    6. compute all results, tables and figures
#    7. pack the numbers, tables, figures and logs into  results.zip
#
#  Safe to re-run: finished steps are reused. DDI / DDI-2 are optional.
# ============================================================================
set -uo pipefail
cd "$(dirname "$0")"
HERE="$(pwd)"

ARCH=${ARCH:-resnet50}
SEED=${SEED:-0}
TRAIN_EXTRA=${TRAIN_EXTRA:-}
EXTRACT_EXTRA=${EXTRACT_EXTRA:-}
OUT=results
[ "$SEED" != "0" ] && OUT=results_seed$SEED
RUN_L=runs/lesion_${ARCH}_s$SEED
RUN_I=runs/image_${ARCH}_s$SEED

mkdir -p $OUT/logs splits runs
LOG=$OUT/logs/console.log
echo "" >> $LOG
exec > >(tee -a $LOG) 2>&1

say()  { echo; echo "==== $*  ($(date +%H:%M:%S))"; }
stop() { echo; echo "!!!! STOPPED: $*"; echo "!!!! Fix the problem above, then run the same command again."; pack; exit 1; }
pack() {
  for S in lesion image; do
    d=runs/${S}_${ARCH}_s$SEED; mkdir -p $OUT/runs/$S
    cp $d/config.json $d/train_log.csv $OUT/runs/$S/ 2>/dev/null
  done
  cp splits/ham_seed$SEED.csv data/ddi_manifest.csv data/ddi2_manifest.csv $OUT/ 2>/dev/null
  rm -f $OUT.zip; zip -qr $OUT.zip $OUT
  echo; echo ">>>> Results packed in:  $HERE/$OUT.zip"
}

say "dermtrust started in $HERE"

# ---------------------------------------------------------------- 1. Python environment
if [ -n "${PY:-}" ]; then
  echo "Using Python from PY=$PY"
else
  if [ ! -x .venv/bin/python ]; then
    say "1. creating the Python environment (first run only, a few minutes)"
    command -v python3 >/dev/null || stop "python3 not found. Install Python 3.12 from https://www.python.org/downloads/"
    python3 -m venv .venv || stop "could not create .venv"
  fi
  PY="$HERE/.venv/bin/python"
  if ! $PY -c "import torch, torchvision, sklearn, pandas, matplotlib, docx, lxml" 2>/dev/null; then
    say "1. installing packages (first run only)"
    $PY -m pip install --upgrade pip -q
    $PY -m pip install -r requirements.txt || stop "package installation failed (check your internet connection)"
  fi
fi
{
  date; uname -a
  $PY -c "import sys; print('python', sys.version)"
  $PY -c "import torch, torchvision; print('torch', torch.__version__, torchvision.__version__); print('cuda', torch.cuda.is_available()); print('mps', torch.backends.mps.is_available())"
  sysctl -n machdep.cpu.brand_string 2>/dev/null; sysctl -n hw.memsize 2>/dev/null
  nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null
} > $OUT/logs/environment.txt 2>&1
grep -E "mps|cuda" $OUT/logs/environment.txt

# ---------------------------------------------------------------- 2. check the data
say "2. checking the data"
HAM_META=$(find data/ham10000 -name "HAM10000_metadata.csv" 2>/dev/null | head -1)
[ -n "$HAM_META" ] || stop "data/ham10000/HAM10000_metadata.csv not found. Put the HAM10000 files in data/ham10000/ (see data/ham10000/PUT_FILES_HERE.txt)"
N_HAM=$(find data/ham10000 -iname "*.jpg" | wc -l | tr -d ' ')
echo "HAM10000: metadata found, $N_HAM .jpg images"
[ "$N_HAM" -ge "${MIN_HAM:-10000}" ] || stop "expected at least 10,015 HAM10000 images in data/ham10000/, found $N_HAM"

EXT_ARGS=()
pick_csv() {  # $1 = folder, $2 = preferred file name
  local f; f=$(find "$1" -name "$2" 2>/dev/null | head -1)
  [ -n "$f" ] || f=$(find "$1" -name "*.csv" 2>/dev/null | head -1)
  echo "$f"
}
for SET in ddi ddi2; do
  [ "$SET" = ddi ] && PREF=ddi_metadata.csv || PREF=final_ddi2_asian_spreadsheet.csv
  META=$(pick_csv data/$SET $PREF)
  N_IMG=$(find data/$SET \( -iname "*.png" -o -iname "*.jpg" -o -iname "*.jpeg" \) 2>/dev/null | wc -l | tr -d ' ')
  if [ -z "$META" ] || [ "$N_IMG" -eq 0 ]; then
    echo "$SET: not found (metadata: ${META:-none}, images: $N_IMG). Skipping $SET; it is optional."
    continue
  fi
  echo "$SET: metadata $META, $N_IMG images"
  $PY scripts/prepare_ddi.py --images data/$SET --meta "$META" --out data/${SET}_manifest.csv \
     || stop "could not read the $SET metadata (see the columns printed above)"
  EXT_ARGS+=(--ext $SET data/${SET}_manifest.csv data/$SET)
done

# ---------------------------------------------------------------- 3. splits
if [ -f splits/ham_seed$SEED.csv ]; then
  say "3. splits already made (splits/ham_seed$SEED.csv)"
else
  say "3. making the data splits"
  $PY scripts/01_make_splits.py --meta "$HAM_META" --images data/ham10000 --out splits/ham_seed$SEED.csv --seed $SEED \
     || stop "making the splits failed"
fi

# ---------------------------------------------------------------- 4. training
for S in lesion image; do
  D=runs/${S}_${ARCH}_s$SEED
  if [ -f $D/best.pt ] && [ -f $D/config.json ]; then
    say "4. $S-split model already trained ($D/best.pt), reusing it"
  else
    say "4. training the $S-split model (20-45 minutes on an Apple M4 Pro)"
    $PY scripts/02_train.py --splits splits/ham_seed$SEED.csv --scheme $S --images data/ham10000 \
        --arch $ARCH --seed $SEED --out $D $TRAIN_EXTRA || stop "training the $S-split model failed"
  fi
done

# ---------------------------------------------------------------- 5. features
for S in lesion image; do
  D=runs/${S}_${ARCH}_s$SEED
  say "5. extracting features ($S-split model)"
  $PY scripts/03_extract.py --splits splits/ham_seed$SEED.csv --scheme $S --images data/ham10000 \
      --arch $ARCH --weights $D/best.pt --out $D/features.npz \
      ${EXT_ARGS[@]+"${EXT_ARGS[@]}"} $EXTRACT_EXTRA || stop "feature extraction failed ($S)"
done

# ---------------------------------------------------------------- 6. analysis + manuscript
say "6. computing results, tables and figures"
$PY scripts/04_analyze.py --run $RUN_L --leaky-run $RUN_I --out $OUT/results --alpha 0.10 --reps 100 \
   || stop "analysis failed"

say "7. done"
pack
