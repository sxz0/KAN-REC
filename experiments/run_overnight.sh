#!/usr/bin/env bash
# ==============================================================================
# KAN-REC Overnight Final Results Runner
#
# Idempotent / resumable: skips any experiment whose results_seed*.json exists.
# Logs everything to saved/overnight.log and prints a final summary table to
# saved/final_report.txt.
#
# Usage:
#   source .venv/bin/activate
#   nohup bash experiments/run_overnight.sh > saved/overnight_stdout.log 2>&1 &
#
# Options:
#   --dry-run        Print commands without running them
#   --skip-criteo    Skip Criteo CTR re-runs
#   --skip-amazon    Skip Amazon Beauty CE runs
#   --skip-recbole   Skip RecBole external baseline runs
# ==============================================================================

set -u

DRY_RUN=0
SKIP_CRITEO=0
SKIP_AMAZON=0
SKIP_RECBOLE=0

for arg in "$@"; do
  case "$arg" in
    --dry-run)      DRY_RUN=1 ;;
    --skip-criteo)  SKIP_CRITEO=1 ;;
    --skip-amazon)  SKIP_AMAZON=1 ;;
    --skip-recbole) SKIP_RECBOLE=1 ;;
    *) echo "Unknown flag: $arg"; exit 1 ;;
  esac
done

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-.venv/bin/python}"
if [ ! -x "$PYTHON" ]; then
  PYTHON="python3"
fi

mkdir -p saved
LOG="saved/overnight.log"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"
}

run_if_missing() {
  local result_file="$1"
  shift
  if [ -f "$result_file" ]; then
    log "SKIP (exists): $result_file"
    return 0
  fi
  log "RUN: $*"
  if [ "$DRY_RUN" -eq 1 ]; then
    return 0
  fi
  local t0
  t0=$(date +%s)
  if "$@" >> "$LOG" 2>&1; then
    local dt=$(( $(date +%s) - t0 ))
    log "DONE (${dt}s): $result_file"
  else
    local rc=$?
    log "WARN (exit=$rc): failed command for $result_file — continuing"
  fi
}

START_ALL=$(date +%s)
log "======================================================================"
log "KAN-REC Overnight Run started  (PYTHON=$PYTHON, DRY_RUN=$DRY_RUN)"
log "======================================================================"

# ------------------------------------------------------------------------------
# STAGE 1: ML-1M cap=50 CE baselines (seeds 123, 456)
#          (seed 42 done; KAN v2 42/123/456 done in saved/ml1m_cap50_ce_v2/)
#          Est. ~1.5 h on GTX 1650
# ------------------------------------------------------------------------------
log "--- STAGE 1/6: ML-1M cap=50 CE baselines (seeds 123, 456) ---"
for ENC in none sinusoidal bucket; do
  for SEED in 123 456; do
    run_if_missing "saved/ml1m_cap50_ce/ml1m/${ENC}/results_seed${SEED}.json" \
      "$PYTHON" experiments/sequential_rec.py \
        --data-source ml1m --encoder "$ENC" --max-train-per-user 50 \
        --loss ce --epochs 50 --seed "$SEED" \
        --save-dir saved/ml1m_cap50_ce
  done
done

# ------------------------------------------------------------------------------
# STAGE 2: ML-1M cap=50 KAN v2 ablation (seed 42 — isolates time_bias & smooth_reg)
#          Est. ~1 h on GTX 1650
# ------------------------------------------------------------------------------
log "--- STAGE 2/6: ML-1M cap=50 KAN v2 ablation (seed 42) ---"
run_if_missing "saved/ablation_ce_v2_plain/ml1m/kan/results_seed42.json" \
  "$PYTHON" experiments/sequential_rec.py \
    --data-source ml1m --encoder kan --max-train-per-user 50 \
    --loss ce --grid-eps 0.05 --grid-warmup-batches 4 --grid-update-every 0 \
    --epochs 50 --seed 42 --save-dir saved/ablation_ce_v2_plain

run_if_missing "saved/ablation_ce_v2_no_bias/ml1m/kan/results_seed42.json" \
  "$PYTHON" experiments/sequential_rec.py \
    --data-source ml1m --encoder kan --max-train-per-user 50 \
    --loss ce --grid-eps 0.05 --grid-warmup-batches 4 --grid-update-every 0 \
    --smooth-reg 0.01 --epochs 50 --seed 42 --save-dir saved/ablation_ce_v2_no_bias

run_if_missing "saved/ablation_ce_v2_no_smooth/ml1m/kan/results_seed42.json" \
  "$PYTHON" experiments/sequential_rec.py \
    --data-source ml1m --encoder kan --max-train-per-user 50 \
    --loss ce --grid-eps 0.05 --grid-warmup-batches 4 --grid-update-every 0 \
    --time-bias --epochs 50 --seed 42 --save-dir saved/ablation_ce_v2_no_smooth

# ------------------------------------------------------------------------------
# STAGE 3: Amazon Beauty CE full-softmax (3 seeds × 4 encoders)
#          Verifies negative/scope-condition result under the strong CE protocol
#          Est. ~1.5 h on GTX 1650
# ------------------------------------------------------------------------------
if [ "$SKIP_AMAZON" -eq 0 ] && [ -f "data/amazon/reviews_Beauty_5.json.gz" ]; then
  log "--- STAGE 3/6: Amazon Beauty CE (3 seeds x 4 encoders) ---"
  for ENC in none sinusoidal bucket kan; do
    for SEED in 42 123 456; do
      run_if_missing "saved/amazon_beauty_ce/amazon_beauty/${ENC}/results_seed${SEED}.json" \
        "$PYTHON" experiments/sequential_rec.py \
          --data-source amazon --amazon-subset Beauty --encoder "$ENC" \
          --max-train-per-user 10 --loss ce \
          --grid-eps 0.05 --grid-warmup-batches 4 --grid-update-every 0 \
          --smooth-reg 0.01 --time-bias \
          --epochs 50 --seed "$SEED" --save-dir saved/amazon_beauty_ce
    done
  done
else
  log "--- STAGE 3/6: Amazon Beauty CE SKIPPED ---"
fi

# ------------------------------------------------------------------------------
# STAGE 4: Criteo 200k CTR re-run (leakage-free split + BCEWithLogitsLoss + AutoDis)
#          Est. ~45 min on GTX 1650
# ------------------------------------------------------------------------------
if [ "$SKIP_CRITEO" -eq 0 ] && [ -f "data/criteo/train.txt" ]; then
  log "--- STAGE 4/6: Criteo 200k CTR (5 configs x 3 seeds) ---"
  for COMBO in "raw mlp" "raw kan" "kan mlp" "kan kan" "autodis mlp"; do
    set -- $COMBO
    ENC="$1"
    DEEP="$2"
    for SEED in 42 123 456; do
      run_if_missing "saved/criteo_fixed/${ENC}_deep${DEEP}/results_seed${SEED}.json" \
        "$PYTHON" experiments/criteo_ctr.py \
          --data-path data/criteo/train.txt --sample-size 200000 \
          --encoder "$ENC" --deep-type "$DEEP" \
          --batch-size 2048 --epochs 10 --seed "$SEED" \
          --save-dir saved/criteo_fixed
    done
  done
else
  log "--- STAGE 4/6: Criteo CTR SKIPPED ---"
fi

# ------------------------------------------------------------------------------
# STAGE 5: Missing RecBole ML-1M baselines
#          nextitnet seed 456 + core / fearec / lightsans (3 seeds each)
# ------------------------------------------------------------------------------
if [ "$SKIP_RECBOLE" -eq 0 ]; then
  log "--- STAGE 5/6: Missing RecBole ML-1M baselines ---"
  run_if_missing "saved/ml1m/nextitnet/results_seed456.json" \
    "$PYTHON" experiments/recbole_baselines.py \
      --models nextitnet --seeds 456 --dataset ml1m

  for MODEL in core fearec lightsans; do
    for SEED in 42 123 456; do
      run_if_missing "saved/ml1m/${MODEL}/results_seed${SEED}.json" \
        "$PYTHON" experiments/recbole_baselines.py \
          --models "$MODEL" --seeds "$SEED" --dataset ml1m
    done
  done
else
  log "--- STAGE 5/6: RecBole baselines SKIPPED ---"
fi

# ------------------------------------------------------------------------------
# STAGE 6: Final symbolic figures + paired statistical report
# ------------------------------------------------------------------------------
log "--- STAGE 6/6: Symbolic figures & final statistical report ---"
if [ "$DRY_RUN" -eq 0 ]; then
  if [ -f "saved/ml1m_cap50_ce_v2/ml1m/kan/best_kan.pt" ]; then
    "$PYTHON" experiments/symbolic_extraction.py \
      --ckpt saved/ml1m_cap50_ce_v2/ml1m/kan/best_kan.pt --tag ml1m >> "$LOG" 2>&1 || true
  fi
  if [ -f "saved/lastfm_ce/lastfm/kan/best_kan.pt" ]; then
    "$PYTHON" experiments/symbolic_extraction.py \
      --ckpt saved/lastfm_ce/lastfm/kan/best_kan.pt --tag lastfm >> "$LOG" 2>&1 || true
  fi
  "$PYTHON" experiments/analyze_significance.py > saved/final_report.txt 2>&1 || true
  log "Report saved → saved/final_report.txt"
fi

TOTAL=$(( $(date +%s) - START_ALL ))
log "======================================================================"
log "KAN-REC Overnight Run FINISHED in $((TOTAL / 60))m $((TOTAL % 60))s"
log "======================================================================"
