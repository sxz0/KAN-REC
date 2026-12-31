#!/usr/bin/env bash
# Runs the ultra-lean scalar-bias experiment (ALiBi vs KAN bias-only, 10 params)
# across ALL 3 sequential recommendation datasets:
#   - ML-1M cap=50 (3 seeds: 42, 123, 456)
#   - Last.fm-2k   (5 seeds: 42, 123, 456, 789, 2024)
#   - Amazon Beauty (3 seeds: 42, 123, 456)
#
# Usage:
#   source .venv/bin/activate
#   bash experiments/run_bias_only.sh
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-.venv/bin/python}"
mkdir -p saved
LOG="saved/bias_only.log"

run_if_missing() {
  local out="$1"; shift
  if [ -f "$out" ]; then
    echo "[SKIP] $out" | tee -a "$LOG"
    return 0
  fi
  echo "[RUN] $*" | tee -a "$LOG"
  "$@" >> "$LOG" 2>&1 || echo "[WARN] failed: $out" | tee -a "$LOG"
}

echo "=== ML-1M cap=50 (3 seeds) ===" | tee -a "$LOG"
for ENC in alibi kan_bias; do
  for SEED in 42 123 456; do
    run_if_missing "saved/ml1m_cap50_bias/ml1m/${ENC}/results_seed${SEED}.json" \
      "$PYTHON" experiments/sequential_rec.py \
        --data-source ml1m --encoder "$ENC" --max-train-per-user 50 \
        --loss ce --grid-eps 0.05 --grid-warmup-batches 4 --grid-update-every 0 \
        --smooth-reg 0.01 --alibi-slope 0.25 \
        --epochs 50 --seed "$SEED" --save-dir saved/ml1m_cap50_bias
  done
done

echo "=== Last.fm-2k (5 seeds) ===" | tee -a "$LOG"
for ENC in alibi kan_bias; do
  for SEED in 42 123 456 789 2024; do
    run_if_missing "saved/lastfm_bias/lastfm/${ENC}/results_seed${SEED}.json" \
      "$PYTHON" experiments/sequential_rec.py \
        --data-source lastfm --encoder "$ENC" --max-train-per-user 50 \
        --loss ce --grid-eps 0.05 --grid-warmup-batches 4 --grid-update-every 0 \
        --smooth-reg 0.01 --alibi-slope 0.25 \
        --epochs 50 --seed "$SEED" --save-dir saved/lastfm_bias
  done
done

echo "=== Amazon Beauty (3 seeds) ===" | tee -a "$LOG"
for ENC in alibi kan_bias; do
  for SEED in 42 123 456; do
    run_if_missing "saved/amazon_beauty_bias/amazon_beauty/${ENC}/results_seed${SEED}.json" \
      "$PYTHON" experiments/sequential_rec.py \
        --data-source amazon --amazon-subset Beauty --encoder "$ENC" \
        --max-train-per-user 10 --loss ce \
        --grid-eps 0.05 --grid-warmup-batches 4 --grid-update-every 0 \
        --smooth-reg 0.01 --alibi-slope 0.25 \
        --epochs 50 --seed "$SEED" --save-dir saved/amazon_beauty_bias
  done
done

echo "=== Symbolic extraction (bias-only curves) ===" | tee -a "$LOG"
[ -f "saved/ml1m_cap50_bias/ml1m/kan_bias/best_kan_bias.pt" ] && \
  "$PYTHON" experiments/symbolic_extraction.py \
    --ckpt saved/ml1m_cap50_bias/ml1m/kan_bias/best_kan_bias.pt --tag ml1m_bias_only >> "$LOG" 2>&1 || true
[ -f "saved/lastfm_bias/lastfm/kan_bias/best_kan_bias.pt" ] && \
  "$PYTHON" experiments/symbolic_extraction.py \
    --ckpt saved/lastfm_bias/lastfm/kan_bias/best_kan_bias.pt --tag lastfm_bias_only >> "$LOG" 2>&1 || true

echo "=== DONE ===" | tee -a "$LOG"
