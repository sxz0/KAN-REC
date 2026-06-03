# KAN-REC

**Interpretable Feature-Based Recommendation via Kolmogorov-Arnold Numerical Encoders**

> Research paper implementation targeting RecSys / CIKM / SIGIR 2026.

---

## Overview

KAN-REC replaces the discretization-based numerical feature encoders used in modern recommender systems with **continuous, learnable B-splines** (Kolmogorov-Arnold Networks). Unlike AutoDis, which still requires a bucketing step, a KAN edge is a native univariate mapping `φ: ℝ → ℝᵈ` — no buckets, no approximation, directly plottable after training.

The same mechanism is applied to temporal gaps in sequential recommendation, replacing TiSASRec's fixed bucket/sinusoidal encoding with a learned decay curve `ψ(Δt)` that reveals how user interest attenuates over time.

```
Input fields
  ├─ Categorical  →  standard embedding lookup        (unchanged)
  ├─ Numerical    →  KAN numerical encoder  φ(x)      [Phase 1]
  └─ Temporal     →  KAN time encoder       ψ(Δt)     [Phase 2]
           │
     Concatenate  →  flat feature vector
           │
     KAN interaction layer  (EfficientKAN, 1-2 layers) [Phase 3]
           │
     Prediction head  →  ŷ
           │
  [post-training]  Prune + symbolic fit  →  closed-form scoring rule  [Phase 4]
```

---

## Key Contributions

| # | Contribution | Status |
|---|---|---|
| 1 | **KAN numerical encoder** — continuous, discretization-free numerical embedding for CTR | Done |
| 2 | **KAN time encoder** — learnable spline over Δt replacing TiSASRec bucketing | Done |
| 3 | **KAN interaction layer** — EfficientKAN deep component in DeepFM | Done |
| 4 | **Symbolic extraction** — closed-form scoring rules from trained splines | Done |
| 5 | Full experimental suite (RecBole baselines, multi-dataset) | Planned |

---

## Results

### Phase 2 — Sequential Recommendation on ML-1M

TiSASRec with swappable time encoder · 50 epochs · 60k train samples · 3 seeds · GPU

| Time Encoder | HR@5 | HR@10 | HR@20 | NDCG@10 | Latency | Params |
|---|---|---|---|---|---|---|
| SASRec (no time) | 0.0468 ±0.0031 | 0.0868 ±0.0069 | 0.1510 ±0.0067 | 0.0408 ±0.0031 | 1.65 ms | 343k |
| Sinusoidal | 0.0463 ±0.0031 | 0.0861 ±0.0065 | 0.1507 ±0.0090 | 0.0406 ±0.0025 | 1.73 ms | 343k |
| Bucket (TiSASRec) | 0.0526 ±0.0018 | 0.0939 ±0.0043 | 0.1623 ±0.0067 | 0.0454 ±0.0020 | 1.82 ms | 360k |
| **KAN (ours)** | **0.0547 ±0.0024** | **0.0969 ±0.0028** | **0.1662 ±0.0064** | **0.0454 ±0.0013** | 2.47 ms | 344k |

KAN achieves the best HR across all cutoffs, ties NDCG@10 with 15k fewer parameters than the bucket baseline, and has the tightest variance across seeds.

### Phase 4 — Symbolic Extraction of ψ(Δt)

After training, 86% of the 64 embedding dimensions (55/64) fit a symbolic formula with R² > 0.95:
- 50% of dimensions learn monotonically **decreasing** responses (short-term recency bias)
- 44% learn monotonically **increasing** responses (long-range context retention)
- 6% learn non-monotone patterns

The mean curve is approximately flat because opposing dimensions cancel — the encoder learns both short-term and long-term temporal signals simultaneously within a single spline layer.

---

## Repository Structure

```
src/
  encoders/
    kan_numerical.py     # KAN numerical encoder: φ: ℝ → ℝᵈ per field (Phase 1)
    kan_time.py          # KAN time encoder: ψ: ℝ₊ → ℝᵈ over log-normalised Δt (Phase 2)
    raw_norm.py          # Baseline: z-score normalisation + linear projection
  baselines/
    autodis.py           # AutoDis encoder (KDD 2021 baseline)
    time_sinusoidal.py   # Fixed sinusoidal time encoding
    time_buckets.py      # TiSASRec-style bucketed Δt embedding
    time_null.py         # No time encoding (plain SASRec)
  models/
    deepfm_kan.py        # DeepFM with swappable encoder + KAN/MLP deep component
    tisasrec_kan.py      # TiSASRec with swappable time encoder
  data/
    criteo.py            # Criteo CTR data pipeline
    ml1m.py              # MovieLens-1M sequential rec pipeline

experiments/
  criteo_ctr.py          # Phase 1 & 3: CTR experiment on Criteo
  sequential_rec.py      # Phase 2: sequential rec on ML-1M
  symbolic_extraction.py # Phase 4: symbolic fit to learned ψ(Δt)
  aggregate_results.py   # Multi-seed mean ± std table
  plot_results.py        # Bar charts, learning curves, decay curves

tests/
  test_smoke.py          # Phase 1 & 3 smoke tests (53 tests total)
  test_smoke_phase2.py   # Phase 2 smoke tests
```

---

## Installation

```bash
python -m venv .venv && source .venv/bin/activate

# CUDA build (required — CPU-only torch will be slow):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Remaining dependencies:
pip install -r requirements.txt
```

Tested with Python 3.12, CUDA 12.0, GTX 1650.

---

## Data

### MovieLens-1M (Phase 2)

```bash
mkdir -p data/ml1m
wget -P data/ml1m https://files.grouplens.org/datasets/movielens/ml-1m.zip
unzip data/ml1m/ml-1m.zip -d data/ml1m/
```

### Criteo (Phase 1 & 3)

Download `train.txt` from the [Criteo Labs dataset page](https://labs.criteo.com/2014/02/download-dataset/) and place at `data/criteo/train.txt`.

Both experiments also support `--synthetic` for unit testing and CI without data downloads.

---

## Running Experiments

### Phase 2 — Sequential Recommendation (ML-1M)

```bash
# Single encoder:
python experiments/sequential_rec.py \
    --data-dir data/ml1m --encoder kan \
    --epochs 50 --max-train-per-user 10 --plot-decay

# All encoders × 3 seeds:
for ENC in none sinusoidal bucket kan; do
  for SEED in 42 123 456; do
    python experiments/sequential_rec.py \
        --data-dir data/ml1m --encoder $ENC \
        --epochs 50 --seed $SEED
  done
done

# Aggregate results table:
python experiments/aggregate_results.py

# All figures:
python experiments/plot_results.py
```

**Encoder choices:** `none` (SASRec, no time), `sinusoidal`, `bucket` (TiSASRec), `kan` (ours)

### Phase 1 & 3 — CTR Prediction (Criteo)

```bash
# KAN encoder + KAN deep component:
python experiments/criteo_ctr.py \
    --data-path data/criteo/train.txt --sample-size 1000000 \
    --encoder kan --deep-type kan --deep-hidden-dims 64 \
    --epochs 5 --plot-splines

# Synthetic smoke run (no data needed):
python experiments/criteo_ctr.py --synthetic --encoder kan --deep-type kan --epochs 2
```

**Encoder choices:** `raw`, `kan`, `autodis`  
**Deep component:** `--deep-type mlp` (standard) or `--deep-type kan` (Phase 3)

### Phase 4 — Symbolic Extraction

```bash
# Requires a trained KAN sequential model in saved/kan/
python experiments/symbolic_extraction.py
# Output: saved/figures/symbolic_extraction.png
```

---

## Tests

```bash
.venv/bin/python -m pytest tests/ -v
# 53 tests, ~4s
```

---

## Δt Normalisation

Raw timestamps are normalised as `log1p(gap_seconds / 3600)` before entering the KAN time encoder. This maps:

| Gap | Normalised value |
|---|---|
| 0 s | 0.00 |
| 1 hour | 0.69 |
| 1 day | 3.18 |
| 1 week | 4.39 |
| 1 month | 5.87 |
| 1 year | ~9.1 |

The KAN grid is set to `(0.0, 10.0)` to cover the full range.

---

## Why KAN Here, Not Somewhere Else

| Component | Standard approach | KAN approach | Advantage |
|---|---|---|---|
| Numerical encoder | AutoDis bucketing | Spline `φ(x)` per field | No discretization; monotonicity-enforceable; directly plottable |
| Time encoder | Fixed sinusoidal or bucketed Δt | Learnable spline `ψ(Δt)` | Continuous; temporal-decay shape is readable |
| Interaction layer | Deep MLP (black box) | Shallow KAN (edge functions) | Symbolic extraction tractable; per-field curves visible |

KAN is used where the univariate-function structure is the point — not as a generic MLP replacement.

---

## References

- **AutoDis** — Guo et al., KDD 2021. `arXiv:2012.08986` — main CTR baseline
- **TiSASRec** — Li et al., WSDM 2020 — time-aware sequential rec baseline
- **EfficientKAN** — Blealtan, GitHub 2024 — B-spline KAN implementation used throughout
- **KAN 2.0** — Liu et al., `arXiv:2408.10205` — symbolic fitting reference
- **KarSein** — Shi et al., `arXiv:2408.08713` — KAN interaction layer for CTR (related work)
- **TabKANet** — Liu et al., ScienceDirect 2025 — KAN numerical encoder for tabular data (related work)
- **ShapKAN** — Yang et al., `arXiv:2510.01663` — pruning for stable symbolic extraction
- **DeepFM** — Guo et al., IJCAI 2017 — base CTR model architecture
