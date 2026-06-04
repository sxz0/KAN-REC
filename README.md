# KAN-REC

**Interpretable Numerical and Temporal Encoders for Recommendation via Kolmogorov-Arnold Networks**

---

## Overview

KAN-REC replaces discretization-based numerical encoders in modern recommender systems with **continuous, learnable B-splines** from Kolmogorov-Arnold Networks. A KAN edge is a native univariate mapping `φ: ℝ → ℝᵈ` — no buckets, no approximation, directly plottable after training.

The same mechanism is applied to temporal gaps in sequential recommendation: instead of TiSASRec's fixed bucket or sinusoidal encoding, a learned spline `ψ(Δt)` captures how user interest attenuates over time as a readable curve. After training, each spline can be fitted symbolically (exponential decay, power law, etc.) to produce a closed-form scoring rule.

```
Input
  ├─ Categorical fields  ──→  embedding lookup          (standard)
  ├─ Numerical fields    ──→  KAN encoder  φ(x)         (ours)
  └─ Temporal gaps       ──→  KAN encoder  ψ(Δt)        (ours)
           │
     concatenate + attention (TiSASRec / DeepFM)
           │
     KAN interaction layer    (ours, CTR only)
           │
     prediction head  ──→  ŷ
```

---

## Contributions

| Contribution | Description |
|---|---|
| **KAN numerical encoder** | Continuous, discretization-free field embedding for CTR; replaces AutoDis bucketing with a spline `φ(x)` per numerical field |
| **KAN time encoder** | Learnable spline `ψ(Δt)` over log-normalised temporal gaps in TiSASRec; no fixed basis functions |
| **KAN interaction layer** | EfficientKAN deep component inside DeepFM, replacing the standard MLP over concatenated embeddings |
| **Symbolic extraction** | Post-training curve fitting of `ψ(Δt)` to closed-form functions; 86% of dimensions fit with R² > 0.95 |

---

## Results

### Sequential Recommendation on MovieLens-1M

TiSASRec with swappable time encoder · temporal leave-one-out split · ratings ≥ 4 · 50 epochs · 3 seeds

| Time Encoder | HR@5 | HR@10 | HR@20 | NDCG@10 | Latency | Params |
|---|---|---|---|---|---|---|
| No time (SASRec) | 0.0468 ±0.0031 | 0.0868 ±0.0069 | 0.1510 ±0.0067 | 0.0408 ±0.0031 | 1.65 ms | 343k |
| Sinusoidal | 0.0463 ±0.0031 | 0.0861 ±0.0065 | 0.1507 ±0.0090 | 0.0406 ±0.0025 | 1.73 ms | 343k |
| Bucket (TiSASRec) | 0.0526 ±0.0018 | 0.0939 ±0.0043 | 0.1623 ±0.0067 | 0.0454 ±0.0020 | 1.82 ms | 360k |
| **KAN (ours)** | **0.0547 ±0.0024** | **0.0969 ±0.0028** | **0.1662 ±0.0064** | **0.0454 ±0.0013** | 2.47 ms | 344k |
| SASRec (RecBole†) | — | 0.1475 ±0.0037 | — | 0.0676 ±0.0013 | — | 328k |
| BERT4Rec (RecBole†) | — | 0.2092 ±0.0048 | — | 0.1067 ±0.0021 | — | 335k |

† RecBole trains on all ratings (no rating-threshold filter) with full sliding-window training data; not directly comparable but included as an upper-bound reference.

KAN matches the NDCG@10 of the bucket baseline while using 15k fewer parameters, achieves the best HR across all cutoffs, and has the tightest variance across seeds.

### KAN Time Encoder Hyperparameter Sensitivity

Grid search over spline grid size and polynomial order (30 epochs each, single seed):

| | order=2 | order=3 | order=4 |
|---|:---:|:---:|:---:|
| **grid=3** | 0.0397 | 0.0365 | 0.0388 |
| **grid=5** | 0.0420 | 0.0390 | **0.0441** |
| **grid=10** | 0.0429 | 0.0411 | 0.0440 |
| **grid=20** | 0.0375 | 0.0379 | 0.0363 |

Values are NDCG@10. Grid size 20 overfits; the sweet spot is grid=5–10 with order=3–4. Parameter cost of the spline grid is negligible (< 1k extra params across all configs).

### Symbolic Interpretation of ψ(Δt)

After training on ML-1M, the 64-dimensional KAN time encoder is analysed per dimension:

- **55/64 dimensions (86%)** fit a symbolic formula with R² > 0.95
- **50%** learn monotonically decreasing responses — recency bias (users favour recent interactions)
- **44%** learn monotonically increasing responses — long-range context retention
- **6%** learn non-monotone patterns
- Best-fit families: exponential decay and power law (22 dimensions each)

The mean curve is approximately flat because opposing dimensions cancel — the encoder jointly represents both short-term recency and long-range context within a single trainable layer.

### CTR Prediction on Criteo (200k rows)

DeepFM with swappable numerical encoder and deep component · class-weighted BCE · 10 epochs · 3 seeds

| Encoder | Deep | AUC |
|---|---|---|
| Raw (z-score) | MLP | **0.7096 ±0.0004** |
| Raw (z-score) | KAN | 0.7090 ±0.0051 |
| KAN | KAN | 0.6531 ±0.0085 |
| KAN | MLP | 0.5410 ±0.0029 |

The KAN interaction layer matches MLP quality when the input representation is comparable (raw+KAN ≈ raw+MLP). The KAN numerical encoder underperforms z-score normalisation on this 200k-row subsample — consistent with spline-based encoders needing sufficient data density per knot to learn stable mappings.

### Sequential Recommendation on Amazon Beauty

Amazon Beauty 5-core · 14,993 users · 12,086 items · mean sequence length 8.7 · 50 epochs · 3 seeds

| Time Encoder | HR@10 | NDCG@10 | Latency |
|---|---|---|---|
| No time (SASRec) | 0.0273 ±0.0006 | 0.0133 ±0.0006 | 1.64 ms |
| Sinusoidal | **0.0281 ±0.0035** | **0.0141 ±0.0018** | 1.66 ms |
| Bucket (TiSASRec) | 0.0272 ±0.0007 | 0.0133 ±0.0002 | 1.68 ms |
| KAN (ours) | 0.0250 ±0.0063 | 0.0120 ±0.0031 | 2.47 ms |
| SASRec (RecBole†) | 0.0442 ±0.0028 | 0.0189 ±0.0010 | — |

† Same data-split caveat as ML-1M above.

Unlike ML-1M, temporal signals provide minimal benefit on Amazon Beauty: sequences are short (median length 6) and interactions are sparse, leaving little temporal structure to encode. KAN's higher variance across seeds reflects instability when the training signal is weak. This is consistent with learned encoders requiring sufficient temporal diversity to outperform fixed baselines.

---

## Repository Structure

```
src/
  encoders/
    kan_numerical.py     # KAN numerical encoder φ: ℝ → ℝᵈ per field
    kan_time.py          # KAN time encoder ψ: ℝ₊ → ℝᵈ over log-normalised Δt
    raw_norm.py          # Baseline: z-score normalisation + linear projection
  baselines/
    autodis.py           # AutoDis encoder (KDD 2021)
    time_sinusoidal.py   # Fixed sinusoidal time encoding
    time_buckets.py      # TiSASRec-style bucketed Δt embedding
    time_null.py         # No time encoding (plain SASRec)
  models/
    deepfm_kan.py        # DeepFM with swappable encoder + KAN/MLP deep component
    tisasrec_kan.py      # TiSASRec with swappable time encoder
  data/
    criteo.py            # Criteo CTR data pipeline
    ml1m.py              # MovieLens-1M sequential rec pipeline
    amazon.py            # Amazon review datasets (Beauty, Sports, etc.)
    recbole_converter.py # Converts data to RecBole .inter format

experiments/
  criteo_ctr.py          # CTR experiment on Criteo
  sequential_rec.py      # Sequential rec on ML-1M or Amazon
  symbolic_extraction.py # Symbolic fit to learned ψ(Δt)
  ablation_kan.py        # Grid × order hyperparameter sweep
  recbole_baselines.py   # SASRec / BERT4Rec via RecBole
  aggregate_results.py   # Multi-seed mean ± std table
  plot_results.py        # Bar charts, learning curves, decay curves

tests/
  test_smoke.py          # CTR model smoke tests (53 tests)
  test_smoke_phase2.py   # Sequential rec smoke tests
```

---

## Installation

```bash
python -m venv .venv && source .venv/bin/activate

# CUDA build (required — CPU torch is too slow for full runs):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Remaining dependencies:
pip install -r requirements.txt
```

Tested with Python 3.12, CUDA 12.0, GTX 1650 (4 GB VRAM).

---

## Data

### MovieLens-1M

```bash
mkdir -p data/ml1m
wget -P data/ml1m https://files.grouplens.org/datasets/movielens/ml-1m.zip
unzip data/ml1m/ml-1m.zip -d data/ml1m/
```

### Amazon Beauty (and other subsets)

```bash
mkdir -p data/amazon
wget -P data/amazon \
  "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Beauty_5.json.gz"
```

Other subsets: replace `Beauty` with `Sports_and_Outdoors`, `Toys_and_Games`, or `Clothing_Shoes_and_Jewelry`.

### Criteo

Download `train.txt` from the [Criteo Labs dataset page](https://labs.criteo.com/2014/02/download-dataset/) and place at `data/criteo/train.txt`. Both experiments also support `--synthetic` for testing without data downloads.

---

## Running Experiments

### Sequential Recommendation

```bash
# Single run:
python experiments/sequential_rec.py \
    --data-source ml1m \
    --encoder kan \
    --epochs 50 --max-train-per-user 10 --plot-decay

# All encoders × 3 seeds:
for ENC in none sinusoidal bucket kan; do
  for SEED in 42 123 456; do
    python experiments/sequential_rec.py \
        --data-source ml1m --encoder $ENC --epochs 50 --seed $SEED
  done
done

# Amazon Beauty (same interface):
python experiments/sequential_rec.py \
    --data-source amazon --amazon-subset Beauty --encoder kan --epochs 50

# Results table:
python experiments/aggregate_results.py
```

Encoder choices: `none` (SASRec, no time), `sinusoidal`, `bucket` (TiSASRec), `kan` (ours).

### CTR Prediction

```bash
# KAN encoder + KAN deep component:
python experiments/criteo_ctr.py \
    --data-path data/criteo/train.txt \
    --encoder kan --deep-type kan --epochs 10 --plot-splines

# Synthetic smoke run (no data needed):
python experiments/criteo_ctr.py --synthetic --encoder kan --deep-type kan --epochs 2
```

Encoder choices: `raw`, `kan`, `autodis`. Deep component: `--deep-type mlp` (standard) or `--deep-type kan`.

### Symbolic Extraction

```bash
# Requires a trained KAN sequential model in saved/ml1m/kan/
python experiments/symbolic_extraction.py
# Output: saved/figures/symbolic_extraction.png
```

### Hyperparameter Ablation

```bash
python experiments/ablation_kan.py --epochs 30
# Sweeps grid_size ∈ {3,5,10,20} × spline_order ∈ {2,3,4}
```

### RecBole Baselines

```bash
# Convert data first (once per dataset):
python src/data/recbole_converter.py
python -m src.data.amazon --convert-recbole

# Run SASRec and BERT4Rec:
python experiments/recbole_baselines.py \
    --models sasrec bert4rec --seeds 42 123 456 --dataset ml1m
python experiments/recbole_baselines.py \
    --models sasrec --seeds 42 123 456 --dataset amazon-beauty
```

---

## Tests

```bash
.venv/bin/python -m pytest tests/ -v
# 53 tests, ~4 s
```

---

## Δt Normalisation

Raw timestamps are normalised as `log1p(gap_seconds / 3600)` before the KAN time encoder. This maps:

| Gap | Normalised value |
|---|---|
| 0 s | 0.00 |
| 1 hour | 0.69 |
| 1 day | 3.18 |
| 1 week | 4.39 |
| 1 month | 5.87 |
| 1 year | ~9.1 |

The KAN grid is initialised over `(0.0, 10.0)` to cover the full observed range.

---

## Why KAN Here, Not Everywhere

| Component | Standard | KAN approach | Advantage |
|---|---|---|---|
| Numerical encoder | AutoDis bucketing | Spline `φ(x)` per field | No discretization; monotonicity-enforceable; directly plottable |
| Time encoder | Fixed sinusoidal or bucketed Δt | Learnable spline `ψ(Δt)` | Shape readable; symbolic extraction tractable |
| Interaction layer | Deep MLP (black box) | Shallow KAN (edge functions) | Per-field interaction curves visible post-training |

KAN is applied where the univariate-function structure is the point — not as a general MLP replacement.

---

## References

- **AutoDis** — Guo et al., KDD 2021. `arXiv:2012.08986`
- **TiSASRec** — Li et al., WSDM 2020
- **EfficientKAN** — Blealtan, GitHub 2024
- **KAN 2.0** — Liu et al., `arXiv:2408.10205`
- **KarSein** — Shi et al., `arXiv:2408.08713`
- **TabKANet** — Liu et al., ScienceDirect 2025
- **ShapKAN** — Yang et al., `arXiv:2510.01663`
- **DeepFM** — Guo et al., IJCAI 2017
