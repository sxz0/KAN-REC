# KAN-REC

**KAN Splines as Interpretable Temporal Encoders for Sequential Recommendation**

---

## Overview

TiSASRec [Li et al., 2020] encodes the time interval Δt between interactions as a
discrete bucket lookup — a piecewise-constant embedding that introduces boundary
artefacts and yields an opaque lookup table with no readable functional shape.

KAN-REC replaces this step with a **continuous B-spline** from a
Kolmogorov-Arnold Network: a single learnable function `ψ(Δt): ℝ₊ → ℝᵈ` that maps
any time gap to an embedding without discretisation. The resulting curve is directly
plottable after training and can be fitted to a symbolic closed-form expression
(exponential decay, power law, etc.) — turning the temporal encoder from a black box
into an inspectable, potentially actionable representation of how the model treats
time.

The same spline primitive is also evaluated as a numerical field encoder in DeepFM
(CTR) and as an interaction layer, though the temporal encoder is the primary and
most supported contribution.

```
Sequential recommendation (primary)
  item sequence + timestamps
       │
  ψ(Δt) — KAN spline time encoder   ←── this work
       │
  TiSASRec attention (unchanged)
       │
   next-item prediction

CTR prediction (secondary, exploratory)
  numerical fields ──→ φ(x) KAN encoder     ←── this work (limited evidence)
  field embeddings ──→ KAN interaction layer ←── this work (quality-neutral)
```

---

## Key Findings

### What holds

| Finding | Scope |
|---|---|
| KAN time encoder achieves **comparable accuracy** to the TiSASRec bucket baseline with **25× fewer parameters** (640 vs 16,384) | ML-1M, cap=10, 3 seeds |
| KAN consistently **outperforms no-time (SASRec) and sinusoidal** encoders in the low-data regime | ML-1M, cap=10, all 3 seeds |
| **86% of ψ(Δt) dimensions** fit a symbolic formula (R² > 0.95); clear bipolar structure: ~50% monotone decreasing (recency bias), ~44% increasing (long-range retention) | ML-1M, single checkpoint |
| KAN interaction layer (DeepFM) **matches MLP quality** (AUC 0.709 vs 0.710) | Criteo 200k, 3 seeds |

### Honest scope conditions

| Condition | Finding |
|---|---|
| With more training data (cap=50, 234k samples) | Sinusoidal (fixed) becomes the best encoder; KAN and bucket converge to no-time performance |
| Amazon Beauty (short sequences, median length 6) | No temporal encoding helps; KAN is weakest (high variance, sparse temporal signal) |
| KAN numerical encoder on Criteo 200k | Underperforms z-score normalisation (AUC 0.54 vs 0.71) — insufficient data density per spline knot |
| Statistical power | n=3 seeds; comparisons are indicative, not formally significant |

---

## Results

### Sequential Recommendation on MovieLens-1M

Identical backbone (TiSASRec, 2 layers, d=64), BPR loss, temporal leave-one-out
split, ratings ≥ 4, 50 epochs, 3 seeds (mean ± std).

#### Low-data regime — cap=10 training windows/user (~60k samples)

| Time Encoder | HR@10 | NDCG@10 | Params | Latency |
|---|---|---|---|---|
| No time (SASRec) | 0.0868 ±0.0069 | 0.0408 ±0.0031 | 343k | 1.65 ms |
| Sinusoidal (fixed) | 0.0861 ±0.0065 | 0.0406 ±0.0025 | 343k | 1.73 ms |
| Bucket (TiSASRec) | 0.0939 ±0.0043 | 0.0454 ±0.0020 | 360k | 1.82 ms |
| **KAN (ours)** | **0.0969 ±0.0028** | **0.0454 ±0.0013** | **344k** | 2.47 ms |

In the low-data regime, KAN wins all 3 seeds against no-time and sinusoidal, matches
the bucket encoder on NDCG@10, and does so with 15k fewer parameters and the
tightest variance across seeds. KAN vs bucket is not statistically significant (n=3).

#### Moderate-data regime — cap=50 training windows/user (~234k samples)

| Time Encoder | HR@10 | NDCG@10 |
|---|---|---|
| No time (SASRec) | 0.1348 ±0.0010 | 0.0650 ±0.0008 |
| **Sinusoidal (fixed)** | **0.1390 ±0.0014** | **0.0661 ±0.0006** |
| Bucket (TiSASRec) | 0.1318 ±0.0062 | 0.0624 ±0.0033 |
| KAN (ours) | 0.1314 ±0.0021 | 0.0618 ±0.0012 |

With more training data all encoders converge; the fixed sinusoidal encoding achieves
the highest HR@10 at this scale. The KAN advantage is concentrated in the low-data
regime. All differences are within noise at cap=50 (KAN vs bucket p≈0.90).

#### Moderate-data regime — cap=50, CE full-softmax loss *(3 seeds)*

Trained with `--loss ce`, 50 epochs, seeds `42/123/456` (mean ± pop std, `saved/ml1m_cap50_ce/` & `saved/ml1m_cap50_ce_v2/`):

| Time Encoder | Seeds | HR@5 | HR@10 | HR@20 | NDCG@10 | Params | Latency |
|---|---|---|---|---|---|---|---|
| No time (SASRec) | 3 | **0.1272 ±0.0006** | 0.1983 ±0.0050 | 0.2982 ±0.0037 | **0.1051 ±0.0019** | 343,424 | 7.00 ms |
| Sinusoidal (fixed) | 3 | 0.1267 ±0.0008 | 0.2005 ±0.0036 | 0.3029 ±0.0031 | 0.1050 ±0.0016 | 343,424 | 7.99 ms |
| Bucket (TiSASRec) | 3 | **0.1272 ±0.0021** | **0.2020 ±0.0013** | 0.3030 ±0.0018 | 0.1050 ±0.0010 | 359,808 | 7.19 ms |
| **KAN v2** (`time-bias` + `smooth-reg`) | **3** | 0.1261 ±0.0014 | **0.2020 ±0.0030** | **0.3033 ±0.0031** | 0.1050 **±0.0007** | **344,074** | 10.39 ms |

Switching from BPR (1 negative) to CE full-softmax lifts **every** encoder from
~0.131–0.139 to **~0.198–0.202 HR@10** (+47–55%) and ~0.062–0.066 to **~0.105 NDCG@10**.
On 3-vs-3 paired comparison, **KAN v2 beats SASRec (`none`) on 3/3 seeds for HR@10 (`+0.0037`)**
and **matches Bucket (TiSASRec) to 4 decimal places** (`0.2020` HR@10, `0.1050` NDCG@10)
with **25.2× fewer encoder parameters** (650 vs 16,384) and the tightest NDCG@10 variance.

**KAN v2 ablation (ML-1M `cap=50`, CE, seed 42):**

| Variant | HR@5 | HR@10 | HR@20 | NDCG@10 |
|---|---|---|---|---|
| Plain KAN (no bias, no smooth) | 0.1261 | **0.2022** | 0.3034 | **0.1068** |
| + `smooth-reg 0.01` only | **0.1286** | 0.2015 | **0.3038** | 0.1066 |
| + `time-bias` only | 0.1223 | 0.2005 | **0.3038** | 0.1048 |
| + `time-bias` + `smooth-reg` (KAN v2) | 0.1276 | 0.2020 | **0.3059** | 0.1054 |

`--time-bias` is accuracy-neutral on ML-1M — its main benefit is **disentangling global
temporal decay into one readable 10-parameter curve `b(Δt)`**.

#### External baselines (RecBole, full training ~563k samples, CE loss)

| Model | HR@10 | NDCG@10 |
|---|---|---|
| GRU4Rec | 0.1448 ±0.0056 | 0.0700 ±0.0034 |
| SASRec | 0.1475 ±0.0037 | 0.0676 ±0.0013 |
| Caser | 0.1670 ±0.0033 | 0.0844 ±0.0022 |
| NextItNet *(2/3 seeds)* | 0.1886 ±0.0012 | 0.0983 ±0.0009 |
| BERT4Rec | 0.2092 ±0.0048 | 0.1067 ±0.0021 |
| NARM | 0.2187 ±0.0025 | 0.1159 ±0.0009 |

These baselines use CE loss with full softmax (a substantially stronger training
signal than BPR) and 2.4× more training data than our cap=50 setup. They are
included as upper-bound references under a different protocol, not as direct
comparisons.

### Symbolic Interpretation of ψ(Δt)

After training on ML-1M, each of the 64 spline dimensions is fitted to candidate
closed-form families:

- **55/64 dimensions (86%)** achieve R² > 0.95 with their best-fit family
- **~50%** learn monotonically decreasing responses — recency bias
- **~44%** learn monotonically increasing responses — long-range context retention
- **~6%** learn non-monotone patterns
- Best-fit families: exponential decay and power law (~22 dimensions each)

The mean curve is approximately flat because decreasing and increasing dimensions
cancel — the encoder simultaneously represents short-term recency and long-range
context within a single spline layer. Individual dimensions carry interpretable,
symbolic temporal signals.

### KAN Time Encoder Hyperparameter Sensitivity

Grid search over spline configuration (30 epochs, single seed, ML-1M cap=10):

| | order=2 | order=3 | order=4 |
|---|:---:|:---:|:---:|
| **grid=3** | 0.0397 | 0.0365 | 0.0388 |
| **grid=5** | 0.0420 | 0.0390 | **0.0441** |
| **grid=10** | 0.0429 | 0.0411 | 0.0440 |
| **grid=20** | 0.0375 | 0.0379 | 0.0363 |

Values are NDCG@10. Sweet spot: grid=5–10, order=3–4. Grid=20 overfits. The
parameter cost of varying the grid is negligible (<1k across the full sweep); GPU
latency is flat (2.7–3.8 ms).

### CTR Prediction on Criteo (200k rows, leakage-free + `BCEWithLogitsLoss`, 3 seeds)

DeepFM · 10 epochs · 3 seeds (`saved/criteo_fixed/`):

| Encoder | Deep | AUC | LogLoss |
|---|---|---|---|
| **Raw (z-score)** | **KAN** | **0.7224 ±0.0022** | 0.6087 ±0.0511 |
| Raw (z-score) | MLP | 0.7215 ±0.0019 | 0.6396 ±0.0070 |
| AutoDis | MLP | 0.7108 ±0.0019 | **0.5928 ±0.0172** |
| KAN | MLP | 0.6633 ±0.0124 | 0.8763 ±0.0875 |
| KAN | KAN | 0.6064 ±0.0383 | 2.3062 ±1.1894 |

The **KAN interaction layer matches/edges MLP** (`0.7224` vs `0.7215` AUC). Fixing the
preprocessor leakage and switching to `BCEWithLogitsLoss` improved every config (including
`kan+mlp` from `0.541 → 0.663`), though the KAN numerical encoder still trails `raw` and
`AutoDis` on this 200k subsample.

### Sequential Recommendation on Last.fm-2k (HetRec2011) *(5 seeds)*

Identical TiSASRec backbone, CE full-softmax loss, `max_train_per_user=50`, 50 epochs, 5 seeds (`42`, `123`, `456`, `789`, `2024`, mean ± pop std, `saved/lastfm_ce/`):

| Time Encoder | HR@5 | HR@10 | HR@20 | NDCG@10 | Params | Latency |
|---|---|---|---|---|---|---|
| No time (SASRec) | **0.1790 ±0.0083** | 0.2246 ±0.0050 | 0.2777 ±0.0054 | **0.1539 ±0.0048** | 393,152 | 4.97 ms |
| Sinusoidal (fixed) | 0.1754 ±0.0095 | 0.2239 ±0.0111 | 0.2781 ±0.0110 | 0.1498 ±0.0068 | 393,152 | 5.98 ms |
| Bucket (TiSASRec) | 0.1771 ±0.0045 | 0.2232 ±0.0065 | 0.2824 ±0.0054 | 0.1491 ±0.0029 | 409,536 | 5.17 ms |
| **KAN v2 (ours)** | 0.1773 **±0.0036** | **0.2280 ±0.0045** | **0.2825 ±0.0043** | 0.1492 **±0.0023** | **393,802** | 10.37 ms |

Across 5 seeds, **KAN v2 achieves the highest mean HR@10 (`0.2280`) and HR@20 (`0.2825`,
winning 4/5 seeds vs SASRec, paired `t=+1.97`), and the tightest variance on every single
metric** (2.1–2.5× lower std than SASRec/Sinusoidal), while matching Bucket (TiSASRec)
with **25.2× fewer encoder parameters** (650 vs 16,384). Differences are not formally
significant at `p < 0.05` (`n=5`); SASRec retains the highest mean NDCG@10 (`0.1539`).

On symbolic extraction, the 10-parameter scalar bias `b(Δt)` automatically recovers
**opposite-sign domain laws**: recency decay on **ML-1M** (`−0.170·Δt − 0.771`, `R²=0.964`)
vs. long-term taste retention + `<1h` burst suppression on **Last.fm-2k**
(`+0.053·Δt − 0.011`, `R²=0.983`; 59/64 dims `R²>0.95`, mean `R²=0.984`).

### Sequential Recommendation on Amazon Beauty (negative result, 3 seeds)

Amazon Beauty 5-core · 14,993 users · 12,086 items · median sequence length 6 · 3 seeds.
With CE full-softmax (`saved/amazon_beauty_ce/`):

| Time Encoder | HR@5 | HR@10 | HR@20 | NDCG@10 |
|---|---|---|---|---|
| Sinusoidal (fixed) | **0.0523 ±0.0004** | **0.0740 ±0.0006** | 0.1006 ±0.0008 | **0.0437 ±0.0005** |
| Bucket (TiSASRec) | 0.0521 ±0.0010 | **0.0740 ±0.0015** | 0.1011 ±0.0018 | 0.0434 ±0.0008 |
| No time (SASRec) | 0.0518 ±0.0009 | 0.0736 ±0.0020 | **0.1017 ±0.0029** | 0.0432 ±0.0005 |
| KAN v2 (ours) | 0.0509 ±0.0025 | 0.0723 ±0.0020 | 0.0987 ±0.0022 | 0.0426 ±0.0022 |

The negative result holds under **both** BPR (`0.025–0.028` HR@10) and CE (`0.072–0.074`
HR@10): with median sequence length 6, no learned temporal encoder helps.

---

## Repository Structure

```
src/
  encoders/
    kan_time.py          # KAN time encoder ψ: ℝ₊ → ℝᵈ  [primary contribution]
    kan_numerical.py     # KAN numerical encoder φ: ℝ → ℝᵈ per field
    raw_norm.py          # z-score + linear projection baseline
  baselines/
    time_sinusoidal.py   # Fixed sinusoidal time encoding
    time_buckets.py      # TiSASRec bucketed Δt embedding (H=256)
    time_null.py         # No time encoding → plain SASRec
  models/
    tisasrec_kan.py      # TiSASRec with swappable time encoder
    deepfm_kan.py        # DeepFM with swappable encoder + KAN/MLP deep
  data/
    ml1m.py              # MovieLens-1M pipeline (ratings≥4, temporal LOO)
    amazon.py            # Amazon review datasets
    criteo.py            # Criteo CTR pipeline
    recbole_converter.py # Convert to RecBole .inter format

experiments/
  sequential_rec.py      # Main sequential rec experiment (ML-1M / Amazon)
  criteo_ctr.py          # CTR experiment on Criteo
  symbolic_extraction.py # Post-training symbolic fit of ψ(Δt)
  ablation_kan.py        # Grid × order hyperparameter sweep
  analyze_significance.py # Paired per-seed comparison + data-efficiency table
  recbole_baselines.py   # External RecBole baselines (SASRec, BERT4Rec, etc.)
  aggregate_results.py   # Multi-seed mean ± std tables
  plot_all_figures.py    # All paper figures

tests/
  test_smoke.py          # CTR model smoke tests (53 tests)
  test_smoke_phase2.py   # Sequential rec smoke tests
```

---

## Installation

```bash
python -m venv .venv && source .venv/bin/activate

# CUDA build (required):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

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

### Amazon Beauty

```bash
mkdir -p data/amazon
wget -P data/amazon \
  "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Beauty_5.json.gz"
```

### Criteo

Download `train.txt` from the [Criteo Labs page](https://labs.criteo.com/2014/02/download-dataset/)
and place at `data/criteo/train.txt`. Use `--synthetic` for testing without downloads.

---

## Running Experiments

### Sequential recommendation (ML-1M)

```bash
# Single run — low-data regime:
python experiments/sequential_rec.py \
    --data-source ml1m --encoder kan \
    --epochs 50 --max-train-per-user 10

# All encoders × 3 seeds:
for ENC in none sinusoidal bucket kan; do
  for SEED in 42 123 456; do
    python experiments/sequential_rec.py \
        --data-source ml1m --encoder $ENC --epochs 50 \
        --max-train-per-user 10 --seed $SEED
  done
done

# Moderate-data regime (cap=50):
python experiments/sequential_rec.py \
    --data-source ml1m --encoder kan \
    --epochs 50 --max-train-per-user 50

# Moderate-data regime with CE full-softmax, quantile grid, and monotonicity regulariser:
python experiments/sequential_rec.py \
    --data-source ml1m --encoder kan --max-train-per-user 50 \
    --loss ce --grid-eps 0.0 --grid-update-every 10 --mono-reg 0.01 \
    --epochs 50 --seed 42 --save-dir saved/ml1m_cap50_ce

# Symbolic extraction (infers model shape from checkpoint; supports --ckpt PATH):
python experiments/symbolic_extraction.py

# Significance analysis and data-efficiency table:
python experiments/analyze_significance.py
```

### CTR prediction

```bash
python experiments/criteo_ctr.py \
    --data-path data/criteo/train.txt \
    --encoder raw --deep-type kan --epochs 10
```

### Hyperparameter ablation

```bash
python experiments/ablation_kan.py --epochs 30
```

### External RecBole baselines

```bash
python src/data/recbole_converter.py
python experiments/recbole_baselines.py \
    --models sasrec bert4rec gru4rec narm caser nextitnet core fearec lightsans \
    --seeds 42 123 456 --dataset ml1m
```

---

## Tests

```bash
.venv/bin/python -m pytest tests/ -v   # 53 tests, ~4 s
```

---

## Δt Normalisation

Raw gaps are normalised as `log1p(gap_seconds / 3600 + 1)` (ε=1 prevents
degeneracy at Δt=0). This maps:

| Gap | Normalised value |
|---|---|
| 0 s | 0.69 |
| 1 hour | 1.10 |
| 1 day | 3.26 |
| 1 week | 5.14 |
| 1 month | 6.58 |
| 1 year | 9.08 |

The KAN spline grid is initialised over `[0, 10]` to cover the full observed range.

---

## Notes

- See [`SUMMARY.md`](SUMMARY.md) for the consolidated experimental summary, scope conditions, and remaining work (e.g., CE full-softmax loss, `AutoDis` CTR baseline, `CORE`/`FEARec`/`LightSANs`, and ≥5-seed runs).
- `src/data/criteo.py` fits `CriteoPreprocessor` on the training split only; `experiments/sequential_rec.py` warms the KAN time grid on valid causal non-padded `Δt` pairs; `experiments/criteo_ctr.py` trains with `BCEWithLogitsLoss(pos_weight=...)`.

---

## References

- **TiSASRec** — Li et al., WSDM 2020
- **SASRec** — Kang & McAuley, ICDM 2018
- **KAN / KAN 2.0** — Liu et al., `arXiv:2404.19756` / `arXiv:2408.10205`; ICLR 2025
- **EfficientKAN** — Blealtan, GitHub 2024
- **KarSein / CTR-KAN** — Dong et al., `arXiv:2408.08713`
- **CF-KAN** — Park et al., `arXiv:2409.05878`
- **FourierKAN-GCF** — Xu et al., `arXiv:2406.01034`
- **AutoDis** — Guo et al., KDD 2021. `arXiv:2012.08986`
- **DeepFM** — Guo et al., IJCAI 2017
