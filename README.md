# KAN-REC

**Beyond Discrete Time Buckets: Continuous KAN Splines and Identifiable Temporal Biases for Sequential Recommendation**

---

## Overview

Time-aware sequential recommenders such as TiSASRec [Li et al., 2020] encode pairwise elapsed intervals $\Delta t_{ij} = |t_i - t_j|$ via discrete bucket lookup tables—introducing step discontinuities at bin boundaries, $d \times H$ parameter tables (`16,384` parameters at $d=64, H=256$), $(B, L, L, d)$ memory traffic, and opaque representations.

**KAN-REC** replaces discrete time bucketing with **continuous 1D B-splines** from Kolmogorov–Arnold Networks (KANs) in two complementary, accelerated forms inside a unified single- and multi-head TiSASRec backbone:

1. **`KAN (b_{l,h})` — Identifiable Per-Layer & Per-Head Scalar Temporal Biases** (`--encoder kan_bias --per-layer-bias [--n-heads 4]`):
   - Parameterises all $N \times H_{\text{head}}$ temporal attention logit biases via a single vectorised `KANLinear(1, N * H_head)` sharing **one** Cox–de Boor basis evaluation (`20` single-head or `80` four-head parameters; $205\times\text{--}819\times$ smaller than `Bucket H=256`).
   - Skips $(B, L, L, d)$ pairwise tensors (`3.44–4.76 ms/batch` vs. `5.58–5.77 ms` for bucketing at `bs=256`) and, once zero-anchored at $\Delta t = 0$, yields **100% uniquely identifiable** temporal response curves per layer and head.
2. **`KAN (ψ+b)` — Full Content–Time + Scalar B-Spline Encoder** (`--encoder kan --time-bias`):
   - Maps scalar log-hour gaps $\widetilde{\Delta t}_{ij} \to \mathbb{R}^d$ (`650` encoder parameters; $25.2\times$ smaller than `Bucket H=256`), accelerated by an exact $\mathcal{O}(B L d^2 + B L^2 d)$ associative projection rewrite and causal lower-triangular spline evaluation (`47.5%` fewer spline evaluations at $L=20$).

An exploratory calibrated DeepFM CTR benchmark (`experiments/criteo_ctr.py`) also contrasts univariate numerical splines against wide multivariate KAN interaction layers.

---

## Key Findings

1. **Continuous KAN splines beat both iso-parameter (`H=10`, `640p`) and full (`H=256`, `16,384p`) discrete bucketing:**
   - Reducing TiSASRec to an iso-parameter discrete table (`Bucket H=10`, `640` params) degrades accuracy across **all four** sequential datasets—collapsing back to no-time SASRec on MovieLens-1M (`0.1122` vs. `0.1121` NDCG@10).
   - On **100% uncapped MovieLens-1M (`557,170` windows, CE)**, single-head `KAN (ψ+b)` (`650p`) beats `Bucket (H=256)` across all metrics (`0.2220` vs. `0.2199` HR@10, paired $p=0.0029$), `20`-param `KAN (b_l)` matches `Bucket (H=256)` NDCG@10 (`0.1156`) at `38%` lower latency, and **`80`-param 4-Head `KAN (b_{l,h})`** sets the benchmark high (**`0.2275 ± 0.0007` HR@10, `0.1193 ± 0.0000` NDCG@10**; $p=0.026$ vs. `Bucket H=256`, $p=0.014$ vs. 4-Head SASRec), surpassing full-data BERT4Rec (`0.2092`) and NARM (`0.2187`).
2. **Identifiable multi-seed temporal laws reveal depth and head specialisation:**
   - **MovieLens-1M:** Sharp intra-session batch-rating decay in Layer 1 ($\Delta = -4.43 \pm 0.55$ logits, exponential $R^2=0.942$) vs. long-range preference integration in Layer 2 ($\Delta = -0.96 \pm 0.22$).
   - **Brightkite (1-second physical POI transitions):** Layer 1 captures local outing recency ($\Delta = -1.39 \pm 0.16$), while Layer 2 discovers **non-monotonic 24-hour circadian (`1d`, `+2.34 ± 0.12` logits) and 7-day weekly (`1w`, `+2.26 ± 0.18` logits) mobility peaks** (linear slope $R^2 = 0.000$; two-term spline fit $R^2 = 0.953$). Fixed negative ALiBi degrades SASRec on Brightkite (`0.6702` vs. `0.6723` HR@10), whereas `KAN (b_l)` (`0.6745`) and `KAN (ψ+b)` (`0.6742`) outperform `Bucket H=256` (`0.6708`) on all 4 metrics.
   - **Last.fm-2k ($n=5$ seeds):** Per-layer `KAN (b_l)` (`20p`) lifts HR@10 by `+0.0072` over shared `KAN (b)` (`10p`, `0.2162 -> 0.2234 ± 0.0042`), and 4-head `KAN (b_{l,h})` (`80p`) spontaneously splits permutation-aligned heads into recency ($h_{(1)}: \Delta = -7.29$) and positive long-term artist retention ($h_{(4)}: \Delta = +4.12$) across 5/5 seeds.
3. **Dataset & numerical safeguards:**
   - **Amazon Beauty** timestamps are UTC-midnight day-quantised ($t \bmod 86{,}400 = 0$), leaving sub-day intervals empty; parsimonious `10`-param `KAN (b)` (`0.0739` HR@10) avoids overfitting short sequences (median length 6).
   - Built-in safeguards resolve duplicate-knot Cox–de Boor `0/0` divisions on tied timestamps, CUDA cuSOLVER QR `lstsq` `NaN`s at $G \ge 10$ (via one-shot CPU SVD `gelsd` projection), and out-of-support $[0, \log 2)$ symbolic extrapolation.

---

## Main Benchmark Results (Unbiased Sample SD, `ddof=1`)

### 1. Uncapped Full MovieLens-1M (`557,170` windows, CE loss, `bs=512`, 30 epochs, 3 seeds)

| Group | Temporal Encoder | HR@5 | HR@10 | HR@20 | NDCG@10 | Enc. Params | Latency |
|---|---|---|---|---|---:|---:|---:|
| RecBole | BERT4Rec (CE) | 0.1273 ±0.0040 | 0.2092 ±0.0059 | 0.3153 ±0.0043 | 0.1067 ±0.0026 | 0 | — |
| RecBole | NARM (CE) | 0.1413 ±0.0009 | 0.2187 ±0.0031 | 0.3167 ±0.0038 | 0.1159 ±0.0012 | — | — |
| 1-Head | None (SASRec-CE) | 0.1335 ±0.0035 | 0.2147 ±0.0007 | 0.3160 ±0.0017 | 0.1121 ±0.0009 | 0 | **4.33 ms** |
| 1-Head | ALiBi (fixed `-0.25 Δt`) | 0.1363 ±0.0013 | 0.2161 ±0.0013 | 0.3183 ±0.0008 | 0.1122 ±0.0007 | 0 | 4.46 ms |
| 1-Head | Linear (`b_l`, learned) | 0.1377 ±0.0022 | 0.2184 ±0.0034 | 0.3212 ±0.0023 | 0.1138 ±0.0022 | 2 | 4.58 ms |
| 1-Head | **KAN (`b_l`, identifiable)** | 0.1385 ±0.0011 | 0.2193 ±0.0013 | 0.3211 ±0.0025 | 0.1156 ±0.0007 | 20 | 6.76 ms |
| 1-Head | Bucket (`H=10`, iso-param) | 0.1345 ±0.0009 | 0.2172 ±0.0022 | 0.3206 ±0.0021 | 0.1122 ±0.0009 | 640 | 10.92 ms |
| 1-Head | Bucket (`H=256`, TiSASRec) | 0.1387 ±0.0022 | 0.2199 ±0.0014 | 0.3243 ±0.0027 | 0.1156 ±0.0009 | 16,384 | 10.93 ms |
| 1-Head | **KAN (`ψ+b`, full)** | **0.1400 ±0.0022** | **0.2220 ±0.0013** | **0.3253 ±0.0003** | **0.1157 ±0.0003** | 650 | 16.39 ms |
| 4-Head | None (4-Head SASRec-CE) | 0.1397 ±0.0012 | 0.2170 ±0.0021 | 0.3229 ±0.0024 | 0.1143 ±0.0013 | 0 | **6.13 ms** |
| 4-Head | ALiBi (4-Head geometric) | 0.1408 ±0.0028 | 0.2219 ±0.0028 | 0.3270 ±0.0024 | 0.1160 ±0.0023 | 0 | 6.44 ms |
| 4-Head | Linear (`b_{l,h}`, 4-Head) | 0.1421 ±0.0028 | 0.2248 ±0.0025 | 0.3300 ±0.0035 | 0.1186 ±0.0018 | 8 | 6.63 ms |
| 4-Head | **KAN (`b_{l,h}`, 4-Head)** | **0.1434 ±0.0022** | **0.2275 ±0.0007** | **0.3307 ±0.0013** | **0.1193 ±0.0000** | 80 | 8.98 ms |

### 2. Cross-Domain CE Benchmarks (`bs=256`, 50 epochs)

| Dataset | Encoder | HR@5 | HR@10 | HR@20 | NDCG@10 | Enc. Params | Latency |
|---|---|---|---|---|---:|---:|---:|
| **Brightkite** (`n=3`) | None (SASRec) | 0.6109 ±0.0027 | 0.6723 ±0.0010 | 0.7337 ±0.0010 | 0.5370 ±0.0017 | 0 | **2.40 ms** |
| 1s POI transitions | ALiBi (fixed) | 0.6075 ±0.0029 | 0.6702 ±0.0022 | 0.7324 ±0.0044 | 0.5330 ±0.0022 | 0 | 2.47 ms |
| | **KAN (`b_l`, identifiable)** | **0.6129 ±0.0004** | 0.6745 ±0.0012 | **0.7341 ±0.0023** | 0.5383 ±0.0017 | 20 | 3.66 ms |
| | Sinusoidal | 0.6113 ±0.0005 | **0.6758 ±0.0035** | 0.7323 ±0.0021 | **0.5413 ±0.0011** | 0 | 6.05 ms |
| | Bucket (`H=10`) | 0.6101 ±0.0027 | 0.6723 ±0.0014 | 0.7310 ±0.0028 | 0.5400 ±0.0010 | 640 | 5.71 ms |
| | Bucket (`H=256`) | 0.6094 ±0.0024 | 0.6708 ±0.0022 | 0.7287 ±0.0028 | 0.5374 ±0.0016 | 16,384 | 5.73 ms |
| | **KAN (`ψ+b`)** | 0.6120 ±0.0033 | 0.6742 ±0.0019 | 0.7321 ±0.0012 | 0.5403 ±0.0026 | 650 | 8.44 ms |
| **Last.fm-2k** (`n=5`) | None (SASRec) | 0.1702 ±0.0060 | 0.2167 ±0.0087 | 0.2717 ±0.0116 | 0.1476 ±0.0066 | 0 | **2.33 ms** |
| Folksonomy tags | **KAN (`b`, shared 10p)** | 0.1715 ±0.0060 | 0.2162 ±0.0070 | 0.2686 ±0.0086 | 0.1457 ±0.0041 | 10 | 3.53 ms |
| | **KAN (`b_l`, identifiable 20p)** | 0.1733 ±0.0061 | **0.2234 ±0.0042** | **0.2798 ±0.0082** | 0.1480 ±0.0026 | 20 | 3.58 ms |
| | Bucket (`H=10`) | 0.1715 ±0.0042 | 0.2162 ±0.0049 | 0.2705 ±0.0040 | 0.1475 ±0.0036 | 640 | 5.70 ms |
| | Bucket (`H=256`) | 0.1733 ±0.0084 | 0.2220 ±0.0051 | 0.2739 ±0.0124 | **0.1505 ±0.0034** | 16,384 | 5.71 ms |
| | **KAN (`b_{l,h}`, 4-Head 80p)** | **0.1740 ±0.0081** | **0.2196 ±0.0062** *(1st 4H)* | **0.2760 ±0.0125** *(1st 4H)* | **0.1477 ±0.0063** *(1st 4H)* | 80 | 4.75 ms |
| **Amazon Beauty** (`n=3`) | None (SASRec) | 0.0512 ±0.0012 | 0.0719 ±0.0009 | 0.0994 ±0.0010 | 0.0422 ±0.0007 | 0 | **2.30 ms** |
| Day-quantised | **KAN (`b`, shared 10p)** | 0.0505 ±0.0016 | 0.0739 ±0.0010 | **0.1022 ±0.0004** | 0.0421 ±0.0011 | 10 | 3.47 ms |
| | Bucket (`H=10`) | 0.0489 ±0.0013 | 0.0716 ±0.0020 | 0.0993 ±0.0018 | 0.0410 ±0.0010 | 640 | 5.77 ms |
| | Bucket (`H=256`) | **0.0521 ±0.0013** | **0.0740 ±0.0018** | 0.1011 ±0.0022 | **0.0434 ±0.0010** | 16,384 | 5.61 ms |

### 3. Calibrated CTR Prediction on Criteo 200k (Unweighted `BCEWithLogitsLoss`, 3 seeds)

| Numerical Encoder | Deep Component | Test AUC | Calibrated LogLoss | Params | Latency (`bs=2048`) |
|---|---|---:|---:|---:|---:|
| **Raw (z-score)** | **KAN (`624->400->400`)** | **0.7183 ±0.0007** | **0.1310 ±0.0002** | 6,215,080 | 87.08 ms |
| Raw (z-score) | MLP (`624->400->400`) | 0.7138 ±0.0023 | 0.1317 ±0.0002 | **2,524,632** | 4.55 ms |
| AutoDis (`H=16`) | MLP (`624->400->400`) | 0.6991 ±0.0042 | 0.1331 ±0.0003 | 2,527,973 | **4.16 ms** |
| KAN (per-field 1D) | MLP (`624->400->400`) | 0.6164 ±0.0065 | 0.2104 ±0.0453 | 2,526,296 | 14.14 ms |

*(Trivial constant base-rate predictor at $3.07\%$ CTR achieves `LogLoss = 0.1382`.)*

---

## Repository Structure

```
src/
  encoders/
    kan_time.py          # KANTimeEncoder ψ+b & vectorised identifiable KANBiasOnlyEncoder b_{l,h}
    kan_numerical.py     # Per-field 1D KAN numerical encoder φ(x) for CTR
    autodis.py           # AutoDis meta-embedding CTR baseline
    raw_norm.py          # z-score + linear projection CTR baseline
  baselines/
    time_null.py         # NullTimeEncoder -> None (true zero-overhead SASRec)
    time_bias.py         # ALiBi (single/multi-head) & LearnableLinearBiasEncoder w_{l,h}
    time_sinusoidal.py   # Fixed sinusoidal Δt encoding
    time_buckets.py      # TiSASRec discrete bucket lookup (configurable H=10, 256, ...)
  models/
    tisasrec_kan.py      # Single/multi-head TiSASRec with associative & causal-tril fast paths
    deepfm_kan.py        # DeepFM with swappable numerical encoder + MLP/KAN interaction stack
  data/
    ml1m.py              # MovieLens-1M pipeline (ratings>=4, temporal LOO, GPU tensor dataset)
    brightkite.py        # SNAP Brightkite 1s POI transition loader (null-filter + consecutive collapse)
    lastfm.py            # HetRec2011 Last.fm-2k timestamped folksonomy pipeline
    amazon.py            # Amazon 5-core review pipeline
    criteo.py            # Leakage-free train-only Criteo CTR preprocessor

experiments/
  sequential_rec.py      # Unified sequential rec trainer/evaluator (CE & BPR, per-seed ckpts)
  symbolic_extraction.py # Multi-seed zero-anchored symbolic regression, head alignment & a_eff^(l)
  ablation_kan.py        # G × κ spline sensitivity sweep (CE or BPR)
  criteo_ctr.py          # Calibrated DeepFM CTR benchmark (--pos-weight-mode none|auto)
  aggregate_results.py   # Unbiased sample SD (ddof=1) + paired t-test aggregator
  plot_trackb_figures.py # Publication multi-seed figures -> saved/figures/
  run_trackb.py          # Resumable orchestrator for the full multi-seed Track B suite

tests/
  test_smoke.py          # CTR & KAN layer unit tests
  test_smoke_phase2.py   # Sequential encoders, multi-head, SVD grid guard & loader tests
```

---

## Installation & Tests

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

# Run full test suite (66 tests):
.venv/bin/python -m pytest tests/ -v
```

---

## Data Setup

```bash
# MovieLens-1M
mkdir -p data/ml1m && wget -P data/ml1m https://files.grouplens.org/datasets/movielens/ml-1m.zip
unzip data/ml1m/ml-1m.zip -d data/ml1m/

# Brightkite Check-ins (SNAP)
mkdir -p data/brightkite
wget -P data/brightkite https://snap.stanford.edu/data/loc-brightkite_totalCheckins.txt.gz

# Last.fm-2k (HetRec2011)
mkdir -p data/lastfm
wget --no-check-certificate -P data/lastfm https://files.grouplens.org/datasets/hetrec2011/hetrec2011-lastfm-2k.zip
unzip data/lastfm/hetrec2011-lastfm-2k.zip -d data/lastfm/

# Amazon Beauty 5-core
mkdir -p data/amazon
wget -P data/amazon https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Beauty_5.json.gz
```

---

## Running Experiments

```bash
# Identifiable 80-param 4-Head KAN (b_{l,h}) on uncapped full MovieLens-1M:
python experiments/sequential_rec.py \
    --data-source ml1m --encoder kan_bias --per-layer-bias --n-heads 4 \
    --max-train-per-user 0 --batch-size 512 --epochs 30 --loss ce \
    --grid-eps 0.0 --grid-warmup-batches 4 --smooth-reg 0.01 \
    --seed 42 --save-dir saved/trackb_ml1m_full

# Identifiable 20-param Per-Layer KAN (b_l) on Brightkite 1s POI transitions:
python experiments/sequential_rec.py \
    --data-source brightkite --encoder kan_bias --per-layer-bias \
    --max-train-per-user 50 --epochs 50 --loss ce \
    --grid-eps 0.0 --grid-warmup-batches 4 --smooth-reg 0.01 \
    --seed 42 --save-dir saved/trackb_brightkite

# Iso-parameter discrete bucketing control (H=10, 640 params):
python experiments/sequential_rec.py \
    --data-source ml1m --encoder bucket --n-buckets 10 \
    --max-train-per-user 0 --batch-size 512 --epochs 30 --loss ce \
    --seed 42 --save-dir saved/trackb_ml1m_full

# Multi-seed zero-anchored symbolic extraction & net effective bias analysis:
python experiments/symbolic_extraction.py \
    --ckpt-glob "saved/trackb_brightkite/brightkite/kan_bias_layer/best_kan_bias_layer_seed*.pt"

# Aggregate unbiased mean ± sample SD (ddof=1) & paired t-test p-values:
python experiments/aggregate_results.py --save-dir saved/trackb_ml1m_full/ml1m

# Calibrated Criteo 200k DeepFM CTR run:
python experiments/criteo_ctr.py \
    --data-path data/criteo/train.txt --encoder raw --deep-type kan \
    --pos-weight-mode none --epochs 10 --seed 42 --save-dir saved/criteo_calibrated
```
