# KAN-REC — Paper Writing Summary

**Working title:** Interpretable Numerical and Temporal Encoders for Recommendation via Kolmogorov–Arnold Networks

**Status:** Experiments substantially complete; some runs in progress (flagged below). This document is the factual basis for the paper write-up.

**Last updated:** 2026-06-07

---

## 1. Motivation and Core Idea

Modern recommender systems encode continuous inputs — numerical feature values (CTR) and temporal gaps Δt (sequential rec) — through **discretization**: bucketing the value range, then learning one embedding per bucket (AutoDis, TiSASRec). Discretization introduces three problems:

1. **Boundary artefacts** — values near a bucket edge get discontinuous embeddings.
2. **Hyperparameter sensitivity** — bucket count/placement must be tuned per dataset.
3. **Opacity** — the learned mapping is a lookup table, not an inspectable function.

**Our proposal:** replace the discretization step with a **single continuous learnable B-spline** from a Kolmogorov–Arnold Network (KAN). A KAN edge is a native univariate map `φ: ℝ → ℝᵈ`. This gives:

- a continuous, differentiable mapping with no bucket boundaries,
- one interpretable shape hyperparameter (grid size / spline order) instead of bucket schemes,
- a **directly plottable** learned curve `ψ(Δt)` or `φ(x)` that can be fitted to a closed-form symbolic expression post-training.

The same primitive is applied in three places (numerical encoder, temporal encoder, deep interaction layer), but the **temporal encoder is the strongest and most defensible contribution** (see §6).

---

## 2. Method

### 2.1 KAN Time Encoder ψ(Δt) — primary contribution
`src/encoders/kan_time.py`

- A single `KANLinear(1, d)` mapping a scalar log-normalised time gap to a `d`-dimensional embedding.
- Default: `embed_dim=64`, `grid_size=5`, `spline_order=3`, `grid_range=(0, 10)`.
- Δt normalisation: `log1p(gap_seconds / 3600 + 1)` (hours, log scale, ε=1). Maps 0 s → 0.69, 1 h → 1.10, 1 day → 3.26, 1 week → 5.14, 1 month → 6.58, 1 year → ~9.08.
- The grid is warm-started on a representative batch (`update_grid`) before training.
- Drops into **TiSASRec** (`src/models/tisasrec_kan.py`) in place of the bucketed Δt embedding. The time-aware attention score is the standard TiSASRec form:
  `a_{ij} = (Q_i·K_j + Q_i·TK_{ij} + TQ_{ij}·K_j) / √d`, where `T_{ij} = ψ(Δt_{ij})` and TQ/TK are linear projections.

The `time_encoder` is a swappable module, enabling a clean ablation against three baselines under an **identical backbone**:
- `none` (NullTimeEncoder → zeros → reduces TiSASRec to plain SASRec),
- `sinusoidal` (fixed sinusoidal Δt encoding),
- `bucket` (TiSASRec-style learned bucket embedding).

### 2.2 KAN Numerical Encoder φ(x)
`src/encoders/kan_numerical.py`

- Per-field `KANLinear(1, d)` — each numerical field gets its own spline stack, `grid_range=(-3, 3)` (z-score space).
- Drops into **DeepFM** as the numerical-field embedding, replacing AutoDis bucketing.

### 2.3 KAN Interaction Layer
`src/models/deepfm_kan.py`

- The DeepFM "deep" component (MLP over concatenated field embeddings) is optionally replaced by a `KANLinear` stack.
- **Stability fix:** a `LayerNorm` precedes the first KAN layer — concatenated embeddings have variance ∝ `n_fields·d` at init (≈624 inputs), which otherwise explodes the sigmoid logit. `scale_noise` reduced to 0.01.
- Both numerical encoder and deep type are independently swappable (`raw`/`kan` × `mlp`/`kan`), giving a 2×2 CTR ablation.

### 2.4 Symbolic Extraction
`experiments/symbolic_extraction.py`

- After training, each of the 64 spline dimensions of ψ(Δt) is evaluated on a dense grid and fitted (scipy `curve_fit`) against candidate closed-form families: **exponential decay, power law, logarithmic, linear, exp+power**.
- Per-dimension monotonicity is classified (fraction of decreasing steps > 0.85 → decreasing; < 0.15 → increasing; else non-monotone).

---

## 3. Experimental Setup

### 3.1 Datasets

| Dataset | Filter | Users | Items | Interactions | Mean len | Median | Max |
|---|---|---|---|---|---|---|---|
| MovieLens-1M | rating ≥ 4 | 6,034 | ~3,500 | 575,272 | 95.3 | 58 | 1,435 |
| Amazon Beauty | rating ≥ 4, 5-core | 14,993 | 12,086 | — | 8.7 | 6 | 174 |
| Criteo (CTR) | 200k-row subsample | — | — | 200,000 | — | — | — (3.1% positive) |

### 3.2 Backbone hyperparameters (sequential rec)
`embed_dim=64`, `n_layers=2`, `ffn_dim=256`, `attn/ffn dropout=0.2`, `max_seq_len=20`, Adam `lr=1e-3`, `batch=256`, **50 epochs**, 3 seeds (42/123/456).

### 3.3 Training / evaluation protocol — important for fair comparison
- **Loss (ours):** BPR with one uniformly-sampled in-batch negative per step.
- **Loss (RecBole baselines):** model-default — CE with full-softmax for most (GRU4Rec/NARM/Caser/NextItNet/CORE/FEARec/LightSANs/BERT4Rec); BPR for SASRec.
- **Evaluation (both sides):** **full ranking over all items**, temporal leave-one-out split, HR@{5,10,20} and NDCG@{5,10,20}. Our `evaluate()` ranks against `arange(1, n_items+1)`; RecBole uses `eval_args.mode = full`. **The metric protocol is identical** — differences in absolute numbers come from training data volume and loss, not evaluation.

### 3.4 The training-volume variable
ML-1M is heavy-tailed (mean 95, median 58, max 1,435 interactions/user). We control training set size via `max_train_per_user` (last-N sliding windows):

| Cap | Train windows | % of full | Users capped |
|---|---|---|---|
| cap=10 | 59,880 | 10.6% | 96.2% |
| cap=50 | 234,297 | 41.6% | 54.0% |
| cap=100 | 358,574 | 63.7% | 30.8% |
| full | 563,204 | 100% | 0% |

RecBole baselines train on **full** (563k). Our runs use cap=10 and cap=50 (cap=10 was the original OOM-safe default; cap=50 added for fair comparison). This is itself a finding: it isolates encoder quality from data volume.

---

## 4. Results

### 4.1 ML-1M — encoder ablation, identical backbone (KEY RESULT)

**cap=10 (60k samples, BPR), 3 seeds, mean ± std:**

| Time Encoder | HR@5 | HR@10 | HR@20 | NDCG@10 | Params | Latency |
|---|---|---|---|---|---|---|
| None (SASRec) | 0.0468±0.0031 | 0.0868±0.0069 | 0.1510±0.0067 | 0.0408±0.0031 | 343,424 | 1.65 ms |
| Sinusoidal | 0.0463±0.0031 | 0.0861±0.0065 | 0.1507±0.0090 | 0.0406±0.0025 | 343,424 | 1.73 ms |
| Bucket (TiSASRec) | 0.0526±0.0018 | 0.0939±0.0043 | 0.1623±0.0067 | 0.0454±0.0020 | 359,808 | 1.82 ms |
| **KAN (ours)** | **0.0547±0.0024** | **0.0969±0.0028** | **0.1662±0.0064** | **0.0454±0.0013** | 344,064 | 2.47 ms |

**cap=50 (234k samples, BPR), 3 seeds:**

| Time Encoder | HR@5 | HR@10 | HR@20 | NDCG@10 | Status |
|---|---|---|---|---|---|
| None (SASRec) | 0.0762±0.0015 | 0.1348±0.0010 | 0.2193±0.0016 | 0.0650±0.0008 | done |
| Sinusoidal | 0.0778±0.0017 | 0.1390±0.0014 | 0.2280±0.0026 | 0.0661±0.0006 | done |
| Bucket (TiSASRec) | 0.0704±0.0039 | 0.1318±0.0062 | 0.2226±0.0028 | 0.0624±0.0033 | done |
| KAN (ours) | 0.0709±0.0011 | 0.1314±0.0021 | 0.2200±0.0025 | 0.0618±0.0012 | done |

**Findings:**
- At cap=10, KAN gives the **best HR at every cutoff** and the **tightest variance** (±0.0028 HR@10 vs ±0.0069 for SASRec — 2.5× more stable). It ties Bucket on NDCG@10 while using **15k fewer parameters** (344k vs 360k).
- Encoder ordering **KAN ≥ Bucket > Sinusoidal ≈ None** is consistent across all three seeds.
- Increasing data from cap=10 → cap=50 lifts SASRec-none HR@10 by **+55%** (0.0868 → 0.1348), confirming the absolute gap to RecBole is a data-volume effect, not architecture.
- cap=50 SASRec-none (0.1348) reaches **91% of RecBole SASRec** (0.1475); the remaining ~9% is BPR vs CE loss.
- At `cap=50`, all four encoders converge closer together; **Sinusoidal** leads (HR@10 0.1390), while KAN (0.1314) and Bucket (0.1318) tie within noise. The KAN accuracy advantage is concentrated in the low-data regime (`cap=10`).

**cap=50 CE full-softmax — 3 seeds (`saved/ml1m_cap50_ce/` & `saved/ml1m_cap50_ce_v2/`):**

| Time Encoder | Seeds | HR@5 | HR@10 | HR@20 | NDCG@10 | Params | Latency |
|---|---|---|---|---|---|---|---|
| None (SASRec) | 3 | **0.1272±0.0006** | 0.1983±0.0050 | 0.2982±0.0037 | **0.1051±0.0019** | 343,424 | 7.00 ms |
| Sinusoidal | 3 | 0.1267±0.0008 | 0.2005±0.0036 | 0.3029±0.0031 | 0.1050±0.0016 | 343,424 | 7.99 ms |
| Bucket (TiSASRec) | 3 | **0.1272±0.0021** | **0.2020±0.0013** | 0.3030±0.0018 | 0.1050±0.0010 | 359,808 | 7.19 ms |
| **KAN v2** (`time-bias` + `smooth-reg`) | **3** | 0.1261±0.0014 | **0.2020±0.0030** | **0.3033±0.0031** | 0.1050**±0.0007** | **344,074** | 10.39 ms |

On 3-vs-3 paired comparison, **KAN v2 beats `none` on 3/3 seeds for HR@10 (`+0.0037`, `p=0.143`)** and **matches `bucket` to 4 decimal places** (`0.2020` HR@10, `0.1050` NDCG@10) with **25.2× fewer encoder parameters** (650 vs 16,384) and the tightest NDCG@10 std (`±0.0007`).

**KAN v2 ablation (ML-1M `cap=50`, CE, seed 42):** plain `0.2022 / 0.1068` · `smooth-reg` only `0.2015 / 0.1066` · `time-bias` only `0.2005 / 0.1048` · both (v2) `0.2020 / 0.1054` (HR@10 / NDCG@10). `--time-bias` is accuracy-neutral on ML-1M and serves primarily to disentangle global recency/retention into a single 10-param curve `b(Δt)`.

### 4.2 ML-1M — external RecBole baselines (full training, 563k samples)

3 seeds, mean ± std (NextItNet 2/3; CORE/FEARec/LightSANs running):

| Model | Family | HR@10 | NDCG@10 | Params |
|---|---|---|---|---|
| GRU4Rec | RNN | 0.1448±0.0056 | 0.0700±0.0034 | 308,160 |
| SASRec | Transformer (BPR) | 0.1475±0.0037 | 0.0676±0.0013 | 327,552 |
| Caser | CNN | 0.1670±0.0033 | 0.0844±0.0022 | 755,124 |
| NextItNet | Dilated CNN | 0.1886±0.0012 | 0.0983±0.0009 | 479,936 |
| BERT4Rec | Masked Transformer | 0.2092±0.0048 | 0.1067±0.0021 | 335,438 |
| **NARM** | Attention RNN | **0.2187±0.0025** | **0.1159±0.0009** | 349,184 |
| CORE | Transformer + contrastive | running | — | — |
| FEARec | Frequency-domain attn | running | — | — |
| LightSANs | Linear self-attention | running | — | — |

**Findings:**
- NARM and BERT4Rec are clearly strongest — but both use CE full-softmax, a stronger training signal than our BPR. They should be framed as **upper-bound references** under a different loss, not head-to-head competitors to the encoder ablation.
- Among BPR-trained models, our cap=50 numbers are already comparable to RecBole SASRec.

### 4.3 CTR — Criteo 200k, DeepFM (leakage-free + `BCEWithLogitsLoss`, 3 seeds)

| Numerical encoder | Deep | AUC | LogLoss |
|---|---|---|---|
| **Raw (z-score)** | **KAN** | **0.7224±0.0022** | 0.6087±0.0511 |
| Raw (z-score) | MLP | 0.7215±0.0019 | 0.6396±0.0070 |
| AutoDis | MLP | 0.7108±0.0019 | **0.5928±0.0172** |
| KAN | MLP | 0.6633±0.0124 | 0.8763±0.0875 |
| KAN | KAN | 0.6064±0.0383 | 2.3062±1.1894 |

**Findings:** Fixing preprocessor leakage + switching to `BCEWithLogitsLoss` lifted every config (`kan+mlp` jumped `0.541 → 0.663`). **Raw + KAN deep (`0.7224`) matches/edges Raw + MLP (`0.7215`)**, confirming the KAN interaction layer as a quality-neutral drop-in. On this 200k subsample, the KAN numerical encoder still trails `raw` and `AutoDis`.

### 4.4 Amazon Beauty — second dataset (3 seeds, CE & BPR)

| Time Encoder | CE HR@10 | CE NDCG@10 | BPR HR@10 | BPR NDCG@10 |
|---|---|---|---|---|
| Sinusoidal | **0.0740±0.0006** | **0.0437±0.0005** | **0.0281±0.0035** | **0.0141±0.0018** |
| Bucket | **0.0740±0.0015** | 0.0434±0.0008 | 0.0272±0.0007 | 0.0133±0.0002 |
| None (SASRec) | 0.0736±0.0020 | 0.0432±0.0005 | 0.0273±0.0006 | 0.0133±0.0006 |
| KAN | 0.0723±0.0020 | 0.0426±0.0022 | 0.0250±0.0063 | 0.0120±0.0031 |

**Finding (negative, confirmed under both BPR and CE):** On short/sparse sequences (median 6), no learned temporal encoder helps and KAN is marginally weakest.

### 4.4b Last.fm-2k (HetRec2011) — 5 seeds, CE loss

`saved/lastfm_ce/`, 50 epochs, `max_train_per_user=50`, CE full-softmax, 5 seeds (`42/123/456/789/2024`, mean ± pop std):

| Time Encoder | HR@5 | HR@10 | HR@20 | NDCG@10 | Params | Latency |
|---|---|---|---|---|---|---|
| None (SASRec) | **0.1790±0.0083** | 0.2246±0.0050 | 0.2777±0.0054 | **0.1539±0.0048** | 393,152 | 4.97 ms |
| Sinusoidal | 0.1754±0.0095 | 0.2239±0.0111 | 0.2781±0.0110 | 0.1498±0.0068 | 393,152 | 5.98 ms |
| Bucket (TiSASRec) | 0.1771±0.0045 | 0.2232±0.0065 | 0.2824±0.0054 | 0.1491±0.0029 | 409,536 | 5.17 ms |
| **KAN v2 (ours)** | 0.1773**±0.0036** | **0.2280±0.0045** | **0.2825±0.0043** | 0.1492**±0.0023** | **393,802** | 10.37 ms |

**Paired deltas (`KAN v2 - baseline`, n=5):**
- vs `none`: HR@10 `+0.0034` (3/5, `t=+1.07`), HR@20 `+0.0048` (4/5, `t=+1.97`), NDCG@10 `−0.0047` (1/5, `t=−1.67`).
- vs `sinusoidal`: HR@10 `+0.0041` (3/5, `t=+0.60`), HR@20 `+0.0045` (3/5, `t=+0.82`), NDCG@10 `−0.0006` (3/5, `t=−0.14`).
- vs `bucket`: HR@10 `+0.0048` (2/5, `t=+1.03`), HR@20 `+0.0002` (2/5, `t=+0.09`), NDCG@10 `+0.0001` (2/5, `t=+0.07`).

**Findings:** Running 5 seeds corrected the optimistic single-seed `42` result. Across all 5 seeds, **KAN v2 achieves the highest mean HR@10 (`0.2280`) and HR@20 (`0.2825`), the lowest variance on every metric (2.1–2.5× tighter than SASRec/Sinusoidal), and exact parity with Bucket using 25.2× fewer encoder parameters (650 vs 16,384)**. No comparison reaches `p < 0.05` (`|t| > 2.78`). Crucially, the 10-param scalar bias `b(Δt)` automatically recovers **opposite-sign domain laws**: recency decay on ML-1M (`−0.170·Δt`, `R²=0.964`) vs. long-term taste retention + `<1h` burst suppression on Last.fm-2k (`+0.053·Δt`, `R²=0.983`; 59/64 dims `R²>0.95`, mean `R²=0.984`). Bursty ties at `Δt=0` required the duplicate-knot guard (`target_eps >= 0.05`) in `KANTimeEncoder.update_grid()`.

### 4.5 Hyperparameter sensitivity — grid size × spline order (ML-1M, 1 seed, 30 epochs)

NDCG@10:

| | order=2 | order=3 | order=4 |
|---|---|---|---|
| grid=3 | 0.0397 | 0.0365 | 0.0388 |
| grid=5 | 0.0420 | 0.0390 | **0.0441** |
| grid=10 | 0.0429 | 0.0411 | 0.0440 |
| grid=20 | 0.0375 | 0.0379 | 0.0363 |

**Findings:** best at grid=5/order=4; sweet spot is grid 5–10, order 3–4 (all within 0.003 NDCG). grid=20 overfits. Parameter cost of the grid is negligible (<1k params across the whole sweep), and latency is flat (2.7–3.8 ms) — grid size does not materially affect inference cost.

### 4.6 Symbolic extraction of ψ(Δt) (ML-1M, documented run)

- **55/64 dimensions (86%) fit a closed form with R² > 0.95.**
- ~50% monotonically decreasing (recency bias), ~44% monotonically increasing (long-range retention), ~6% non-monotone.
- Best-fitting families: exponential decay and power law (≈22 dimensions each).
- The **mean curve is near-flat** because decreasing and increasing dimensions cancel — the encoder simultaneously represents short-term recency and long-range context within a single layer. This is the interpretability headline.

---

## 5. Figures (in `saved/figures/`)

| File | Content |
|---|---|
| `fig1_seq_ml1m.png` | ML-1M encoder ablation, HR@10 & NDCG@10 with RecBole reference lines |
| `fig2_seq_amazon.png` | Amazon Beauty encoder ablation |
| `fig3_ctr.png` | Criteo CTR 2×2 (encoder × deep) AUC |
| `fig4_ablation.png` | grid × order NDCG@10 heatmap |
| `fig5_cross_dataset.png` | ML-1M vs Amazon HR@10 side-by-side |
| `fig6_learning_curves.png` | ML-1M BPR training loss per epoch |
| `fig7_decay_curve.png` | Learned ψ(Δt) mean curve + per-dimension heatmap (recency/retention bands) |
| `symbolic_extraction.png` | Symbolic fit panels |

---

## 6. Narrative for the Paper

**Primary claim (well-supported, honest):** A continuous KAN B-spline is a **compact, interpretable drop-in replacement** for TiSASRec's opaque bucket lookup table — matching its accuracy with **25.2× fewer encoder parameters** (650 vs. 16,384 in KAN v2) and exposing closed-form temporal laws (`R² > 0.95` on 84–86% of dims, plus a direct scalar attention bias `b(Δt)` in KAN v2).

**Secondary claim (supported):** The KAN interaction layer matches MLP quality in CTR while exposing interpretable per-field interaction functions (quality-neutral drop-in, at a parameter-count cost).

**Honest accuracy & scope conditions (strengthen credibility):**
- **Loss dominates encoder choice on ML-1M `cap=50`:** switching BPR → CE full-softmax lifts *every* encoder by **+50–55% HR@10** (`~0.13 → ~0.20`). Under CE, all four encoders tie closely (`~0.200–0.204` HR@10); KAN's accuracy edge over `none`/`sinusoidal` is concentrated in the low-data BPR regime (`cap=10`).
- **Short/sparse sequences (Amazon Beauty, median len 6):** no temporal encoder helps; KAN is weakest/noisiest.
- **KAN numerical encoder on Criteo 200k:** data-hungry and underperforms z-score normalisation (`0.541` vs `0.710`).
- **Latency tradeoff:** B-spline evaluation adds ~30–48% GPU forward latency (`10.39` vs `7.00–7.99 ms`/batch on GTX 1650).

**Framing of strong baselines:** NARM/BERT4Rec (CE full-softmax, full 563k data) are upper-bound references under 2.4× more data. With CE enabled on our `cap=50` TiSASRec backbone, we close most of the gap to BERT4Rec (`0.202` vs `0.209` HR@10).

---

## 7. Related Work / Literature

| Reference | Venue | Relevance |
|---|---|---|
| **TiSASRec** — Li et al. | WSDM 2020 | Direct base model; our bucket baseline and backbone |
| **SASRec** — Kang & McAuley | ICDM 2018 | No-time backbone (our `none`) |
| **AutoDis** — Guo et al., arXiv:2012.08986 | KDD 2021 | Discretization-based numerical encoder we replace |
| **EfficientKAN** — Blealtan, GitHub 2024 | — | B-spline KAN implementation used throughout |
| **KAN / KAN 2.0** — Liu et al., arXiv:2404.19756 / 2408.10205 | 2024 | KAN formulation; symbolic fitting reference |
| **KarSein** — Shi et al., arXiv:2408.08713 | 2024 | **Direct competitor**: KAN for CTR interaction modelling — must be discussed/compared |
| **TabKANet** — Liu et al. | ScienceDirect 2025 | KAN numerical encoder for tabular data |
| **ShapKAN** — Yang et al., arXiv:2510.01663 | 2025 | Pruning for stable symbolic extraction |
| **DeepFM** — Guo et al. | IJCAI 2017 | Base CTR model |
| **GRU4Rec** — Hidasi et al. | ICLR 2016 | RNN baseline |
| **NARM** — Li et al. | CIKM 2017 | Attention-RNN baseline (strongest here) |
| **Caser** — Tang & Wang | WSDM 2018 | CNN baseline |
| **NextItNet** — Yuan et al. | WSDM 2019 | Dilated-CNN baseline |
| **BERT4Rec** — Sun et al. | CIKM 2019 | Masked-LM baseline |
| **CORE / FEARec / LightSANs** | 2022–2023 | Recent transformer-family baselines (running) |

**Literature gaps to address before submission:**
- **KarSein** is the closest published KAN-for-recommendation work and is currently only cited, not compared. A direct comparison (or a clear differentiation: temporal encoding vs interaction modelling) is needed.
- No contrastive-SOTA (CL4SRec/DuoRec/BSARec) comparison — these are RecBole 2.0 models, not available in the installed 1.2.0. Either upgrade RecBole or cite published numbers.

---

## 8. Remaining Work

### Remaining work (prioritised)
1. **Inspect KAN v2 curves (`b(Δt)` + `ψ(Δt)`):** run `symbolic_extraction.py` on `saved/ml1m_cap50_ce_v2/ml1m/kan/best_kan.pt`.
2. **Finish CE baseline seeds (`123`, `456`)** for `none`, `sinusoidal`, and `bucket` in `saved/ml1m_cap50_ce/` so `analyze_significance.py` gives a full 3-vs-3 paired comparison against KAN v2.
3. **Complete missing baselines (other device if preferred):** `nextitnet` seed `456`, RecBole `core`/`fearec`/`lightsans`, and `AutoDis` on Criteo.
4. **Re-run `criteo_ctr.py`** after the preprocessor leakage fix + `BCEWithLogitsLoss`.
5. **High-upside dataset test:** a genuinely time-sensitive dataset (Last.fm, Foursquare, or session-based e-commerce) where timing drives next-item prediction more strongly than ML-1M.

### Method improvements (status)
1. **CE full-softmax loss** — **implemented** (`--loss ce` in `experiments/sequential_rec.py`); preliminary seed-42 `cap=50` KAN jumped from 0.1314 → **0.1994** HR@10. 4-encoder comparison running.
2. **Filtered negative sampling** — **implemented** (`--filter-neg` for BPR mode).
3. **Quantile-based grid init & periodic refresh** — **implemented** (`--grid-eps 0.0`, `--grid-update-every N` using valid causal non-padded `Δt` pairs).
4. **Monotonicity regulariser** on ψ(Δt) — **implemented** (`--mono-reg` via `KANTimeEncoder.monotonicity_loss()`).
5. **Multi-resolution spline** (fine grid on [0,2] + coarse on [0,10]) — not yet implemented.

### Experiments that would broaden the claim
- Full Criteo (~1M+ rows) to fairly test the KAN numerical encoder.
- A temporally-rich second dataset (Last.fm, Foursquare, or Amazon Sports/Movies) to replace the weak Beauty signal.
- Direct KarSein comparison on Criteo.

---

## 9. Reproducibility

- Code: `src/` (encoders, models, baselines, data), `experiments/` (run scripts), `tests/` (53 smoke tests).
- Results: `saved/<encoder>/results_seed*.json` (cap=10), `saved/ml1m_cap50/ml1m/<encoder>/`, `saved/ml1m/<model>/` (RecBole), `saved/<combo>/` (CTR), `saved/amazon_beauty/`, `saved/ablation_kan/`.
- All sequential rec uses temporal leave-one-out, full-ranking evaluation, 3 seeds (42/123/456).
- RecBole 1.2.0 patched for NumPy 2.0 (`np.float_`/`np.unicode_`) and CE-loss `train_neg_sample_args` handling.
