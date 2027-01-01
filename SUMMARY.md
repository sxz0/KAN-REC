# KAN-REC — Consolidated Experimental & Methodological Summary

**Title:** Beyond Discrete Time Buckets: Continuous KAN Splines and Identifiable Temporal Biases for Sequential Recommendation  
**Status:** All Track B code upgrades, 66 unit tests, multi-seed GPU benchmarks (203 sequential runs + 12-cell CE spline sensitivity sweep + 15 calibrated CTR runs), and multi-seed symbolic extractions complete.  
**Last updated:** 2027-01-01

---

## 1. Core Thesis & Architectural Design

Mapping a scalar continuous relative time interval $\Delta t_{ij} = |t_i - t_j| \in \mathbb{R}_+$ into an attention bias or temporal representation matches the exact univariate structure of a 1D Kolmogorov–Arnold B-spline, avoiding both the step discontinuities and $d \times H = 16{,}384$-parameter table of TiSASRec discrete bucketing and the $19.1\times$ inference latency penalty of wide multivariate KAN stacks.

### Key Methodological Contributions
1. **Identifiability of Temporal Attention Biases (`KAN (b_{l,h})` vs. `KAN (ψ+b)`):**
   - In hybrid content–time attention (`KAN (ψ+b)`, `650` params), row-wise softmax shift invariance and collinearity with the layer-specific mean query/key projection $\bar{a}_\psi^{(l)}(\widetilde{\Delta t})$ make raw $b(\widetilde{\Delta t})$ unidentifiable unless evaluated via the **net effective layer bias** $a_{\text{eff}}^{(l)}(\widetilde{\Delta t}) = \tilde{b}(\widetilde{\Delta t}) + \bar{a}_\psi^{(l)}(\widetilde{\Delta t})$.
   - **`KAN (b_{l,h})`** (`KANBiasOnlyEncoder` with `--per-layer-bias` and `--n-heads H`) sets $\psi \equiv \mathbf{0}$ and parameterises all $N \times H_{\text{head}}$ temporal logit biases via a single vectorised `KANLinear(1, N * H_head)` (`20` single-head or `80` four-head params) sharing **one** Cox–de Boor basis evaluation. Once zero-anchored at $t_{\min}$ ($\tilde{b}(t_{\min}) = 0$), every curve $\tilde{b}^{(l,h)}(\widetilde{\Delta t})$ is **100% uniquely identifiable**.
2. **Exact Fast Paths in `TiSASRec`:**
   - **Associative content–time projection:** $\mathbf{Q}_i^\top(\mathbf{W}_{TK}\mathbf{T}_{ij}) = (\mathbf{W}_{TK}^\top\mathbf{Q}_i)^\top\mathbf{T}_{ij}$, cutting projection complexity from $\mathcal{O}(B L^2 d^2)$ to $\mathcal{O}(B L d^2 + B L^2 d)$.
   - **Causal lower-triangular evaluation:** Evaluates time encoders strictly on $j \le i$ ($L(L+1)/2 = 210$ vs. $400$ pairs at $L=20$), saving `47.5%` of spline forward/backward work with bit-identical pre-mask logits.
   - **Zero-overhead `NullTimeEncoder`:** Returns `None` so SASRec executes in `2.28–2.40 ms/batch` (`bs=256`).
3. **Three Mandatory PyTorch / B-Spline Numerical Safeguards:**
   - **Duplicate-knot guard:** Enforces $\epsilon_{\text{grid}} \ge 0.05$ when bursty $\Delta t = 0$ ties collapse quantile knot spacing below $10^{-4}$, preventing Cox–de Boor `0/0 = NaN`.
   - **CPU SVD (`gelsd`) `update_grid` projection:** Avoids silent CUDA cuSOLVER QR (`gels`) rank-deficiency `NaN`s at grid sizes $G \ge 10$.
   - **Interior-support regularisation & symbolic fitting:** Restricts curvature smoothness ($\lambda_{\text{smooth}} = 0.01$) and non-linear least-squares symbolic fitting strictly to $[\max(\log 2, \xi_\kappa) + 10^{-3}, \xi_{G+\kappa} - 10^{-3}]$, with canonical within-seed head sorting ($h_{(1)}\dots h_{(H)}$) by temporal drift $\Delta \tilde{b}^{(l,h)}$.

---

## 2. Datasets & Evaluation Protocol

All sequential benchmarks use chronological leave-one-out splitting, full-catalogue ranking (zero negative sampling at test time), unbiased sample standard deviations (`ddof=1`), and synchronised CUDA forward latency on an NVIDIA GTX 1650 Max-Q GPU.

| Dataset | Domain | Users | Items | Interactions | Mean / Med Len | Timestamp Regime |
|---|---|---:|---:|---:|---:|---|
| **MovieLens-1M** | Movie ratings ($\ge 4$) | 6,034 | 3,533 | 575,272 | 95.3 / 58 | 1s Unix; uncapped (`557,170` win) & `cap=10, 50` |
| **Brightkite** | Physical POI transitions | 6,777 | 3,959 | 257,130 | 37.9 / 12 | 1s ISO-8601; `35.2%` sub-day, consecutive repeats collapsed |
| **Last.fm-2k** | Artist folksonomy tags | 1,163 | 4,310 | 54,302 | 46.7 / 20 | 1s Unix; rapid tag bursts + enduring taste (`n=5` seeds) |
| **Amazon Beauty** | Product reviews ($\ge 4$) | 14,993 | 12,086 | 130,455 | 8.7 / 6 | UTC-midnight day-quantised ($t \bmod 86{,}400 = 0$) |

---

## 3. Consolidated Results (`ddof=1`)

### 3.1 Uncapped Full MovieLens-1M (`saved/trackb_ml1m_full/ml1m`, `557,170` windows, CE, `bs=512`, 30 epochs, 3 seeds)
- **Single-head (`H_head=1`):**
  - `KAN (ψ+b)` (`650p`): **`0.1400 ±0.0022` HR@5, `0.2220 ±0.0013` HR@10, `0.3253 ±0.0003` HR@20, `0.1157 ±0.0003` NDCG@10** (`16.39 ms`) — beats `Bucket (H=256)` (`16,384p`: `0.2199`, paired $p=0.0029$), `Bucket (H=10)` (`640p`: `0.2172 / 0.1122`, $p=0.034$ NDCG@10), and `None` (`0.2147 / 0.1121`, $p=0.022$).
  - `KAN (b_l)` (`20p`): `0.1385 / 0.2193 / 0.3211 / 0.1156` (`6.76 ms` vs. `10.93 ms` Bucket) — matches `Bucket (H=256)` NDCG@10 to 4 decimal places with $819\times$ fewer temporal params.
- **Four-head (`H_head=4`):**
  - **`KAN (b_{l,h})` (`80p`):** **`0.1434 ±0.0022` HR@5, `0.2275 ±0.0007` HR@10, `0.3307 ±0.0013` HR@20, `0.1193 ±0.0000` NDCG@10** (`8.98 ms`) — beats 4-Head SASRec (`0.2170 / 0.1143`, $p=0.014$ HR@10, $p=0.022$ NDCG@10), 4-Head ALiBi (`0.2219 / 0.1160`), 4-Head Linear (`0.2248 / 0.1186`), `Bucket (H=256)` ($p=0.026$ HR@10, $p=0.019$ NDCG@10), and full-data RecBole `BERT4Rec` (`0.2092 / 0.1067`) & `NARM` (`0.2187 / 0.1159`).

### 3.2 MovieLens-1M Supervision & Data-Cap Study (`saved/trackb_ml1m_cap50/ml1m`, `bs=256`, 50 epochs, 3 seeds)
- Switching `cap=50` from single-negative BPR to full-softmax CE lifts HR@10 by **`+42–53%`** (`0.131–0.139 -> 0.191–0.206`).
- At `cap=50` CE, `Bucket (H=10)` again collapses (`0.1935 / 0.1000` vs. SASRec `0.1913 / 0.1002`), while 4-Head `KAN (b_{l,h})` (`80p`, `4.76 ms`) achieves **`0.1292 / 0.2062 / 0.3084 / 0.1089`** ($p=0.040$ vs. 4-Head SASRec, $p=0.0061$ vs. `Bucket H=256`).

### 3.3 Brightkite (`saved/trackb_brightkite/brightkite`, `n=3`), Last.fm-2k (`saved/trackb_lastfm/lastfm`, `n=5`), Amazon Beauty (`saved/trackb_amazon/amazon_beauty`, `n=3`)
- **Brightkite:** Fixed negative ALiBi hurts SASRec (`0.6702` vs. `0.6723` HR@10), whereas `20p` `KAN (b_l)` (`0.6129 / 0.6745 / 0.7341 / 0.5383`, `3.66 ms`) and `650p` `KAN (ψ+b)` (`0.6120 / 0.6742 / 0.7321 / 0.5403`) beat `Bucket (H=256)` (`0.6094 / 0.6708 / 0.7287 / 0.5374`) across all 4 metrics.
- **Last.fm-2k (`n=5`):** Per-layer `KAN (b_l)` (`20p`) lifts HR@10 by `+0.0072` over shared `KAN (b)` (`10p`, `0.2162 -> 0.2234 ±0.0042`, tying ALiBi with $2.4\times$ lower SD and beating `Bucket H=256` `0.2220` and `Bucket H=10` `0.2162`). In 4-head mode, `80p` `KAN (b_{l,h})` leads all 4 metrics (`0.1740 / 0.2196 / 0.2760 / 0.1477`).
- **Amazon Beauty:** Day-quantised timestamps ($t \bmod 86{,}400 = 0$) and median length 6 leave sub-day splines unsupported; `10p` shared `KAN (b)` (`0.0739 ±0.0010` HR@10, `0.1022 ±0.0004` HR@20) matches `Bucket (H=256)` (`0.0740`) while `Bucket (H=10)` drops to `0.0716`.

### 3.4 Full-Softmax CE $G \times \kappa$ Sensitivity (`saved/ablation_kan_ce_lastfm`)
- All 12 cells ($G \in \{3,5,10,20\} \times \kappa \in \{2,3,4\}$) train `NaN`-free with CPU SVD knot projection; accuracy peaks on the $G \in \{5, 10\}, \kappa \in \{2, 3\}$ plateau ($G=10,\kappa=2$: `0.1550` NDCG@10 / `0.2390` HR@10; default $G=5,\kappa=3$: `0.1530` / `0.2313`).

### 3.5 Calibrated Criteo 200k DeepFM CTR (`saved/criteo_calibrated`, unweighted `BCEWithLogitsLoss`, 3 seeds)
- `Raw + KAN deep`: **`0.7183 ±0.0007` AUC, `0.1310 ±0.0002` LogLoss** (`87.08 ms`, `6.22M` params) vs. `Raw + MLP deep`: `0.7138 ±0.0023` AUC, `0.1317 ±0.0002` LogLoss (`4.55 ms`, `2.52M` params; `19.1×` faster) and `AutoDis + MLP`: `0.6991` AUC, `0.1331` LogLoss (`4.16 ms`). Per-field KAN numerical encoders underperform on positive-starved heavy-tailed counts (`0.6164` AUC, `0.2104` LogLoss).
