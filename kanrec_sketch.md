# Paper sketch: KAN-REC — Interpretable Feature-Based Recommendation via Kolmogorov-Arnold Numerical Encoders and Symbolic Scoring

> **Status:** sketch / pre-implementation
> **Venue targets:** RecSys 2026 / CIKM 2026 / SIGIR 2026 (full paper); WSDM 2027 as fallback.
> **Why this is novel:** KAN is used where it is *structurally* the right tool — scalar→embedding and symbolic extraction — not as a generic nonlinear block swapped for an MLP. Neither contribution exists in the recsys literature.

---

## 1. The core insight (the "so what")

Every feature-based recommender treats numerical features as second-class citizens. The canonical fix, AutoDis (KDD 2021), still requires a *discretization* step: it learns soft bucket boundaries and aggregates meta-embeddings. That is an approximation to what we actually want, which is a **continuous, field-specific, learnable mapping** from a raw scalar to an embedding vector.

A KAN edge *is* that mapping. Each field gets its own univariate spline (or rational function, or RBF) that maps `x_j ∈ ℝ` directly to `e_j ∈ ℝᵈ` — no buckets, no discretization, no hyperparameter `H` (number of meta-embeddings). This is not "KAN instead of MLP"; it is KAN doing the one thing it is uniquely suited for.

The same edge functions, after training, can be pruned and symbolically fitted to recover a **closed-form scoring formula** — a human-auditable expression like `ŷ ≈ log(price) − 0.4·Δt + f(age)`. That is KAN's second native capability: symbolic extraction. Together, the two form a coherent paper rather than two loosely stitched ideas.

---

## 2. Precise novelty boundary (read before writing the intro)

What exists:

| Paper | What they do | Why it is not this paper |
|---|---|---|
| AutoDis (KDD 2021) | Soft discretization + meta-embedding for numerical CTR features | Still discretization-based; no KAN; no symbolic output |
| TabKANet (ScienceDirect 2025) | KAN as numerical encoder for *generic tabular data* | Not recommendation; no symbolic extraction; no temporal encoding |
| KarSein (arXiv 2408) | KAN for high-order feature *interaction* in CTR | Interaction layer, not the encoding step; no symbolic extraction |
| CF-KAN (arXiv 2409) | KAN autoencoder for collaborative filtering | CF, not feature-based; no numerical encoder; no symbolic output |
| TiSASRec (WSDM 2020) | Time-interval aware self-attention | Fixed bucket/sinusoidal time encoding; no KAN |
| KAN-SR / CoxKAN | Symbolic extraction via KAN | Scientific / survival domains; not recommendation |

**What does not exist:** KAN as a continuous numerical encoder for recommendation features, benchmarked against AutoDis; KAN-based continuous temporal encoding benchmarked against TiSASRec; and symbolic extraction of a scoring formula from a trained recommendation KAN, with a faithfulness evaluation.

---

## 3. Architecture (see diagram)

```
Input fields
  ├─ Categorical  →  standard lookup embedding  (unchanged)
  ├─ Numerical    →  KAN numerical encoder       (contribution 1)
  └─ Temporal     →  KAN time encoder            (contribution 2)
           │
     Concatenate → flat feature vector x ∈ ℝᴺᵈ
           │
     KAN interaction layer  (shallow, EfficientKAN basis)
           │
     Prediction head  →  ŷ
           │
     [post-training]  Prune + symbolic fit  →  closed-form scoring rule  (contribution 3)
           │
     Faithfulness eval: Δ(ŷ_KAN, ŷ_symbolic), stability across seeds   (contribution 4)
```

### 3.1 KAN numerical encoder (the main encoding contribution)

For each numerical field `j`, define:

```
φⱼ : ℝ → ℝᵈ
eⱼ = φⱼ(xⱼ)       where φⱼ is a learnable spline (or RBF / rational) vector
```

Concretely, `φⱼ` is a stack of `d` independent univariate KAN edges — one per embedding dimension — sharing the same input `xⱼ`. Each edge is an EfficientKAN spline (B-spline with efficient gridded evaluation) or a FastKAN RBF (cheaper, approximate).

Properties AutoDis cannot achieve natively but this does:
- **No discretization** → no step-discontinuities at bucket boundaries
- **Monotonicity constraints** are trivially enforceable per-edge (useful for price, recency)
- **Smoothness** is controlled by the spline order, not a temperature hyperparameter
- **The learned curve `φⱼ` is directly plottable** → the encoder is already interpretable before symbolic extraction

Baseline: AutoDis (the direct competitor), FieldEmbed, raw normalization.

### 3.2 KAN time encoder (the temporal contribution)

For sequential / session-based settings with timestamps:

```
ψ : ℝ₊ → ℝᵈ
tₑ = ψ(Δt)         where Δt is the raw time gap in seconds / hours
```

Same mechanism as 3.1 but over time intervals. This replaces TiSASRec's time-difference bucketing and sinusoidal encoding. The learned `ψ` curve shows how fast user interest decays — directly readable from the spline shape.

Baseline: TiSASRec (bucketed Δt), raw sinusoidal, no temporal encoding.

### 3.3 KAN interaction layer

A shallow (1–2 layer) KAN over the concatenated embedding vector `x`. Per the Kolmogorov-Arnold representation theorem:

```
F(x) = Σᵢ φᵢ(xᵢ)
```

This learns per-field nonlinear response curves over the (already well-encoded) embedding. Use EfficientKAN or FastKAN here — not vanilla B-spline — to keep inference tractable. This is the same KAN location as KarSein, but the crucial difference is that our inputs are already *semantically meaningful* embeddings (not raw sparse IDs), so the univariate functions are approximating something the spline is actually good at.

Note: keep this shallow (1 hidden layer max). The symbolic extraction in 3.4 becomes intractable on deep KANs.

### 3.4 Symbolic extraction (the interpretability contribution)

After training, apply the two-stage pipeline (following KAN-SR / CoxKAN):

1. **Pruning:** zero out edges whose L1 norm is below a threshold (KAN's built-in sparsity via entropy regularization during training). ShapKAN-style Shapley scoring for robust importance estimation across seeds.
2. **Symbolic fitting:** for each surviving edge, fit a candidate from a small operator library `{log, exp, x², √x, 1/x, sigmoid, x}` via non-linear least squares. Accept if the R² exceeds a threshold (e.g. 0.98).
3. **Output:** a closed-form scoring expression, e.g.:
   ```
   ŷ ≈ 0.7·log(price + 1) − 0.4·Δt⁰·⁷ + 0.2·age + σ(recency)
   ```

This is the paper's payoff: a recommendation model whose scoring logic can be audited, tested for business constraints (e.g. "does the model penalise higher price?"), and reported to stakeholders.

### 3.5 Faithfulness evaluation (makes or breaks the interpretability claim)

The field's known failure mode is claiming interpretability without quantifying it. Do both:

- **Approximation gap:** `‖ŷ_KAN − ŷ_symbolic‖` on held-out test set. If this is small, the symbolic formula *is* the model.
- **Stability:** run extraction across ≥5 random seeds; report whether the same symbolic form is recovered each time. (This is the contribution of the in-context SR paper: vanilla KAN extraction is unstable; ShapKAN pruning improves this.)
- **Constraint audit:** for each field, does the extracted function's shape match domain expectations? (Price → score should be non-increasing; recency → score should be non-decreasing.) Report violation rate.

Without this block, reviewers at RecSys / SIGIR who know the XAI literature will reject the interpretability claim immediately.

---

## 4. Why KAN is right here and not somewhere else

The argument to make in the intro — and it must be crisp:

| Component | MLP approach | KAN approach | KAN advantage |
|---|---|---|---|
| Numerical encoder | Normalize + MLP head **or** AutoDis bucketing | Learnable spline `φ(x)` | No discretization; smooth; monotonicity-enforceable; directly plottable |
| Time encoder | Sinusoidal or bucketed Δt | Learnable spline `ψ(Δt)` | Continuous; temporal-decay shape is readable |
| Interaction | Deep MLP (black box) | Shallow KAN (edge functions) | Symbolic extraction tractable; per-field response curves visible |
| Interpretability | Post-hoc SHAP (approximate, unstable) | Intrinsic symbolic extraction | Faithful; stable; closed-form |

The FFN-swap paper (KAT → recsys) cannot make this argument. It uses KAN as a generic nonlinear block where the univariate-function structure is irrelevant. Here, every component exploits it.

---

## 5. Contribution axes (for the intro bullet list)

1. **KAN numerical encoder** for recommendation fields: first continuous, discretization-free numerical embedding in CTR/recommendation, benchmarked against AutoDis, DEER, and field embedding.
2. **KAN time encoder** for sequential/session rec: first continuous temporal encoding using learnable splines over Δt, benchmarked against TiSASRec and MEANTIME.
3. **End-to-end symbolic extraction pipeline** for recommendation scoring: first closed-form scoring rules derived from a trained recommendation model without post-hoc approximation.
4. **Faithfulness protocol** for KAN-based recommenders: approximation gap metric, stability analysis, domain-constraint audit — a reusable evaluation framework.

---

## 6. Experimental design

### 6.1 Settings

Two settings (paper can cover both, or pick one and defer the other):

- **CTR prediction** (numerical encoder + interaction focus): Criteo, Avazu, KDD2012, RecSys2015. Direct AutoDis comparison. Log-loss and AUC.
- **Session/sequential rec** (temporal encoder focus): ML-1M, Amazon (Beauty, Sports), Yelp, Steam. Direct TiSASRec comparison. HR@{5,10,20}, NDCG@{5,10,20}.

### 6.2 Baselines

CTR: DeepFM, DCNv2, AutoInt, xDeepFM — each with {raw norm, AutoDis, KAN encoder} as the numerical encoding module (ablation-friendly design). Include KarSein.

Sequential: SASRec, BERT4Rec, TiSASRec, MEANTIME, FMLP-Rec.

### 6.3 Ablations

| Ablation | Question |
|---|---|
| KAN encoder basis: B-spline vs EfficientKAN vs FastKAN/RBF vs rational | Which basis wins on accuracy/latency frontier? |
| KAN encoder only vs KAN time encoder only vs both | Are the two contributions additive? |
| KAN interaction: depth (0 vs 1 vs 2 layers) | Is the interaction layer needed on top of good encoding? |
| Symbolic fit threshold R² sweep | Accuracy–interpretability trade-off |
| Pruning strategy: L1 vs ShapKAN vs entropy | Stability of symbolic extraction |
| Monotonicity constraint on/off | Does constrained spline help accuracy? |

### 6.4 Protocol

- FuxiCTR / RecBole for reproducibility (reviewers expect this).
- Fixed seeds; report mean ± std over ≥3 seeds for headline numbers.
- Report inference latency and params alongside accuracy — the basis ablation is where the efficiency story lives.
- Full-ranking eval, not sampled (sampled metrics are a known replicability pitfall in sequential rec).
- Temporal leave-one-out split; state explicitly.

---

## 7. What could go wrong + mitigations

| Risk | Mitigation |
|---|---|
| KAN encoder ≈ AutoDis on accuracy | Lead with latency + no-discretization + symbolic extraction; accuracy parity is still a contribution if you're faster and interpretable |
| Symbolic extraction is unstable (different formulas across seeds) | Use ShapKAN pruning; report stability explicitly; frame instability as an open problem if it persists |
| Symbolic formula has large approximation gap | Report the gap honestly; propose depth-1 KAN as the sweet spot; don't overclaim interpretability |
| Reviewer: "this is just AutoDis with splines" | The mechanism is categorically different — no discretization, no meta-embeddings, no aggregation; the symbolic extraction does not exist in AutoDis at all |
| Reviewer: "KarSein already did KAN for CTR" | KarSein targets the *interaction* layer; we target the *encoding* step — orthogonal; combine both and you get a fully KAN-native pipeline |

---

## 8. Paper structure (draft section outline)

1. Introduction — the numerical feature problem, AutoDis's discretization limitation, KAN's native fit, three-line contribution list
2. Related work — numerical feature embedding (AutoDis, DEER, field embed), temporal encoding (TiSASRec, MEANTIME), symbolic regression (KAN-SR, CoxKAN), KAN in recsys (CF-KAN, KarSein, FourierKAN-GCF)
3. Preliminaries — KAN formalism, spline basis, symbolic extraction pipeline (3 paragraphs max)
4. KAN-REC model — 4.1 numerical encoder, 4.2 time encoder, 4.3 interaction layer, 4.4 prediction head
5. Symbolic scoring — 5.1 pruning (ShapKAN), 5.2 symbolic fitting, 5.3 faithfulness evaluation protocol
6. Experiments — CTR results, sequential results, ablations, latency table, case study (one dataset, plot learned φ curves and symbolic formula)
7. Analysis — curve shapes (do they match domain knowledge?), constraint audit, stability
8. Limitations and future work — deep interaction tractability, ID-embedding opacity, scaling
9. Conclusion

---

## 9. The one experiment to run first (this week)

Replace AutoDis in a DeepFM on Criteo with a 1-layer EfficientKAN encoder (one spline edge per numerical field). Measure:
- AUC / log-loss vs AutoDis baseline
- Inference latency per batch
- Whether the learned spline shapes are smooth and domain-consistent (plot them)

If the accuracy is within ±0.001 AUC and the splines are readable → proceed to full suite + symbolic extraction.
If the accuracy is worse → tune spline order and grid size; if still worse, the paper's lead shifts to symbolic extraction as the primary contribution with accuracy parity as a secondary claim.

---

## 10. References to acquire

- Guo et al. **AutoDis.** KDD 2021. arXiv:2012.08986 — the main baseline to beat.
- Liu et al. **TabKANet.** ScienceDirect 2025 — tabular KAN encoder (closest prior work; must cite and differentiate).
- Li et al. **TiSASRec.** WSDM 2020 — time encoder baseline.
- Shi et al. **KarSein.** arXiv:2408.08713 — interaction-layer KAN baseline.
- Yang et al. **ShapKAN.** arXiv:2510.01663 — pruning method for stable symbolic extraction.
- Zhou et al. **CoxKAN.** PMC 2025 — symbolic extraction from KAN in a non-recsys domain; closest procedural prior.
- Liu et al. **KAN 2.0.** arXiv:2408.10205 — symbolic fitting API.
- Luo et al. **EfficientKAN.** GitHub 2024 — the basis to use in the encoder.
- Petrov & Macdonald. **BERT4Rec replicability.** RecSys 2022 — justify the evaluation protocol.
- Liu et al. **FuxiCTR.** arXiv — benchmark framework for CTR experiments.
