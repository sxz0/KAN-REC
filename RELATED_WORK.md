# Related Work

> Draft Related Work section for the KAN-REC paper. Citations marked ✓ were
> verified against arXiv/venue during a literature search (June 2026); foundational
> citations without a marker are well-established works cited from standard knowledge
> and should be confirmed against the final `.bib`. A citation-key table with verified
> arXiv IDs/venues is at the end.

---

## 2. Related Work

We review two strands of literature: (i) recommendation models, organised by the
input structure they consume — collaborative signal, feature interactions, and
sequential context; and (ii) Kolmogorov–Arnold Networks (KANs) and their nascent
use in recommendation. We close by positioning our contribution against the
closest existing work.

### 2.1 Recommendation Models

**Collaborative filtering.** Matrix factorisation with implicit feedback and the
Bayesian Personalised Ranking objective (BPR) [Rendle et al., 2009] established the
dominant paradigm of learning low-rank user/item embeddings from interaction data.
Neural Collaborative Filtering [He et al., 2017] replaced the inner product with an
MLP, and graph-based methods such as LightGCN [He et al., 2020] propagate the
collaborative signal over the user–item bipartite graph, deliberately stripping
feature transformations and non-linearities for efficiency. A parallel line uses
autoencoders over the interaction vector: Mult-VAE [Liang et al., 2018] and its
refinement RecVAE [Shenbin et al., 2020] reconstruct a user's bag-of-items under a
multinomial likelihood, while EASE [Steck, 2019] solves a closed-form,
regularised item–item regression that remains a remarkably strong top-N baseline.
These models exploit the global co-occurrence structure of the interaction matrix
but do not natively encode continuous side-features or temporal context.

**Feature-interaction (CTR) models.** Click-through-rate prediction emphasises
modelling interactions among many categorical and numerical fields. DeepFM
[Guo et al., 2017] combines a factorisation machine with a deep MLP; Wide&Deep
[Cheng et al., 2016], Deep&Cross (DCN) [Wang et al., 2017], xDeepFM
[Lian et al., 2018], and AutoInt [Song et al., 2019] each propose explicit or
attention-based mechanisms for higher-order interactions. Recent work such as
Wukong [Zhang et al., 2024] ✓ studies scaling-law behaviour by stacking
factorisation-machine and compression blocks with LayerNorm stabilisation. Across
this family, the *deep* component is almost universally an MLP over concatenated
field embeddings.

**Sequential recommendation.** Modelling a user's interaction history as an ordered
sequence, GRU4Rec [Hidasi et al., 2016] applied recurrent networks to
session-based recommendation; NARM [Li et al., 2017] added an attention mechanism
over the RNN states; and CNN-based Caser [Tang & Wang, 2018] and dilated-CNN
NextItNet [Yuan et al., 2019] captured local sequential patterns. Self-attentive
models now dominate: SASRec [Kang & McAuley, 2018] applies a causal Transformer to
next-item prediction, and BERT4Rec [Sun et al., 2019] uses a masked-item objective.
More recent variants refine the attention mechanism — LightSANs [Fan et al., 2021]
with low-rank decomposed attention, CORE [Hou et al., 2022] with a consistent
representation space and contrastive regularisation, and FEARec
[Du et al., 2023] with frequency-domain attention. We use this family as our
external baseline suite.

**Encoding numerical and temporal inputs.** Most relevant to our work is the
sub-problem of mapping a *continuous* value into an embedding. The standard
approach is discretisation: AutoDis [Guo et al., 2021] ✓ performs differentiable
soft-binning over learned meta-embeddings, and explicit/dynamic embedding schemes
[e.g., CIKM 2022] learn per-field representations, both retaining a bucketing step.
In sequential recommendation, time is incorporated by TiSASRec [Li et al., 2020],
which buckets the pairwise time interval Δt and learns an embedding per bucket,
injecting it into the attention score. A concurrent line in *tabular* deep
learning studies spline-based numerical encodings directly: "From Uniform to
Learned Knots" [2026] ✓ compares B-, M-, and I-splines under uniform,
quantile, target-aware, and learnable knot placement, finding that learned knots
are competitive and that monotone (I-)splines are a natural inductive bias — but
the study targets generic tabular classification/regression, not recommendation,
temporal gaps, or interpretability.

### 2.2 Kolmogorov–Arnold Networks

**Foundations.** KANs [Liu et al., 2024] ✓ (arXiv:2404.19756; ICLR 2025) replace
the fixed node activations of an MLP with learnable univariate functions on the
edges, parameterised as B-splines, motivated by the Kolmogorov–Arnold
representation theorem. They offer favourable accuracy/parameter trade-offs and,
crucially for us, *interpretability*: each edge is a plottable scalar function, and
KAN 2.0 [Liu et al., 2024] ✓ (arXiv:2408.10205) formalises symbolic regression of
the learned splines into closed-form expressions. Efficiency- and basis-oriented
variants have followed, including the widely used efficient-kan implementation,
FourierKAN, and SineKAN [2024] ✓ (sinusoidal bases). A critical assessment
[2024] ✓ (arXiv:2407.11075) tempers expectations, reporting that KANs do not
uniformly dominate MLPs and can be sensitive and data-hungry — a caveat consistent
with our own findings.

**KANs in recommendation.** The application of KANs to recommendation is recent
and, to date, concentrated on substituting KAN for an MLP within a pre-existing
architectural block. We survey this work by the recommendation sub-task it targets.

*Feature-interaction (CTR).* KarSein, subsequently renamed CTR-KAN
[Dong et al., 2024] ✓ (arXiv:2408.08713), is the most developed CTR application. It
extends the B-spline KAN — using the standard ϕ(x)=w(B(x)+SiLU(x))
parameterisation — to operate at the *vector-wise* level over dense field
embeddings, allocating a single activation per feature for efficiency and inserting
optional Hadamard products to capture multiplicative, high-order interactions. It is
evaluated on MovieLens-1M, Douban Movie, and Criteo against DeepFM, xDeepFM, DCNv2,
AFN+, EulerNet, and FiGNN. Crucially, KarSein consumes *already-embedded* features
and models interactions among them; it does not encode the raw continuous value of a
numerical field, which is the function our numerical encoder performs.

*Collaborative filtering.* CF-KAN [Park et al., 2024] ✓ (arXiv:2409.05878) replaces
the MLP of an autoencoding CF model (in the Mult-VAE/AutoRec lineage) with a B-spline
KAN, reporting robustness to catastrophic forgetting in continual-learning settings
together with edge-level interpretability. Its input is the user's (binary)
interaction vector — a setting in which, as we note in §5, the per-edge spline has
little continuous signal to exploit. In the graph setting, FourierKAN-GCF
[Xu et al., 2024] ✓ (arXiv:2406.01034) replaces the message-passing
feature-transformation matrix of a GCN with a *Fourier*-basis KAN (trainable
cos/sin coefficients rather than B-splines), evaluated on MOOC, Amazon Video Games,
and Gowalla against NGCF, LightGCN, UltraGCN, and SimGCL. KAA [2025] ✓
(arXiv:2501.13456) integrates a zero-order-B-spline KAN into the attention-scoring
function of graph neural networks, and Khan-GCL [2025] ✓ (arXiv:2505.15103) embeds
KANs in graph contrastive learning; both are general-GNN methods rather than
recommendation-specific, though directly transferable to graph collaborative
filtering.

*Sequential.* KANRec [Multimedia Systems, 2025] ✓ is, to our knowledge, the only
prior KAN-based *sequential* recommender. It uses KAN to fuse global and local user
interests as a drop-in replacement for the MLP interest module. It models item
*order* but, like all the above, does not encode continuous *time intervals* Δt,
which is the target of our temporal encoder. The concurrent seqKAN [2025] ✓
(arXiv:2502.14681) studies KANs for generic sequence processing but is not applied
to recommendation.

**KANs for tabular and continuous data.** Beyond recommendation, TabKANet
[2025] ✓ and TabKAN [2025] ✓ apply KANs to tabular learning, and iTFKAN
[2025] ✓ (arXiv:2504.16432) uses KANs for interpretable time-series forecasting —
both exploiting the same continuous-function and interpretability properties we
rely on, but outside the recommendation setting.

### 2.3 Positioning of Our Work

Across the KAN-for-recommendation literature, KAN is consistently deployed as a
**generic MLP replacement** inside an existing block — the CTR interaction layer
(KarSein/CTR-KAN), the CF autoencoder (CF-KAN), the GCN feature transform or
attention score (FourierKAN-GCF, KAA), or the sequential interest module (KANRec).
None of these works use KAN as a dedicated **encoder of continuous input values**.

Our contribution is orthogonal and, to our knowledge, novel in three respects:

1. **Continuous temporal encoding.** We replace TiSASRec's *bucketed* Δt embedding
   with a single learnable spline ψ(Δt), eliminating the discretisation step in the
   time-aware attention. This is distinct from KANRec, which applies KAN to the
   interest-fusion module, not to time encoding.

2. **Continuous numerical encoding.** Our per-field spline φ(x) is a
   discretisation-free alternative to AutoDis-style soft-binning, directly within a
   DeepFM backbone. This differs from KarSein/CTR-KAN, which models feature
   *interactions* with KAN but still consumes conventionally-embedded inputs — the
   two are complementary, not competing. The tabular spline-encoding study
   ["Learned Knots", 2026] validates the learned-knot idea generically but does not
   address recommendation, temporal gaps, or symbolic interpretation.

3. **Symbolic interpretability of the learned response.** Leveraging KAN 2.0-style
   symbolic regression, we fit the learned temporal curve ψ(Δt) to closed-form
   families (exponential decay, power law), turning the encoder into an inspectable —
   and, for sales/business settings, actionable — recency/retention function. Prior
   KAN-rec works cite interpretability as a benefit but do not extract symbolic
   forms of an input-encoding curve.

In short, existing work asks *"can KAN replace the MLP in a recommender block?"*;
we ask *"can a KAN spline replace the discretisation step used to encode continuous
numerical and temporal inputs, and can the resulting curve be read symbolically?"*
Table 1 summarises this comparison.

**Table 1.** Positioning of KAN-based recommendation methods. *Component* indicates
where KAN is inserted; *Cont. input* marks whether KAN encodes a raw continuous
input value (vs. operating on embeddings or binary vectors); *Temporal* marks
explicit modelling of continuous time intervals Δt; *Symbolic* marks post-hoc
extraction of a closed-form expression from the learned functions.

| Method | Year | Task | KAN component | Basis | Cont. input | Temporal | Symbolic | Eval. datasets |
|---|---|---|---|---|:--:|:--:|:--:|---|
| KarSein / CTR-KAN | 2024 | CTR | Feature-interaction layer (vector-wise) | B-spline | ✗ | ✗ | ✗ | ML-1M, Douban, Criteo |
| CF-KAN | 2024 | Collaborative filtering | Autoencoder MLP | B-spline | ✗ | ✗ | ✗ | CF benchmarks |
| FourierKAN-GCF | 2024 | Graph CF | GCN message-passing transform | Fourier | ✗ | ✗ | ✗ | MOOC, Amazon-VG, Gowalla |
| KAA | 2025 | Graph (general)† | Attention scoring function | B-spline (0-order) | ✗ | ✗ | ✗ | Node/graph benchmarks |
| Khan-GCL | 2025 | Graph contrastive† | Encoder + contrastive head | B-spline | ✗ | ✗ | ✗ | Graph benchmarks |
| KANRec | 2025 | Sequential | Global/local interest fusion | B-spline | ✗ | ✗ | ✗ | Sequential benchmarks |
| "Learned Knots" | 2026 | Tabular (general)† | Numerical input encoder | B/M/I-spline | ✓ | ✗ | ✗ | Tabular benchmarks |
| **KAN-REC (ours)** | — | Sequential + CTR | **Input encoder: ψ(Δt), φ(x)** | B-spline | **✓** | **✓** | **✓** | ML-1M, Amazon Beauty, Criteo |

† General-purpose method, not recommendation-specific, but architecturally
transferable to the corresponding recommendation setting.

KAN-REC is the only method that (i) applies KAN as a continuous *input encoder*
rather than as an interaction/aggregation block, (ii) targets continuous temporal
intervals Δt in sequential recommendation, and (iii) extracts a symbolic form of the
learned encoding curve. The single prior work that also encodes continuous inputs
with splines ("Learned Knots") does so for generic tabular prediction, without the
temporal or interpretability dimensions and outside the recommendation domain.

---

## Citation Keys (verified this session)

| Key | Work | ID / Venue |
|---|---|---|
| `kan2024` | KAN: Kolmogorov–Arnold Networks | arXiv:2404.19756; ICLR 2025 |
| `kan2_2024` | KAN 2.0 | arXiv:2408.10205 |
| `kan_critique2024` | A Critical Assessment of KANs | arXiv:2407.11075 |
| `sinekan2024` | SineKAN | Front. AI 2024 |
| `karsein2024` | KarSein / CTR-KAN (high-order CTR interactions) | arXiv:2408.08713 |
| `cfkan2024` | CF-KAN (collaborative filtering, forgetting) | arXiv:2409.05878 |
| `fourierkangcf2024` | FourierKAN-GCF (graph CF) | arXiv:2406.01034 |
| `kaa2025` | KAA (KAN attention for GNNs) | arXiv:2501.13456 |
| `khangcl2025` | Khan-GCL (KAN graph contrastive) | arXiv:2505.15103 |
| `kanrec2025` | KANRec (sequential rec, global/local interests) | Multimedia Systems 2025 |
| `seqkan2025` | seqKAN (generic sequence processing) | arXiv:2502.14681 |
| `itfkan2025` | iTFKAN (interpretable time-series forecasting) | arXiv:2504.16432 |
| `learnedknots2026` | From Uniform to Learned Knots (spline tabular encodings) | arXiv:2604.05635 |
| `autodis2021` | AutoDis (numerical feature embedding for CTR) | arXiv:2012.08986; KDD 2021 |
| `wukong2024` | Wukong (scaling-law recommendation) | arXiv:2403.02545; ICML 2024 |
| `tabkanet2025` | TabKANet (KAN tabular) | 2025 |

**Foundational works to confirm in `.bib` (standard citations):** BPR
[Rendle et al., UAI 2009], NCF [He et al., WWW 2017], LightGCN [He et al., SIGIR
2020], Mult-VAE [Liang et al., WWW 2018], RecVAE [Shenbin et al., WSDM 2020], EASE
[Steck, WWW 2019], DeepFM [Guo et al., IJCAI 2017], Wide&Deep [Cheng et al., DLRS
2016], DCN [Wang et al., ADKDD 2017], xDeepFM [Lian et al., KDD 2018], AutoInt
[Song et al., CIKM 2019], GRU4Rec [Hidasi et al., ICLR 2016], NARM [Li et al., CIKM
2017], Caser [Tang & Wang, WSDM 2018], NextItNet [Yuan et al., WSDM 2019], SASRec
[Kang & McAuley, ICDM 2018], BERT4Rec [Sun et al., CIKM 2019], TiSASRec [Li et al.,
WSDM 2020], LightSANs [Fan et al., SIGIR 2021], CORE [Hou et al., SIGIR 2022],
FEARec [Du et al., SIGIR 2023].

---

## Sources (literature search, June 2026)

- KAN: https://arxiv.org/abs/2404.19756
- KarSein / CTR-KAN: https://arxiv.org/abs/2408.08713
- CF-KAN: https://arxiv.org/abs/2409.05878
- FourierKAN-GCF: https://arxiv.org/abs/2406.01034
- KAA: https://arxiv.org/abs/2501.13456
- Khan-GCL: https://arxiv.org/html/2505.15103v2
- KANRec (Multimedia Systems): https://link.springer.com/article/10.1007/s00530-025-02142-4
- iTFKAN: https://arxiv.org/pdf/2504.16432
- From Uniform to Learned Knots: https://arxiv.org/abs/2604.05635
- seqKAN: https://arxiv.org/pdf/2502.14681
- AutoDis: https://arxiv.org/abs/2012.08986
- Wukong: https://arxiv.org/pdf/2403.02545
- KAN critical assessment: https://arxiv.org/pdf/2407.11075
- SineKAN: https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2024.1462952/full
