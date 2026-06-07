# 3. Methodology

We introduce three uses of KAN splines as **continuous input encoders** within two
standard recommendation architectures: a time-aware sequential model (TiSASRec) and
a feature-interaction CTR model (DeepFM). Section 3.1 establishes notation and the
backbone. Sections 3.2–3.4 describe the three encoder contributions. Section 3.5
describes the post-training symbolic extraction procedure. Section 3.6 covers
training objectives and optimisation details.

---

## 3.1 Background: Sequential Recommendation and TiSASRec

**Problem formulation.** Let $\mathcal{I}$ denote the item catalogue of size $|\mathcal{I}|$.
For user $u$, let $S_u = (i_1, i_2, \ldots, i_n)$ be the interaction sequence
sorted chronologically, with $t_k$ the Unix timestamp of the $k$-th interaction.
The task is to predict the most likely next item $i_{n+1}$ given the full history
$(S_u, t_1, \ldots, t_n)$.

**TiSASRec backbone.** TiSASRec [Li et al., 2020] is a causal self-attention model
that incorporates explicit pairwise time intervals into the attention mechanism. Given
a sub-sequence of length $L$ (items $i_{n-L+1}, \ldots, i_n$ and their timestamps),
the model forms input representations

$$\mathbf{x}_i = \text{Dropout}\!\bigl(\mathbf{e}_{i} + \mathbf{p}_{i}\bigr) \in \mathbb{R}^d,$$

where $\mathbf{e}_{i} \in \mathbb{R}^d$ is the item embedding and
$\mathbf{p}_{i} \in \mathbb{R}^d$ is a learnable position embedding for position $i
\in \{1, \ldots, L\}$.

For each ordered pair of positions $(i, j)$ with $j \leq i$, the model computes the
time interval $\Delta t_{ij} = t_i - t_j \geq 0$ and maps it to an embedding
$\mathbf{T}_{ij} \in \mathbb{R}^d$ via a *time encoder* $\tau : \mathbb{R}_{+}
\rightarrow \mathbb{R}^d$ as $\mathbf{T}_{ij} = \tau(\Delta t_{ij})$. This
embedding enters the (single-head) attention score through two additional
projections:

$$a_{ij} = \frac{1}{\sqrt{d}}\Bigl(
    \mathbf{Q}_i \cdot \mathbf{K}_j
  + \mathbf{Q}_i \cdot (\mathbf{W}_{TK}\,\mathbf{T}_{ij})
  + (\mathbf{W}_{TQ}\,\mathbf{T}_{ij}) \cdot \mathbf{K}_j
\Bigr),$$

where $\mathbf{Q}_i = \mathbf{W}_Q\,\mathbf{x}_i$ and $\mathbf{K}_j =
\mathbf{W}_K\,\mathbf{x}_j$ are the standard query and key projections
($\mathbf{W}_Q, \mathbf{W}_K \in \mathbb{R}^{d \times d}$), and $\mathbf{W}_{TQ},
\mathbf{W}_{TK} \in \mathbb{R}^{d \times d}$ project the time embedding into the
query and key spaces. A causal mask enforces $a_{ij} = -\infty$ for $j > i$. Attention
weights are obtained via row-wise softmax:
$\alpha_{ij} = \exp(a_{ij}) / \sum_{j'} \exp(a_{ij'})$, and the output is

$$\mathbf{o}_i = \mathbf{W}_O \sum_{j \leq i} \alpha_{ij}\,\mathbf{W}_V\,\mathbf{x}_j \in \mathbb{R}^d.$$

The model stacks two such transformer blocks ($N = 2$) with pre-LayerNorm residual
connections and a position-wise feed-forward network (GELU, inner dimension $d_{\text{ff}} = 256$).
We use embedding dimension $d = 64$ and maximum sequence length $L = 20$ throughout.

**Baseline time encoders.** To isolate the contribution of the time encoder from the
backbone, we implement $\tau$ as a swappable module with interface
`forward(Δt: Tensor[…]) → Tensor[…, d]`. Three baselines share the identical
backbone and training procedure:

- *No time (SASRec)*: $\tau$ returns the zero vector, $\mathbf{T}_{ij} = \mathbf{0}$,
  collapsing the TiSASRec attention to standard causal dot-product attention —
  equivalent to SASRec [Kang and McAuley, 2018].
- *Sinusoidal*: $\tau$ applies a fixed sinusoidal encoding over $\Delta t$, analogous
  to the position encoding of Vaswani et al. [2017]; no learnable parameters.
- *Bucket (TiSASRec)*: $\tau$ quantises $\Delta t$ into one of $H = 256$ uniformly
  spaced bins over $[0, 10]$ and retrieves a learnable embedding per bin. This is
  the original TiSASRec encoder, with $d \times H = 64 \times 256 = 16{,}384$
  trainable parameters. Boundary artefacts arise wherever $\Delta t$ crosses a bin
  edge, and the resulting lookup table has no inspectable functional form.

---

## 3.2 KAN Time Encoder $\psi(\Delta t)$

**Temporal normalisation.** Raw Unix timestamp differences span several orders of
magnitude (seconds to years). We apply the transformation

$$\widetilde{\Delta t}_{ij}
  = \log\!\left(1 + \frac{\Delta t_{ij}}{3600} + \varepsilon\right), \quad \varepsilon = 1,$$

where dividing by 3600 converts seconds to hours, $\log$ is the natural logarithm,
and $\varepsilon = 1$ provides a floor that prevents degeneracy when two interactions
share the same timestamp ($\Delta t = 0$ maps to $\log 2 \approx 0.69$ rather than
$0$). The resulting values are bounded:

| Gap | $\widetilde{\Delta t}$ |
|---|---|
| 0 s | 0.69 |
| 1 hour | 1.10 |
| 1 day | 3.26 |
| 1 week | 5.14 |
| 1 month | 6.58 |
| 1 year | 9.08 |

All subsequent processing operates on $\widetilde{\Delta t} \in (0.69, 9.08]$ for
the ML-1M dataset, well within the B-spline grid $[\xi_{\min}, \xi_{\max}] = [0, 10]$.

**EfficientKAN layer.** The KAN time encoder is a single $\text{KANLinear}(1, d)$
layer — one KAN "edge" mapping a scalar input to a $d$-dimensional output. Following
the EfficientKAN implementation [Blealtan, 2024], the output combines a residual
SiLU-activated linear branch with a B-spline branch:

$$\psi(\tilde{x})
  = \underbrace{\mathbf{W}_b\,\sigma_{\text{SiLU}}(\tilde{x})}_{\text{base branch}}
  + \underbrace{\mathbf{W}_s\,\mathbf{B}(\tilde{x})}_{\text{spline branch}},$$

where $\tilde{x} \in \mathbb{R}$ is the normalised scalar input,
$\mathbf{W}_b \in \mathbb{R}^{d \times 1}$ are the base weights,
$\mathbf{W}_s \in \mathbb{R}^{d \times (G+\kappa)}$ are the spline coefficients,
and $\mathbf{B}(\tilde{x}) \in \mathbb{R}^{G+\kappa}$ is the vector of B-spline
basis values at $\tilde{x}$. The EfficientKAN implementation adds a per-output spline-scale vector
$\mathbf{s} \in \mathbb{R}^d$ that re-weights the spline contribution, so the total
parameter count for a $\text{KANLinear}(1, d)$ layer is
$d \times (G + \kappa + 2) = 64 \times 10 = 640$
(512 spline coefficients, 64 base weights, 64 scale factors)
— versus $16{,}384$ for the bucket encoder, a **25.6× reduction**.

**B-spline basis.** Given a knot sequence $\xi_0 < \xi_1 < \cdots < \xi_{G+2\kappa}$
(uniformly spaced over $[\xi_{\min}, \xi_{\max}]$ prior to grid warm-up), the $G +
\kappa$ B-spline basis functions of order $\kappa$ are computed via the Cox–de Boor
recursion:

$$B_{i,0}(x) = \mathbf{1}[\xi_i \leq x < \xi_{i+1}],$$

$$B_{i,k}(x) = \frac{x - \xi_i}{\xi_{i+k} - \xi_i}\,B_{i,k-1}(x)
             + \frac{\xi_{i+k+1} - x}{\xi_{i+k+1} - \xi_{i+1}}\,B_{i+1,k-1}(x).$$

The only trainable quantities in the spline branch are the $d \times (G+\kappa)$
coefficients in $\mathbf{W}_s$; the basis functions themselves are fixed given the
knot positions.

**Grid warm-up.** B-spline bases are most informative when the knot sequence spans
the support of the actual input distribution. Before the first training epoch, we
pass a representative batch of $\widetilde{\Delta t}$ values through the
`update_grid` procedure, which re-spaces the knots uniformly over the observed data
range. This is a one-shot, gradient-free step that adds no training cost.

**Connection to §3.1.** The time encoder $\psi$ is plugged into the TiSASRec
backbone by setting $\mathbf{T}_{ij} = \psi(\widetilde{\Delta t}_{ij})$ for every
pair $(i, j)$ in the sequence. During back-propagation, gradients flow from the
attention weights through $\mathbf{W}_{TQ}$, $\mathbf{W}_{TK}$, and into the
spline coefficients $\mathbf{W}_s$ and base weights $\mathbf{W}_b$, shaping the
curve $\psi$ to encode the temporal patterns that best support next-item prediction.

**Why splines instead of buckets.** A bucket encoder maps any $\Delta t$ inside a
bin to an identical embedding vector — the representation is piecewise constant with
discontinuities at bin boundaries. The spline encoder is smooth and differentiable
everywhere on the grid interior: small changes in $\Delta t$ produce proportionally
small changes in $\mathbf{T}_{ij}$, and the function $\psi : \mathbb{R}_{+}
\rightarrow \mathbb{R}^d$ can be plotted and symbolically analysed after training
(§3.5). These properties are the primary motivation for the KAN formulation: not
a claimed accuracy advantage, but a strictly more interpretable encoding that happens
to be comparable in quality at a fraction of the parameter cost.

---

## 3.3 KAN Numerical Encoder $\varphi(x)$

Continuous numerical features in CTR models (e.g., counts, prices, durations) are
commonly embedded through discretisation. AutoDis [Guo et al., 2021] learns $H$
meta-embeddings per field and performs differentiable soft-assignment; threshold
binning and periodic functions are alternatives. All such methods retain a
discretisation step. We propose a drop-in replacement: a per-field B-spline encoder.

**Architecture.** For a CTR model with $F$ numerical fields (Criteo: $F = 13$), we
instantiate $F$ independent $\text{KANLinear}(1, d)$ layers, each with its own
parameters $(\mathbf{W}^{(j)}_b, \mathbf{W}^{(j)}_s)$. Given the $j$-th
z-score-normalised feature value $x_j \in \mathbb{R}$, the encoder produces

$$\varphi_j(x_j) = \mathbf{W}^{(j)}_b\,\sigma_{\text{SiLU}}(x_j)
                 + \mathbf{W}^{(j)}_s\,\mathbf{B}^{(j)}(x_j) \in \mathbb{R}^d.$$

The $F$ vectors are stacked to form the numerical embedding tensor
$\mathbf{E}_{\text{num}} \in \mathbb{R}^{F \times d}$, which is concatenated with
the categorical embedding tensor $\mathbf{E}_{\text{cat}} \in \mathbb{R}^{C \times
d}$ before the FM and deep components.

**Grid alignment.** Inputs are z-score normalised before encoding, so the
initial knot grid spans $[-3, 3]$, covering $>99.7\%$ of a Gaussian distribution.
Grid warm-up (identical to §3.2) subsequently adapts the knots to the empirical
distribution of each field.

**Comparison to AutoDis.** AutoDis assigns each input a weighted mixture of $H$
discrete meta-embeddings — the representation is a convex combination of $H$
fixed vectors and remains discretisation-based in its computational structure. Our
encoder has no discrete states: the output is a smooth, continuous function of the
input, and the shape $\varphi_j : \mathbb{R} \rightarrow \mathbb{R}^d$ is directly
plottable per field. Parameter cost per field is $d(G + \kappa + 2) = 640$ for our
defaults, comparable to $d \times H$ for AutoDis with $H = 10$.

---

## 3.4 KAN Interaction Layer in DeepFM

**DeepFM recap.** DeepFM [Guo et al., 2017] predicts CTR as

$$\hat{y} = \sigma\!\bigl(y_{\text{LR}} + y_{\text{FM}} + y_{\text{deep}}\bigr),$$

where $y_{\text{LR}} = \sum_k w_k + \mathbf{b}$ is a linear term over field-level
scalars, $y_{\text{FM}} = \frac{1}{2}\bigl(\|\sum_k \mathbf{e}_k\|^2 -
\sum_k\|\mathbf{e}_k\|^2\bigr)$ is the second-order FM interaction, and
$y_{\text{deep}}$ is a deep component applied to the flattened embedding
$\mathbf{e}_{\text{flat}} \in \mathbb{R}^{(C+F)d}$.

**KAN deep component.** We replace the standard MLP with a two-layer KAN stack. The
input passes through:

$$\mathbf{h}_1 = \text{KANLinear}_{(C+F)d \;\to\; h}(\text{LN}(\mathbf{e}_{\text{flat}})),
\qquad
\mathbf{h}_2 = \text{KANLinear}_{h \;\to\; h}(\mathbf{h}_1),
\qquad
y_{\text{deep}} = \mathbf{w}^\top\!\mathbf{h}_2,$$

where LN denotes LayerNorm (see below), $h = 400$ is the hidden dimension, and
$\mathbf{w} \in \mathbb{R}^h$ is a final linear projection to a scalar.

**Initialisation instability and LayerNorm fix.** With Criteo's $C = 26$ categorical
and $F = 13$ numerical fields and embedding dimension $d = 16$, the flattened input
has $(C+F)d = 39 \times 16 = 624$ dimensions. At random initialisation, the
EfficientKAN `scale_base` parameter defaults to $1.0$, causing the variance of each
pre-activation to scale as $\mathcal{O}((C+F)d)$; empirically, the sigmoid input
reaches $|\hat{y}| \gg 10$, collapsing the output to $\{0, 1\}$ and causing
numerical failures in the BCE loss. We prepend a $\text{LayerNorm}$ over the 624-
dimensional input, which re-centres and re-scales the activations to unit variance
at each training step. We additionally reduce `scale_noise` from $0.1$ to $0.01$.
Both fixes are absent in standard KAN applications to smaller inputs and are a
practical contribution of this work.

**Grid warm-up at reduced batch size.** The `update_grid` procedure for a
$\text{KANLinear}(624, 400)$ layer internally solves a least-squares system of size
$N \times 624$. At the full training batch size of $N = 2{,}048$ this requires
approximately $1.9\,\text{GB}$ of additional GPU memory, exceeding our hardware
budget. We therefore run the one-shot grid warm-up on a 256-row batch, which reduces
the memory cost by $8\times$ while still providing a representative sample of the
input distribution.

---

## 3.5 Symbolic Extraction of $\psi(\Delta t)$

A primary motivation for the B-spline encoder is that the learned mapping $\psi$ can
be projected into a human-readable symbolic expression. This step is performed
post-training, without any modification of the model or its weights.

**Curve evaluation.** We load the best-validation checkpoint (seed 42) and evaluate
$\psi(\tilde{t})$ on $P = 400$ equally spaced points $\tilde{t} \in [0, 10]$,
yielding a response matrix $\mathbf{Y} \in \mathbb{R}^{P \times d}$. Each column
$\mathbf{y}_k \in \mathbb{R}^P$ is the response of embedding dimension $k$ over the
full temporal range.

**Monotonicity classification.** For each dimension $k$ we compute the fraction of
consecutive differences that are negative:

$$f_k^{\downarrow} = \frac{1}{P-1} \sum_{l=1}^{P-1}
    \mathbf{1}\!\left[Y_{l+1,k} < Y_{l,k}\right].$$

Dimension $k$ is classified as *monotonically decreasing* if $f_k^{\downarrow} >
0.85$, *monotonically increasing* if $f_k^{\downarrow} < 0.15$, and *non-monotone*
otherwise. Decreasing dimensions encode recency bias; increasing dimensions retain
long-range contextual signals.

**Symbolic regression.** For each dimension $k$ we independently fit five
closed-form candidate families via non-linear least squares
(`scipy.optimize.curve_fit`, 10,000 maximum function evaluations):

| Family | Formula |
|---|---|
| Exponential decay | $a\,e^{-b\,\tilde{t}} + c$ |
| Power law | $a\,(\tilde{t}+1)^{-b} + c$ |
| Logarithmic | $a\,\log(\tilde{t}+1) + b$ |
| Linear | $a\,\tilde{t} + b$ |
| Exp + power | $a\,e^{-b\,\tilde{t}} + c\,(\tilde{t}+1)^{-d}$ |

The best-fitting family is selected by the coefficient of determination $R^2 = 1 -
\text{SS}_{\text{res}} / \text{SS}_{\text{tot}}$. Dimensions with $R^2 > 0.95$ for
their best-fit family are considered *symbolically expressible*, and their fitted
formula is reported as a closed-form temporal scoring rule.

**Interpretability value.** Unlike attention-weight visualisations, which identify
*which* items the model attends to, the extracted formula characterises *how* the
model treats time — independently of any specific user or item. A dimension fitted
by $a\,e^{-b\,\tilde{t}} + c$ directly expresses a temporal half-life: the point at
which the contribution of a past interaction decays to half its peak value is
$\tilde{t}_{1/2} = \log(2) / b$. In log-hour units, this translates to a concrete
re-engagement window that is actionable in production systems.

---

## 3.6 Training

**Sequential recommendation.** We train all TiSASRec variants with the Bayesian
Personalised Ranking (BPR) objective [Rendle et al., 2009]:

$$\mathcal{L}_{\text{BPR}} = -\frac{1}{B}\sum_{b=1}^{B}
    \log\sigma\!\bigl(s(u_b, i_b^+) - s(u_b, i_b^-)\bigr),$$

where $s(u, i) = \mathbf{h}_{u,L}^{\top}\mathbf{e}_i$ is the inner-product score
between the last-position hidden state $\mathbf{h}_{u,L} \in \mathbb{R}^d$ and the
item embedding $\mathbf{e}_i$, $i_b^+$ is the target (positive) item, and $i_b^-$
is sampled uniformly at random from $\mathcal{I}$ without checking for false
negatives.

Training uses Adam ($\text{lr} = 10^{-3}$, weight decay $10^{-6}$), batch size 256,
gradient clipping at $\ell_2$-norm 5.0, and runs for 50 epochs. To control the
volume of training data independently of dataset size, we cap the number of sliding
training windows per user at $K$. We report results for $K = 10$
($\approx\!60{,}000$ samples on ML-1M, 10.6% of all available windows) and $K = 50$
($\approx\!234{,}000$ samples, 41.6%), with the latter providing a scale-controlled
comparison against external baselines that use full training data. The checkpoint
that maximises NDCG@10 on the held-out validation item is saved and used for testing.

**CTR prediction.** DeepFM is trained with class-weighted binary cross-entropy to
address the severe positive imbalance (3.1% on the 200k Criteo subsample):

$$\mathcal{L}_{\text{CTR}} = -\frac{1}{B}\sum_{b=1}^{B}
    \Bigl[
        w_+\,y_b\,\log\hat{y}_b + (1 - y_b)\,\log(1 - \hat{y}_b)
    \Bigr],$$

where $w_+ = N_- / N_+ \approx 31.5$ is the negative-to-positive count ratio in the
training split. Training uses Adam ($\text{lr} = 10^{-3}$, weight decay $10^{-6}$)
with batch size 2,048 and gradient clipping at $\ell_2$-norm 5.0 for 10 epochs.
Test AUC and log-loss are reported on a held-out 10% random split.

---

*The complete implementation — encoder definitions, TiSASRec backbone, DeepFM with
swappable components, data pipelines, training scripts, and symbolic extraction —
is available at [repository URL].*
