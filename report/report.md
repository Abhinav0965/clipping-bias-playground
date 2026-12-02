# Clipping Bias Playground: Does Non-IID Data Break Fixed Clipping in DP-FedAvg?

**Technical Report**

---

## 1. Introduction and Motivation

Federated Learning (FL) enables multiple decentralized clients to collaboratively train a shared machine learning model without centralizing raw training data (McMahan et al., 2017). When formal privacy guarantees are required, **Differentially Private Federated Averaging (DP-FedAvg)** bounds each client's contribution by clipping local model updates to a fixed $L_2$ norm $C$ before averaging and adding calibrated Gaussian noise (McMahan et al., 2018).

While L2 clipping guarantees bounded sensitivity for the Gaussian mechanism, it introduces a fundamental statistical trade-off:
- **Clipping Bias (small $C$):** Updates exceeding norm $C$ are shrunk toward the origin. Because clipping is non-linear and magnitude-dependent, the average of clipped updates does not equal the true average update:
  $$b_t = \frac{1}{m} \sum_{k \in S_t} \text{clip}_C(\Delta_k) - \frac{1}{m} \sum_{k \in S_t} \Delta_k \neq 0.$$
- **Noise Variance (large $C$):** To preserve $(\varepsilon, \delta)$-differential privacy at noise multiplier $z$, the server adds Gaussian noise $\mathcal{N}(0, (z C / m)^2 I_d)$, whose squared norm scales as $d (z C / m)^2$.

In real-world federated deployments, client data is **non-IID** (e.g., label skew across users). Under non-IID partitioning, client update norms $\|\Delta_k\|_2$ vary substantially across participants and decay over the course of training. Consequently, a single fixed threshold $C$ clips heterogeneous clients asymmetrically, amplifying bias and potentially harming fairness across client groups.

**Core Research Question:** *As data heterogeneity increases, how does the optimal fixed clip norm $C^*$ change, and how much utility is lost by using a fixed $C$ instead of an adaptive one?*

To answer this question rigorously and intuitively, we built the **Clipping Bias Playground**, combining (1) a tested modular DP-FedAvg simulation library (`fl/`), (2) a 620-run, 5-seed experimental sweep across heterogeneity levels, clip norms, noise multipliers, and clipping algorithms, and (3) a four-tab interactive Streamlit web application (`app.py`) featuring a live 2D geometry intuition tool.

---

## 2. Background: FedAvg, DP-FedAvg, Clipping Bias, and Non-IID Data

### 2.1 Federated Averaging (FedAvg)
In round $t$, the server broadcasts global weights $w^{(t)}$ to a sampled subset $S_t$ of $m = |S_t| = q N$ clients. Each client $k \in S_t$ runs $E$ local epochs of SGD on its local dataset $\mathcal{D}_k$ to obtain update $\Delta_k = w_k^{(E)} - w^{(t)}$. Plain FedAvg aggregates $\bar{\Delta}_t = \frac{1}{m} \sum_{k \in S_t} \Delta_k$ and updates $w^{(t+1)} = w^{(t)} + \eta_s \bar{\Delta}_t$.

### 2.2 DP-FedAvg and Rényi Differential Privacy
DP-FedAvg enforces user-level differential privacy by clipping each client update:
$$\tilde{\Delta}_k = \Delta_k \cdot \min\left(1, \frac{C}{\|\Delta_k\|_2}\right),$$
and perturbing the average with isotropic Gaussian noise:
$$w^{(t+1)} = w^{(t)} + \eta_s \left( \frac{1}{m}\sum_{k \in S_t} \tilde{\Delta}_k + \mathcal{N}\left(0, \left(\frac{z C}{m}\right)^2 I_d\right) \right).$$
Using subsampled Rényi Differential Privacy (RDP) composition (Abadi et al., 2016; Mironov, 2017), cumulative $(\varepsilon, \delta)$-DP guarantees are tracked across all $T$ rounds from sampling rate $q = m / N$, noise multiplier $z$, and target $\delta = 10^{-5}$.

### 2.3 Clipping Bias Theory and Non-IID Partitioning
Following Chen et al. (2020) and Song et al. (2021), clipped SGD converges to a neighborhood of a stationary point whose residual error depends on the bias vector $b_t$ whenever client update distributions are asymmetric or heavy-tailed. Under Dirichlet($\alpha$) label partitioning (Hsu et al., 2019), each class's examples are distributed across $N$ clients via $p_c \sim \text{Dir}(\alpha, \dots, \alpha)$:
- $\alpha = 100.0$: near-IID class balance across clients.
- $\alpha = 1.0, 0.5$: moderate heterogeneity.
- $\alpha = 0.1$: extreme label skew (most clients specialize in 1–2 dominant classes), driving wide variance in $\|\Delta_k\|_2$ and sharp directional divergence across updates.

### 2.4 Adaptive Quantile Clipping and Alternatives
- **Adaptive Quantile Clipping (Andrew et al., 2021):** Tracks a target unclipped fraction $\gamma = 0.5$ via noisy binary indicators $b_k = \mathbb{I}[\|\Delta_k\|_2 \le C_t] - 0.5$ and multiplicative updates $C_{t+1} = C_t \exp(-\eta_C (\tilde{b}_t - \gamma))$. Splitting privacy budget so that $(z_{\text{update}}^{-2} + (2\sigma_b)^{-2})^{-1/2} = z$ guarantees **exact matched $\varepsilon$** against fixed clipping at the same $z$.
- **Normalize-then-Clip:** Rescales every non-zero update to exact norm $C$, eliminating norm-weighted dominance among unclipped vs. clipped clients at the risk of amplifying tiny late-round updates.
- **Per-Layer Clipping:** Allocates layer budgets $C_\ell = C \sqrt{d_\ell / D}$ so $\sum_\ell C_\ell^2 = C^2$, preserving the global $L_2$ sensitivity bound $C$.

---

## 3. Method and Implementation

The codebase is organized into four clean layers:

1. **Simulation Core (`fl/`):**
   - `fl/data.py`: Generates multi-class synthetic Gaussian mixture data (`load_synthetic_gmm`) and pre-materialized normalized MNIST (`load_mnist`), plus exact disjoint `dirichlet_partition` (guaranteed coverage of all samples without duplication) and optional quantity skew.
   - `fl/models.py`: Implements `LogisticRegression` (live synthetic demos), `SmallMLP` (2-layer MNIST MLP, 9,946 parameters, high DP signal-to-noise ratio), and `SmallCNN` (compact CNN, 6,218 parameters, no BatchNorm).
   - `fl/clipping.py`: Implements `fixed`, `adaptive`, `normalize`, `per_layer`, and `none` (non-private upper bound).
   - `fl/privacy.py`: Wraps `dp-accounting`'s `RdpAccountant` (`PoissonSampledDpEvent` + `GaussianDpEvent`) and implements `effective_noise_multiplier_for_adaptive` for matched-$\varepsilon$ comparisons.
   - `fl/metrics.py` & `fl/server.py`: Executes round-by-round DP-FedAvg and records global accuracy/loss, per-class accuracy, clipping rate, bias vector norm $\|b_t\|_2$, relative bias $\|b_t\|_2 / \|\bar{\Delta}_{\text{unclipped}}\|_2$, cosine similarity, median/p90 update norms, cumulative $\varepsilon$, and per-dominant-label group clip rates.
2. **Validation Suite (`tests/`):** 15 automated `pytest` tests verifying L2 clip invariants, exact Dirichlet sample conservation and monotonic skew, empirical Gaussian noise standard deviation, convergence of DP-FedAvg ($z=0, C\to\infty$) to plain FedAvg, RDP equivalence against `dp-accounting`, and seed reproducibility.
3. **Interactive Application (`app.py`, `ui/`):**
   - **Tab 1 (`tab_playground.py`):** Live synthetic training and precomputed/custom MNIST execution, including a one-click **"🔥 Break it!"** preset ($\alpha=0.1, C=0.15$), norm histogram with threshold $C$, per-class fairness bars, and CSV/PNG export.
   - **Tab 2 (`tab_intuition.py`):** 60 FPS HTML5 Canvas 2D geometry playground where client vectors can be dragged directly by mouse alongside presets (*IID-like*, *Heterogeneous*, *Adversarial-looking outlier*, and a Byzantine toggle).
   - **Tab 3 (`tab_arena.py`):** Convergence overlays, Accuracy-vs-$C$ sweep plots, and an optimal $C^*$ heatmap across $(\alpha, z)$.
   - **Tab 4 (`tab_privacy.py`):** $(\varepsilon, \text{accuracy})$ Pareto frontier and interactive RDP $\varepsilon$ calculator.
4. **Experimental Pipeline (`experiments/run_sweeps.py`, `experiments/analysis.ipynb`):** Parallelized multi-seed sweep runner saving `results/sweeps_summary.parquet` and `results/sweeps_history.parquet`.

---

## 4. Experimental Setup

All systematic experiments (E1–E6) were executed on **MNIST** using `SmallMLP` (9,946 parameters) with:
- Total clients $N = 100$, sampled per round $m = 25$ ($q = 0.25$), local epochs $E = 2$, batch size $128$, client LR $\eta_c = 0.1$, server LR $\eta_s = 1.0$, rounds $T = 20$, and $\delta = 10^{-5}$.
- **Heterogeneity grid:** $\alpha \in \{100.0, 1.0, 0.5, 0.1\}$.
- **Noise grid:** $z \in \{0.4, 0.8, 1.2\}$, corresponding via RDP to $\varepsilon = 53.60$ ($z=0.4$), $\varepsilon = 13.42$ ($z=0.8$), and $\varepsilon = 6.73$ ($z=1.2$) at $\delta = 10^{-5}$.
- **Fixed clip norm sweep:** $C \in \{0.10, 0.25, 0.50, 1.00, 2.00, 5.00, 10.00\}$.
- **Methods:** `fixed` (7 values of $C$), `adaptive` ($C_0 = 1.0, \gamma = 0.5, \eta_C = 0.25$), `normalize` ($C = 1.0$), `per_layer` ($C = 1.0$), and non-private `none` ($z = 0$).
- **Replication:** **5 paired random seeds** (`0..4`) per configuration (620 total simulations), sharing identical Dirichlet partitions and initial weights across methods.

---

## 5. Results (E1–E6)

### 5.1 E1: Clipping Bias vs. Data Heterogeneity
Fixing $C = 0.50$ and $z = 0.8$ ($\varepsilon = 13.42$) across varying $\alpha$ confirms that heterogeneity sharply increases clipping rate and bias while degrading test accuracy:

| Dirichlet $\alpha$ | Final Test Acc (%) | Mean Bias $\|b_t\|_2$ | Mean Cosine Sim | Mean Clip Rate (%) |
|---:|---:|---:|---:|---:|
| **100.0** (Near-IID) | $89.35 \pm 0.16$ | $0.0377 \pm 0.0028$ | $0.9999 \pm 0.0001$ | $24.84 \pm 0.75$ |
| **1.0** | $88.53 \pm 0.34$ | $0.0741 \pm 0.0052$ | $0.9979 \pm 0.0011$ | $36.32 \pm 1.48$ |
| **0.5** | $87.69 \pm 0.23$ | $0.0863 \pm 0.0049$ | $0.9985 \pm 0.0008$ | $47.72 \pm 2.06$ |
| **0.1** (Extreme) | $80.55 \pm 2.41$ | $0.1079 \pm 0.0065$ | $0.9914 \pm 0.0011$ | $75.16 \pm 3.58$ |

At tighter clipping ($C = 0.25, z = 0.8$), the non-IID penalty becomes far steeper: near-IID accuracy remains high at **$89.05 \pm 0.04\%$**, whereas extreme non-IID ($\alpha = 0.1$) collapses to **$72.19 \pm 3.14\%$** with a **99.96%** clip rate and mean bias $\|b_t\|_2 = 0.2488$.

### 5.2 E2: Optimal Fixed $C^*$ Shift and Sensitivity Across Heterogeneity
Sweeping $C \in [0.10, 10.0]$ at $z = 0.8$ reveals a pronounced U-shaped accuracy curve whose steepness grows under non-IID data:

| Fixed $C$ | $\alpha = 100.0$ Acc (%) | $\alpha = 1.0$ Acc (%) | $\alpha = 0.5$ Acc (%) | $\alpha = 0.1$ Acc (%) |
|---:|---:|---:|---:|---:|
| 0.10 | 80.64 | 76.52 | 72.43 | 54.00 |
| 0.25 | 89.05 | 86.85 | 84.68 | 72.19 |
| **0.50** | **89.35** | **88.53** | **87.69** | **80.55** |
| 1.00 | 86.38 | 85.42 | 84.15 | 76.86 |
| 2.00 | 76.33 | 74.39 | 71.51 | 58.86 |
| 5.00 | 60.23 | 57.51 | 54.74 | 42.68 |
| 10.00 | 55.30 | 53.22 | 51.10 | 40.62 |

Crucially, **optimal fixed $C^*$ shifts with both $\alpha$ and $z$**:
- At low noise ($z = 0.4$): $C^* = 0.50$ for $\alpha \in \{100.0, 1.0, 0.5\}$ ($90.07\%, 89.44\%, 88.81\%$), shifting upward to **$C^* = 1.00$** at $\alpha = 0.1$ ($84.18\%$) to avoid excessive clipping bias when noise cost is low.
- At high noise ($z = 1.2$): $C^*$ tightens to **$0.25$** under IID ($\alpha = 100.0$, $88.59\%$) to suppress noise variance, but remains **$0.50$** for $\alpha \le 1.0$ ($87.05\%, 85.76\%, 75.87\%$) because shrinking $C$ to $0.25$ under non-IID induces destructive bias.
- Sensitivity to mis-specified $C$ widens dramatically: moving from $C=0.50$ to $C=0.25$ costs only **0.30 pp** at $\alpha = 100.0$, but **8.36 pp** at $\alpha = 0.1$.

### 5.3 E3: Client Update Norm Drift Over Training
Tracking client update norms at fixed $C = 1.0, z = 0.8$ confirms strong downward norm drift across rounds:

| Dirichlet $\alpha$ | Round 1 Median / p90 | Round 10 Median / p90 | Round 20 Median / p90 |
|---:|---:|---:|---:|
| **100.0** | 0.641 / 0.658 | 0.332 / 0.353 | 0.322 / 0.347 |
| **1.0** | 0.887 / 1.110 | 0.411 / 0.502 | 0.386 / 0.471 |
| **0.5** | 0.969 / 1.246 | 0.479 / 0.605 | 0.403 / 0.561 |
| **0.1** | 1.024 / 1.419 | 0.593 / 0.834 | 0.481 / 0.742 |

Two phenomena explain why static clipping struggles: (1) early-round norms under $\alpha = 0.1$ (p90 = $1.419$) are more than double IID norms (p90 = $0.658$), and (2) across all regimes, norms contract by roughly **50% between rounds 1 and 20**. Any fixed $C$ large enough to avoid early-round bias adds excess DP noise in later rounds.

### 5.4 E4: Fairness Impact Under Label Skew
Grouping clients by dominant label at $C = 0.50, z = 0.8$ reveals unequal clipping burdens and asymmetric class-level accuracy drops when moving from $\alpha = 100.0$ to $\alpha = 0.1$:

- **Easy digits (e.g., Digit 1, Digit 0):** Group clip rates under $\alpha = 0.1$ are $66.6\%$ and $68.0\%$; accuracy drops from $97.27\% \to 96.76\%$ ($-0.51$ pp) for Digit 1 and $96.49\% \to 94.37\%$ ($-2.12$ pp) for Digit 0.
- **Harder/ambiguous digits (e.g., Digit 5, Digit 8):** Clients holding primarily Digit 5 or Digit 8 experience the **highest clip rates** (**$86.2\%$** and **$90.9\%$** respectively under $\alpha = 0.1$, compared to $24.6\%$ and $31.3\%$ under IID) and suffer the **largest accuracy collapses**: Digit 5 plunges from $82.98\% \to 63.88\%$ (**$-19.10$ pp**), and Digit 8 drops from $83.61\% \to 68.19\%$ (**$-15.42$ pp**).

### 5.5 E5 & E6: Method Comparison at Matched Privacy and Pareto Frontier
Comparing **Adaptive Quantile Clipping** ($\gamma = 0.5$, matched $\varepsilon$), **Normalize-then-Clip**, and **Per-Layer Clipping** against the **oracle best fixed $C^*$** (and non-private FedAvg: $90.44\%, 89.98\%, 89.56\%, 86.99\%$ across $\alpha = 100, 1.0, 0.5, 0.1$):

| $z$ ($\varepsilon$ at $\delta=10^{-5}$) | $\alpha$ | Adaptive (%) | Fixed Best-$C^*$ (%) | Normalize (%) | Per-Layer (%) |
|---:|---:|---:|---:|---:|---:|
| **0.4** ($\varepsilon = 53.60$) | 100.0 | **90.25** | 90.07 | 79.62 | 89.29 |
| | 1.0 | **89.66** | 89.44 | 82.47 | 88.50 |
| | 0.5 | **89.31** | 88.81 | 82.99 | 87.62 |
| | 0.1 | **84.53** | 84.18 | 82.99 | 81.50 |
| **0.8** ($\varepsilon = 13.42$) | 100.0 | **90.00** | 89.35 | 78.62 | 86.15 |
| | 1.0 | **89.14** | 88.53 | 82.68 | 84.60 |
| | 0.5 | **88.39** | 87.69 | 82.01 | 82.59 |
| | 0.1 | **81.42** | 80.55 | 79.73 | 71.86 |
| **1.2** ($\varepsilon = 6.73$) | 100.0 | **89.51** | 88.59 | 79.72 | 80.24 |
| | 1.0 | **87.92** | 87.05 | 82.19 | 77.50 |
| | 0.5 | **86.62** | 85.76 | 80.70 | 74.24 |
| | 0.1 | 75.25 | **75.87** | 72.96 | 59.25 |

**Key Observations:**
1. **Adaptive Clipping outperforms even oracle-tuned Fixed $C^*$** in **11 of 12** $(\alpha, z)$ configurations—and with lower seed variance at $z = 0.8, \alpha = 0.1$ ($1.81\%$ vs. $2.41\%$)—without requiring any grid search over $C$.
2. **Negative/Nuanced Finding on Normalize-then-Clip:** While normalization helps preserve directional fairness early under extreme skew, rescaling *all* updates to a constant $C = 1.0$ injects excessive noise in later rounds when true update norms shrink to $\sim 0.3$, explaining why Normalize trails Adaptive by $6.7$–$11.4$ pp under IID ($78.62\%$ vs. $90.00\%$ at $z=0.8$).
3. **Per-Layer Clipping:** Splitting $C$ proportionally by $\sqrt{d_\ell / D}$ underperforms global L2 clipping under non-IID/high-noise settings ($71.86\%$ vs. $80.55\%$ at $\alpha = 0.1, z = 0.8$) because parameter-dense layers hit per-layer caps earlier.

---

## 6. Discussion and Practical Guidance

1. **Why fixed clipping breaks under non-IID data:** Not only does non-IID data inflate early update norms and widen client-to-client spread, it narrows the safe window for $C$. A small $C$ that works safely on IID data ($C=0.25 \to 89.05\%$) causes catastrophic bias under extreme non-IID ($72.19\%$), and harder classes bear the brunt of the clipping penalty.
2. **Do not tune $C$ on IID proxies:** Optimal $C^*$ shifts upward as $\alpha$ drops and downward as $z$ grows. Hyperparameters tuned on IID simulations systematically under-clip or over-clip real heterogeneous clients.
3. **Use Adaptive Quantile Clipping by default:** Even after paying the tiny privacy overhead to release the noisy quantile indicator, adaptive clipping matches or beats oracle fixed $C^*$ across the privacy–utility frontier because it tracks the $\sim 2\times$ norm decay across training rounds.
4. **Combine normalization with adaptive $C_t$ if using normalization:** Standalone normalize-then-clip suffers when $C$ stays constant while updates shrink.

---

## 7. Limitations and Future Work

- **Dataset & Model Scale:** Primary sweeps used `SmallMLP` (9,946 parameters) on MNIST for rapid 5-seed replication; larger models (e.g., ResNets on CIFAR-10 or FEMNIST) face steeper $\sqrt{d}$ noise penalties and warrant future sweeps.
- **Sampling Model:** Clients were sampled uniformly without replacement ($m/N$), while RDP accounting used Poisson subsampling bounds at rate $q = m/N$.
- **Future Extensions:** Incorporating error feedback (clipped residual memory), per-layer adaptive quantile clipping, and local-vs-central DP comparisons in the Playground.

---

## 8. References

1. McMahan, B., et al. (2017). *Communication-Efficient Learning of Deep Networks from Decentralized Data*. AISTATS.
2. McMahan, B., Ramage, D., Talwar, K., & Zhang, L. (2018). *Learning Differentially Private Recurrent Language Models*. ICLR.
3. Andrew, G., Thakkar, O., McMahan, B., & Ramaswamy, S. (2021). *Differentially Private Learning with Adaptive Clipping*. NeurIPS.
4. Hsu, T.-M. H., Qi, H., & Brown, M. (2019). *Measuring the Effects of Non-Identical Data Distribution for Federated Visual Classification*. NeurIPS Workshop.
5. Chen, X., Wu, S. Z., & Hong, M. (2020). *Understanding Gradient Clipping in Private SGD: A Geometric Perspective*. NeurIPS.
6. Abadi, M., et al. (2016). *Deep Learning with Differential Privacy*. ACM CCS.
7. Mironov, I. (2017). *Rényi Differential Privacy*. IEEE CSF.

---

## Appendix: Reproducibility & Hyperparameters

- **Unit & Integration Tests:** `pytest -v` (15 tests covering clipping, Dirichlet partitioning, RDP accounting, noise variance, FedAvg convergence limit, and reproducibility).
- **Sweep Reproduction:** `python experiments/run_sweeps.py --seeds 5 --rounds 20 --workers 16 --model small_mlp`
- **Dashboard Launch:** `streamlit run app.py`
