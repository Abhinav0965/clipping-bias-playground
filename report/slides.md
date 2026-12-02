# Presentation & 10-Minute Live Demo Script

## Slide Deck Outline

### Slide 1: Title & Core Question
- **Title:** *Clipping Bias Playground: Does Non-IID Data Break Fixed Clipping in DP-FedAvg?*
- **Research Question:** As data heterogeneity increases, how does the optimal fixed clip norm $C^*$ shift, and how much utility is lost compared to adaptive clipping?

### Slide 2: Background — DP-FedAvg Mechanics
- Client update $\Delta_k = w_k^{(E)} - w^{(t)}$
- L2 clipping: $\tilde{\Delta}_k = \Delta_k \cdot \min(1, C / \|\Delta_k\|_2)$
- Server aggregation + Gaussian mechanism: $\frac{1}{m}\sum_k \tilde{\Delta}_k + \mathcal{N}(0, (z C / m)^2 I)$
- Rényi Differential Privacy (RDP) accounting across $T$ rounds at $\delta = 10^{-5}$

### Slide 3: Why Non-IID Data Breaks Fixed Clipping
- Under Dirichlet($\alpha$) label skew, clients hold specialized subsets with divergent loss landscapes and update norms.
- **Too small $C$:** High clipping rate $\rightarrow$ large clipping bias $b_t = \bar{\Delta}_{\text{clipped}} - \bar{\Delta}_{\text{unclipped}}$ and angular misalignment.
- **Too large $C$:** Excess Gaussian noise $\propto (z C / m)^2 d$ overwhelms updates.
- **Norm Drift:** As training converges, update norms shrink, making any static $C$ suboptimal across phases.

### Slide 4: Experimental Setup (E1–E6)
- Primary benchmark: MNIST (`SmallMLP`, 9,946 params) & live Synthetic GMM (`LogisticRegression`)
- $N = 100$ clients, $m = 25$ sampled/round ($q = 0.25$), $E = 2$ local epochs, $T = 20$ rounds
- Dirichlet $\alpha \in \{100, 1.0, 0.5, 0.1\}$, $z \in \{0.4, 0.8, 1.2\}$, $C \in \{0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0\}$
- 5 paired seeds per configuration; matched $\varepsilon$ for Adaptive Quantile (Andrew et al. 2021)

### Slide 5: Key Findings (E1–E3)
- **E1 (Bias vs Heterogeneity):** Decreasing $\alpha$ increases clipping bias $\|b_t\|$ and reduces cosine alignment at fixed $C$.
- **E2 (Optimal $C^*$ Shift):** Optimal fixed $C^*$ shifts with $(\alpha, z)$ — a fixed $C$ tuned on IID data degrades under extreme non-IID or high noise.
- **E3 (Norm Drift):** Median and 90th-percentile update norms decay substantially over rounds, motivating adaptive thresholds.

### Slide 6: Fairness & Method Comparison (E4–E6)
- **E4 (Fairness):** Under label skew, client groups with larger norms suffer higher clip rates and uneven per-class accuracy drops.
- **E5/E6 (Fixes at Matched $\varepsilon$):** Adaptive quantile clipping ($\gamma = 0.5$) and Normalize-then-clip recover substantial utility without manual $C$ tuning.

### Slide 7: Practical Guidance & Takeaways
1. Never tune $C$ on IID validation proxies and deploy on non-IID clients without re-tuning or adapting.
2. Prefer **Adaptive Quantile Clipping** (with matched RDP budget splitting) as the default in heterogeneous FL.
3. Monitor per-group clip rates and bias cosine similarity—not just global accuracy.

---

## 10-Minute Live Demo Script (Section 14)

1. **(1 min) Problem Framing:** Open `app.py` (`streamlit run app.py`). State the core tension: privacy needs L2 clipping, clipping introduces directional & magnitude bias when client norms differ.
2. **(2 min) Tab 2 — Intuition (2D):**
   - Start with `"IID-like"` preset: show blue (true mean) and red (clipped mean) nearly overlapping.
   - Switch to `"Heterogeneous (few huge-norm clients)"`: watch the amber bias vector $b$ appear and angle error jump.
   - Drag a heavy client arrow tip with the mouse and slide $C$ from $3.5 \to 0.8$ to show bias growing live.
   - Toggle `"Normalize-then-clip"` and `"Add Byzantine Outlier"` to contrast robustness vs. directional preservation.
3. **(3 min) Tab 1 — Playground:**
   - Start in `Live (Synthetic LogReg)` with $\alpha = 100$ (near-IID). Show high accuracy, low bias, cosine similarity $\approx 1.0$.
   - Click **"🔥 Break it!"** ($\alpha = 0.1, C = 0.15, z = 0.8$): show clip rate spiking, bias $\|b_t\|$ jumping, and accuracy dropping.
   - Switch clipping method to `adaptive` and re-observe $C_t$ tracking client norms and recovering accuracy.
4. **(2 min) Tab 3 — Arena:**
   - Select $\alpha = 0.1, z = 0.8$ on precomputed MNIST sweeps.
   - Overlay Fixed $C \in \{0.1, 0.5, 5.0\}$ against Adaptive and Normalize-then-clip.
   - Highlight the **Accuracy vs. $C$** U-curve and the **Optimal $C^*$ Heatmap** across $(\alpha, z)$.
5. **(1 min) Fairness View (Tab 1 / E4):**
   - Show the **Per-Class Accuracy** bars and **Per-Client-Group Clip Rate** expander under $\alpha = 0.1$ vs $\alpha = 100$.
6. **(1 min) Tab 4 — Privacy-Utility & Takeaways:**
   - Show the $(\varepsilon, \text{accuracy})$ Pareto plot and demonstrate the RDP $\varepsilon$ calculator (`q=0.25, z=0.8, T=20, delta=1e-5`).
   - Summarize practical recommendations.
