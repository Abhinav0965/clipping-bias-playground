# Clipping Bias Playground

**An Interactive Study: Does Non-IID Data Break Fixed Clipping in DP-FedAvg?**

Differentially Private Federated Averaging (DP-FedAvg) bounds each client's update norm to $C$ before averaging and adding Gaussian noise $\mathcal{N}(0, (z C / m)^2 I)$. Under **non-IID** client data (Dirichlet label skew), client update norms vary dramatically across participants. A single fixed clip threshold $C$ clips some client groups far more than others, inducing a systematic **clipping bias** $b_t = \bar{\Delta}_{\text{clipped}} - \bar{\Delta}_{\text{unclipped}}$ that slows convergence, shifts the optimal fixed $C^*$, and disproportionately harms underrepresented or harder classes.

> **Core Research Question:** *As data heterogeneity increases, how does the optimal fixed clip norm change, and how much utility is lost by using a fixed $C$ instead of an adaptive one?*

---

## Repository Structure

```
├── app.py                    # Streamlit dashboard entry point
├── requirements.txt
├── pytest.ini
├── fl/
│   ├── __init__.py
│   ├── data.py               # Synthetic GMM + MNIST loading, Dirichlet(alpha) & quantity skew partitioning
│   ├── models.py             # LogisticRegression & SmallCNN (<100k params)
│   ├── client.py             # Local client SGD & parameter vector utilities
│   ├── server.py             # DP-FedAvg server loop (sampling, clipping, noise, aggregation)
│   ├── clipping.py           # fixed, adaptive (Andrew et al. 2021), normalize-then-clip, per-layer, none
│   ├── metrics.py            # Bias ||b_t||, cosine similarity, clip rate, norm percentiles, per-class acc
│   └── privacy.py            # Rényi DP accountant via dp-accounting (matched epsilon for adaptive)
├── experiments/
│   ├── run_sweeps.py         # Grid sweep over (alpha, C, z, method, seed) for E1–E6
│   └── analysis.ipynb        # Statistical analysis & E1–E6 publication plots
├── results/                  # Cached Parquet/CSV sweep outputs
├── ui/
│   ├── __init__.py
│   ├── utils.py              # Cached sweep loader & PNG summary exporter
│   ├── tab_playground.py     # Tab 1: Live Synthetic & Precomputed/Custom MNIST Playground
│   ├── tab_intuition.py      # Tab 2: Interactive 2D draggable vector geometry view
│   ├── tab_arena.py          # Tab 3: Method comparison, Sweep C, & optimal-C heatmap
│   └── tab_privacy.py        # Tab 4: Privacy-Utility Pareto frontier & RDP epsilon calculator
├── report/
│   ├── report.md             # Technical research report (E1–E6)
│   └── slides.md             # 10-minute presentation & live demo script
└── tests/
    ├── test_clipping.py
    ├── test_partition.py
    ├── test_privacy.py
    └── test_simulation.py
```

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Unit & Integration Tests
```bash
pytest -v
```

### 3. Run Experimental Sweeps (Optional — Precomputed Results Included)
```bash
python experiments/run_sweeps.py --seeds 5 --rounds 20
```

### 4. Launch the Interactive Streamlit Dashboard
```bash
streamlit run app.py
```

---

## Dashboard Tabs

1. **🎛️ Playground**: Configure clients, sampling rate, Dirichlet $\alpha$, clip norm $C$, noise multiplier $z$, and clipping method. Includes **"Break it!"** preset, norm distribution histogram, per-class accuracy (fairness), and CSV/PNG export.
2. **📐 Intuition (2D)**: Drag client update arrows directly on a 2D canvas and adjust the clip circle radius $C$ to watch the true mean, clipped mean, bias vector $b$, and angle error update at 60 FPS.
3. **⚔️ Arena**: Compare Fixed (swept over $C$), Adaptive Quantile (0.5), Normalize-then-clip, Per-layer clipping, and Non-Private FedAvg, plus an optimal $C^*$ heatmap across $(\alpha, z)$.
4. **🔒 Privacy-Utility**: Explore the $(\varepsilon, \text{accuracy})$ Pareto frontier at $\delta = 10^{-5}$ and calculate cumulative privacy budgets via `dp-accounting`.
