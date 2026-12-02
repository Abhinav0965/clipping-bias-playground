"""Tab 3: Arena — Method Comparison & Optimal-C Shift."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from fl.server import FLConfig, run_simulation
from ui.utils import load_precomputed_sweeps


def render_arena() -> None:
    st.subheader("Arena: Fixed vs Adaptive vs Normalize-then-Clip")
    st.markdown(
        "Compare convergence curves across clipping strategies, sweep fixed $C$ to locate the optimum, "
        "and visualize how **optimal fixed $C^*$ shifts with heterogeneity $\\alpha$ and noise $z$**."
    )

    summary_df, history_df = load_precomputed_sweeps()

    if summary_df is None or history_df is None or summary_df.empty:
        st.warning("Precomputed MNIST sweeps not yet found in `results/`. Showing fast live synthetic Arena instead.")
        _render_live_synthetic_arena()
        return

    alphas = sorted(summary_df["alpha"].unique().tolist())
    noises = sorted(summary_df["noise_multiplier"].unique().tolist())
    c_values = sorted(summary_df.loc[summary_df["method"] == "fixed", "clip_norm"].unique().tolist())

    c1, c2, c3 = st.columns(3)
    with c1:
        sel_alpha = st.select_slider("Dirichlet α", options=alphas, value=alphas[min(1, len(alphas) - 1)])
    with c2:
        sel_z = st.select_slider("Noise Multiplier (z)", options=noises, value=noises[min(1, len(noises) - 1)])
    with c3:
        sel_fixed_cs = st.multiselect(
            "Fixed C values to overlay",
            options=c_values,
            default=c_values[:3] if len(c_values) >= 3 else c_values,
        )

    # Overlay convergence curves (mean across seeds)
    sub_hist = history_df[
        (history_df["alpha"] == sel_alpha) & (history_df["noise_multiplier"] == sel_z)
    ]

    fig_conv = go.Figure()
    for c_val in sel_fixed_cs:
        f_sub = sub_hist[(sub_hist["method"] == "fixed") & (sub_hist["clip_norm"] == c_val)]
        if not f_sub.empty:
            grp = f_sub.groupby("round")["test_acc"].agg(["mean", "std"]).reset_index()
            fig_conv.add_trace(
                go.Scatter(
                    x=grp["round"],
                    y=grp["mean"] * 100.0,
                    mode="lines",
                    name=f"Fixed C={c_val}",
                )
            )

    method_styles = {
        "adaptive": ("Adaptive Quantile (0.5)", "#059669", 3.0),
        "normalize": ("Normalize-then-clip", "#d97706", 2.5),
        "per_layer": ("Per-Layer Clipping", "#7c3aed", 2.2),
    }
    for m_key, (label, color, width) in method_styles.items():
        m_sub = sub_hist[sub_hist["method"] == m_key]
        if not m_sub.empty:
            grp = m_sub.groupby("round")["test_acc"].mean().reset_index()
            fig_conv.add_trace(
                go.Scatter(
                    x=grp["round"],
                    y=grp["test_acc"] * 100.0,
                    mode="lines",
                    name=label,
                    line=dict(color=color, width=width),
                )
            )

    # Non-private upper bound (noise=0, method=none)
    none_sub = history_df[(history_df["alpha"] == sel_alpha) & (history_df["method"] == "none")]
    if not none_sub.empty:
        grp = none_sub.groupby("round")["test_acc"].mean().reset_index()
        fig_conv.add_trace(
            go.Scatter(
                x=grp["round"],
                y=grp["test_acc"] * 100.0,
                mode="lines",
                name="Non-Private FedAvg (Upper Bound)",
                line=dict(color="#0f172a", dash="dash", width=2),
            )
        )

    fig_conv.update_layout(
        title=f"Convergence Overlay (α={sel_alpha}, z={sel_z}, Mean Across Seeds)",
        xaxis_title="Round",
        yaxis_title="Test Accuracy (%)",
        height=390,
        margin=dict(l=20, r=20, t=45, b=20),
    )
    st.plotly_chart(fig_conv, use_container_width=True)

    # Sweep C button & plot + Optimal C Heatmap
    col_l, col_r = st.columns(2)
    with col_l:
        sweep_btn = st.button("📈 Sweep C (Accuracy vs Clip Norm)", use_container_width=True)
        # Always render C-sweep for selected (alpha, z), button refreshes / highlights
        sweep_sub = summary_df[
            (summary_df["alpha"] == sel_alpha)
            & (summary_df["noise_multiplier"] == sel_z)
            & (summary_df["method"] == "fixed")
        ]
        if not sweep_sub.empty:
            grp = sweep_sub.groupby("clip_norm")["final_test_acc"].agg(["mean", "std"]).reset_index()
            grp["std"] = grp["std"].fillna(0.0)
            best_idx = grp["mean"].idxmax()
            best_c = float(grp.loc[best_idx, "clip_norm"])
            best_acc = float(grp.loc[best_idx, "mean"] * 100.0)

            fig_sw = go.Figure()
            fig_sw.add_trace(
                go.Scatter(
                    x=grp["clip_norm"],
                    y=grp["mean"] * 100.0,
                    error_y=dict(type="data", array=(grp["std"] * 100.0).tolist(), visible=True),
                    mode="lines+markers",
                    name="Fixed Clipping",
                    line=dict(color="#2563eb", width=2.5),
                )
            )
            fig_sw.add_trace(
                go.Scatter(
                    x=[best_c],
                    y=[best_acc],
                    mode="markers+text",
                    name=f"Best Fixed C* = {best_c}",
                    marker=dict(color="#dc2626", size=12, symbol="star"),
                    text=[f"Best C*={best_c} ({best_acc:.1f}%)"],
                    textposition="top center",
                )
            )

            # Horizontal reference lines for adaptive & normalize
            for m_key, label, color in [
                ("adaptive", "Adaptive (0.5)", "#059669"),
                ("normalize", "Normalize-then-clip", "#d97706"),
            ]:
                m_rows = summary_df[
                    (summary_df["alpha"] == sel_alpha)
                    & (summary_df["noise_multiplier"] == sel_z)
                    & (summary_df["method"] == m_key)
                ]
                if not m_rows.empty:
                    m_acc = float(m_rows["final_test_acc"].mean() * 100.0)
                    fig_sw.add_hline(
                        y=m_acc,
                        line_dash="dash",
                        line_color=color,
                        annotation_text=f"{label}: {m_acc:.1f}%",
                    )

            fig_sw.update_xaxes(type="log", title="Clip Norm C (log scale)")
            fig_sw.update_yaxes(title="Final Test Accuracy (%)")
            fig_sw.update_layout(
                title=f"Accuracy vs Fixed C (α={sel_alpha}, z={sel_z})" + (" [Refreshed]" if sweep_btn else ""),
                height=370,
                margin=dict(l=20, r=20, t=45, b=20),
            )
            st.plotly_chart(fig_sw, use_container_width=True)

    with col_r:
        fixed_all = summary_df[summary_df["method"] == "fixed"]
        if not fixed_all.empty:
            grouped = (
                fixed_all.groupby(["alpha", "noise_multiplier", "clip_norm"])["final_test_acc"]
                .mean()
                .reset_index()
            )
            idx_best = grouped.groupby(["alpha", "noise_multiplier"])["final_test_acc"].idxmax()
            best_table = grouped.loc[idx_best]
            piv = best_table.pivot(index="alpha", columns="noise_multiplier", values="clip_norm")
            piv = piv.sort_index(ascending=False)

            fig_hm = px.imshow(
                piv,
                text_auto=True,
                aspect="auto",
                color_continuous_scale="YlOrRd",
                labels=dict(x="Noise Multiplier (z)", y="Dirichlet α", color="Best C*"),
                title="Optimal Fixed C* Across (α, z)",
            )
            fig_hm.update_layout(height=370, margin=dict(l=20, r=20, t=45, b=20))
            st.plotly_chart(fig_hm, use_container_width=True)


def _render_live_synthetic_arena() -> None:
    alpha = st.select_slider("Dirichlet α", options=[0.1, 0.5, 1.0, 100.0], value=0.5, key="live_arena_a")
    z = st.slider("Noise Multiplier (z)", 0.2, 1.5, 0.8, 0.2, key="live_arena_z")
    if st.button("Run Live Synthetic Comparison"):
        fig = go.Figure()
        for label, method, c_val in [
            ("Fixed C=0.2", "fixed", 0.2),
            ("Fixed C=1.0", "fixed", 1.0),
            ("Fixed C=3.0", "fixed", 3.0),
            ("Adaptive (0.5)", "adaptive", 1.0),
            ("Normalize-then-clip", "normalize", 1.0),
        ]:
            res = run_simulation(
                FLConfig(
                    dataset="synthetic",
                    model_type="logreg",
                    alpha=float(alpha),
                    clip_norm=float(c_val),
                    noise_multiplier=float(z),
                    method=method,
                    rounds=25,
                    seed=42,
                )
            )
            fig.add_trace(go.Scatter(x=res.history["round"], y=res.history["test_acc"] * 100.0, name=label))
        fig.update_layout(title=f"Live Synthetic Arena (α={alpha}, z={z})", xaxis_title="Round", yaxis_title="Accuracy (%)")
        st.plotly_chart(fig, use_container_width=True)
