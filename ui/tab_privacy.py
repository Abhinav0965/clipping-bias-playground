"""Tab 4: Privacy-Utility Pareto Frontier & Epsilon Calculator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from fl.privacy import compute_dp_epsilon, compute_epsilon_trajectory
from ui.utils import load_precomputed_sweeps


def render_privacy() -> None:
    st.subheader("Privacy-Utility Frontier & RDP Epsilon Calculator")
    st.markdown(
        "Examine the trade-off between **privacy budget $\\varepsilon$** (at fixed $\\delta$) and **model accuracy** "
        "across heterogeneity levels $\\alpha$ and clipping methods."
    )

    summary_df, _ = load_precomputed_sweeps()

    if summary_df is not None and not summary_df.empty:
        alphas = sorted(summary_df["alpha"].unique().tolist())
        sel_alphas = st.multiselect(
            "Select Dirichlet α levels to plot",
            options=alphas,
            default=[alphas[0], alphas[-1]] if len(alphas) >= 2 else alphas,
        )
        sel_methods = st.multiselect(
            "Select Clipping Methods",
            options=["fixed_best", "adaptive", "normalize", "per_layer"],
            default=["fixed_best", "adaptive", "normalize"],
            help="`fixed_best` takes the best fixed C* at each (α, z) to form the upper envelope for fixed clipping.",
        )

        fig_pareto = go.Figure()
        colors = ["#2563eb", "#059669", "#d97706", "#7c3aed", "#dc2626", "#0891b2"]
        dashes = ["solid", "dash", "dot", "dashdot"]

        for a_idx, alpha_val in enumerate(sel_alphas):
            a_df = summary_df[summary_df["alpha"] == alpha_val]
            for m_idx, method_name in enumerate(sel_methods):
                if method_name == "fixed_best":
                    f_df = a_df[a_df["method"] == "fixed"]
                    if f_df.empty:
                        continue
                    grp = (
                        f_df.groupby(["noise_multiplier", "clip_norm"])
                        .agg(
                            acc_mean=("final_test_acc", "mean"),
                            acc_std=("final_test_acc", "std"),
                            eps=("final_epsilon", "mean"),
                        )
                        .reset_index()
                    )
                    best_rows = grp.loc[grp.groupby("noise_multiplier")["acc_mean"].idxmax()]
                    best_rows = best_rows.sort_values("eps")
                    label = f"Fixed Best-C (α={alpha_val})"
                    x_vals = best_rows["eps"]
                    y_vals = best_rows["acc_mean"] * 100.0
                    y_err = best_rows["acc_std"].fillna(0.0) * 100.0
                else:
                    m_df = a_df[a_df["method"] == method_name]
                    if m_df.empty:
                        continue
                    grp = (
                        m_df.groupby("noise_multiplier")
                        .agg(
                            acc_mean=("final_test_acc", "mean"),
                            acc_std=("final_test_acc", "std"),
                            eps=("final_epsilon", "mean"),
                        )
                        .reset_index()
                        .sort_values("eps")
                    )
                    label = f"{method_name.capitalize()} (α={alpha_val})"
                    x_vals = grp["eps"]
                    y_vals = grp["acc_mean"] * 100.0
                    y_err = grp["acc_std"].fillna(0.0) * 100.0

                fig_pareto.add_trace(
                    go.Scatter(
                        x=x_vals,
                        y=y_vals,
                        error_y=dict(type="data", array=y_err.tolist(), visible=True),
                        mode="lines+markers",
                        name=label,
                        line=dict(
                            color=colors[a_idx % len(colors)],
                            dash=dashes[m_idx % len(dashes)],
                            width=2.3,
                        ),
                    )
                )

        fig_pareto.update_layout(
            title="Privacy-Utility Pareto Frontier (Test Accuracy vs ε at δ = 1e-5)",
            xaxis_title="Privacy Budget ε (lower = stronger privacy)",
            yaxis_title="Test Accuracy (%)",
            height=410,
            margin=dict(l=20, r=20, t=45, b=20),
        )
        st.plotly_chart(fig_pareto, use_container_width=True)
    else:
        st.info("Run `python experiments/run_sweeps.py` to populate the MNIST Privacy-Utility Pareto frontier.")

    st.markdown("---")
    st.subheader("Interactive RDP Epsilon Calculator")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        q = st.slider("Sampling Rate (q = m/N)", 0.02, 1.0, 0.2, 0.02, help="Fraction of clients sampled per round.")
    with c2:
        z = st.slider("Noise Multiplier (z)", 0.1, 3.0, 0.8, 0.05, help="Ratio of noise std to C/m.")
    with c3:
        rounds = st.slider("Rounds (T)", 5, 200, 30, 5, help="Number of DP-FedAvg rounds.")
    with c4:
        delta_exp = st.selectbox("Target δ", ["1e-4", "1e-5", "1e-6"], index=1)
        delta = float(delta_exp)

    eps_final = compute_dp_epsilon(sample_rate=q, noise_multiplier=z, steps=rounds, delta=delta)
    traj = compute_epsilon_trajectory(sample_rate=q, noise_multiplier=z, total_rounds=rounds, delta=delta)

    m1, m2 = st.columns([1, 2.5])
    with m1:
        st.metric(f"Cumulative ε (δ = {delta_exp})", f"{eps_final:.3f}")
        st.caption(
            f"Config: q={q:.2f}, z={z:.2f}, T={rounds}. "
            "Adaptive quantile clipping matches this exact ε via Andrew et al. budget splitting."
        )
    with m2:
        fig_traj = go.Figure()
        fig_traj.add_trace(
            go.Scatter(
                x=list(range(1, rounds + 1)),
                y=traj,
                mode="lines",
                line=dict(color="#0f172a", width=2.5),
                name="ε(t)",
            )
        )
        fig_traj.update_layout(
            title="Privacy Budget Growth Over Rounds",
            xaxis_title="Round t",
            yaxis_title="ε",
            height=260,
            margin=dict(l=20, r=20, t=40, b=20),
        )
        st.plotly_chart(fig_traj, use_container_width=True)
