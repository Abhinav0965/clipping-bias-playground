"""Tab 1: Interactive DP-FedAvg Playground."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from fl.server import FLConfig, SimulationResult, run_simulation
from ui.utils import build_summary_png, load_precomputed_sweeps

DEFAULTS = {
    "pg_mode": "Live (Synthetic LogReg)",
    "pg_num_clients": 40,
    "pg_clients_per_round": 10,
    "pg_local_epochs": 2,
    "pg_alpha": 1.0,
    "pg_clip_norm": 1.0,
    "pg_noise_z": 0.8,
    "pg_rounds": 25,
    "pg_seed": 42,
    "pg_method": "fixed",
    "pg_client_lr": 0.08,
    "pg_qty_skew": False,
}


def _ensure_defaults() -> None:
    for k, v in DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _apply_preset_break_it() -> None:
    st.session_state["pg_alpha"] = 0.1
    st.session_state["pg_clip_norm"] = 0.15
    st.session_state["pg_noise_z"] = 0.8
    st.session_state["pg_method"] = "fixed"
    st.session_state["pg_local_epochs"] = 3


def _reset_defaults() -> None:
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


def _find_closest_precomputed(
    summary_df: pd.DataFrame,
    history_df: pd.DataFrame,
    alpha: float,
    clip_norm: float,
    noise_z: float,
    method: str,
    seed: int,
) -> Optional[Dict[str, object]]:
    sub = summary_df[summary_df["method"] == method]
    if sub.empty:
        sub = summary_df
    if sub.empty:
        return None

    # Prefer matching seed if present, else closest hyperparameters
    seed_sub = sub[sub["seed"] == seed]
    if not seed_sub.empty:
        sub = seed_sub

    dist = (
        np.abs(np.log10(sub["alpha"].clip(1e-3)) - np.log10(max(alpha, 1e-3))) * 2.0
        + np.abs(np.log10(sub["clip_norm"].clip(1e-3)) - np.log10(max(clip_norm, 1e-3))) * 1.5
        + np.abs(sub["noise_multiplier"] - noise_z) * 1.2
    )
    best_row = sub.loc[dist.idxmin()]
    run_id = best_row["run_id"]
    run_hist = history_df[history_df["run_id"] == run_id].sort_values("round")
    return {"summary": best_row, "history": run_hist}


def _render_charts(
    hist: pd.DataFrame,
    per_class_acc: list,
    norms_hist_vals: Optional[list],
    clip_norm_line: float,
    group_clip_rates: Optional[Dict[int, float]],
    title_prefix: str,
) -> None:
    # Top KPI strip
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Final Test Accuracy", f"{hist['test_acc'].iloc[-1] * 100:.1f}%")
    k2.metric("Mean Clip Rate", f"{hist['clip_rate'].mean() * 100:.1f}%")
    k3.metric("Mean Bias ||b_t||", f"{hist['bias_norm'].mean():.3f}")
    k4.metric("Final Cosine Sim", f"{hist['cosine_sim'].iloc[-1]:.3f}")
    final_eps = hist["epsilon"].iloc[-1]
    k5.metric("Privacy ε (δ=1e-5)", "∞" if np.isinf(final_eps) else f"{final_eps:.2f}")

    col_a, col_b = st.columns(2)

    with col_a:
        fig_acc = make_subplots(specs=[[{"secondary_y": True}]])
        fig_acc.add_trace(
            go.Scatter(x=hist["round"], y=hist["test_acc"] * 100, name="Test Acc (%)", line=dict(color="#2563eb", width=2.5)),
            secondary_y=False,
        )
        fig_acc.add_trace(
            go.Scatter(x=hist["round"], y=hist["test_loss"], name="Test Loss", line=dict(color="#dc2626", dash="dash")),
            secondary_y=True,
        )
        fig_acc.update_layout(title="Global Accuracy & Loss per Round", height=340, margin=dict(l=20, r=20, t=45, b=20))
        fig_acc.update_yaxes(title_text="Accuracy (%)", secondary_y=False)
        fig_acc.update_yaxes(title_text="Loss", secondary_y=True)
        st.plotly_chart(fig_acc, use_container_width=True)

    with col_b:
        fig_bias = make_subplots(specs=[[{"secondary_y": True}]])
        fig_bias.add_trace(
            go.Scatter(x=hist["round"], y=hist["bias_norm"], name="Bias ||b_t||", line=dict(color="#7c3aed", width=2.5)),
            secondary_y=False,
        )
        fig_bias.add_trace(
            go.Scatter(x=hist["round"], y=hist["cosine_sim"], name="Cosine Sim", line=dict(color="#059669", width=2)),
            secondary_y=True,
        )
        fig_bias.update_layout(title="Clipping Bias & Cosine Similarity", height=340, margin=dict(l=20, r=20, t=45, b=20))
        fig_bias.update_yaxes(title_text="||b_t||", secondary_y=False)
        fig_bias.update_yaxes(title_text="Cosine Sim", range=[-1.05, 1.05], secondary_y=True)
        st.plotly_chart(fig_bias, use_container_width=True)

    col_c, col_d = st.columns(2)

    with col_c:
        fig_clip = make_subplots(specs=[[{"secondary_y": True}]])
        fig_clip.add_trace(
            go.Scatter(x=hist["round"], y=hist["clip_rate"] * 100, name="Clip Rate (%)", line=dict(color="#d97706", width=2.5)),
            secondary_y=False,
        )
        if np.isfinite(hist["clip_norm_used"]).all():
            fig_clip.add_trace(
                go.Scatter(x=hist["round"], y=hist["clip_norm_used"], name="Active C_t", line=dict(color="#0284c7", dash="dot")),
                secondary_y=True,
            )
        fig_clip.update_layout(title="Client Clip Rate & Adaptive Clip Norm C_t", height=340, margin=dict(l=20, r=20, t=45, b=20))
        fig_clip.update_yaxes(title_text="Clip Rate (%)", range=[-5, 105], secondary_y=False)
        fig_clip.update_yaxes(title_text="Clip Norm C_t", secondary_y=True)
        st.plotly_chart(fig_clip, use_container_width=True)

    with col_d:
        if norms_hist_vals is not None and len(norms_hist_vals) > 0:
            fig_hist = px.histogram(
                x=norms_hist_vals,
                nbins=min(15, max(5, len(norms_hist_vals))),
                labels={"x": "Client Update Norm ||Δ_k||"},
                title="Final-Round Client Update Norms vs Clip Threshold C",
            )
            if np.isfinite(clip_norm_line):
                fig_hist.add_vline(
                    x=clip_norm_line,
                    line_dash="dash",
                    line_color="#dc2626",
                    annotation_text=f"C = {clip_norm_line:.2f}",
                )
            fig_hist.update_layout(height=340, margin=dict(l=20, r=20, t=45, b=20), showlegend=False)
            st.plotly_chart(fig_hist, use_container_width=True)
        else:
            # For precomputed MNIST sweeps, plot median & p90 norm drift over rounds
            fig_drift = go.Figure()
            fig_drift.add_trace(go.Scatter(x=hist["round"], y=hist["norm_median"], name="Median ||Δ_k||", line=dict(color="#0f766e")))
            fig_drift.add_trace(go.Scatter(x=hist["round"], y=hist["norm_p90"], name="90th Percentile ||Δ_k||", line=dict(color="#ea580c")))
            if np.isfinite(hist["clip_norm_used"]).all():
                fig_drift.add_trace(go.Scatter(x=hist["round"], y=hist["clip_norm_used"], name="Clip Norm C_t", line=dict(color="#dc2626", dash="dash")))
            fig_drift.update_layout(title="Client Update Norm Drift Over Training", xaxis_title="Round", yaxis_title="Update Norm", height=340, margin=dict(l=20, r=20, t=45, b=20))
            st.plotly_chart(fig_drift, use_container_width=True)

    col_e, col_f = st.columns(2)
    with col_e:
        cls_df = pd.DataFrame(
            {
                "Class": [f"Class {i}" for i in range(len(per_class_acc))],
                "Accuracy (%)": [a * 100.0 for a in per_class_acc],
            }
        )
        fig_cls = px.bar(
            cls_df,
            x="Class",
            y="Accuracy (%)",
            title="Per-Class Accuracy (Fairness View)",
            color="Accuracy (%)",
            color_continuous_scale="Blues",
        )
        fig_cls.update_layout(height=320, yaxis_range=[0, 105], margin=dict(l=20, r=20, t=45, b=20))
        st.plotly_chart(fig_cls, use_container_width=True)

    with col_f:
        fig_eps = go.Figure()
        if np.isfinite(hist["epsilon"]).all():
            fig_eps.add_trace(
                go.Scatter(x=hist["round"], y=hist["epsilon"], name="Cumulative ε", line=dict(color="#0f172a", width=2.5))
            )
            fig_eps.update_layout(title="Cumulative Privacy Budget ε (δ = 1e-5)", xaxis_title="Round", yaxis_title="Epsilon (ε)", height=320, margin=dict(l=20, r=20, t=45, b=20))
        else:
            fig_eps.add_annotation(text="z = 0 or Non-Private (ε = ∞)", showarrow=False, font=dict(size=15))
            fig_eps.update_layout(title="Privacy Budget ε", height=320)
        st.plotly_chart(fig_eps, use_container_width=True)

    if group_clip_rates:
        with st.expander("Per-Client-Group Clip Rate (Grouped by Dominant Label)", expanded=False):
            gdf = pd.DataFrame(
                [
                    {"Dominant Label": f"Class {k}", "Mean Clip Rate (%)": v * 100.0}
                    for k, v in sorted(group_clip_rates.items())
                    if k >= 0
                ]
            )
            st.dataframe(gdf, use_container_width=True, hide_index=True)

    # Export buttons (CSV + PNG)
    exp1, exp2 = st.columns(2)
    with exp1:
        st.download_button(
            "⬇️ Export Metrics CSV",
            data=hist.to_csv(index=False).encode("utf-8"),
            file_name="dp_fedavg_metrics.csv",
            mime="text/csv",
        )
    with exp2:
        png_bytes = build_summary_png(hist, per_class_acc, title=title_prefix)
        st.download_button(
            "🖼️ Export Summary PNG",
            data=png_bytes,
            file_name="dp_fedavg_summary.png",
            mime="image/png",
        )


def render_playground() -> None:
    _ensure_defaults()
    st.subheader("Interactive DP-FedAvg Playground")
    st.markdown(
        "Tune heterogeneity (**Dirichlet α**), **clip norm $C$**, **noise multiplier $z$**, and **clipping strategy** "
        "to inspect training dynamics, clipping bias, and per-class fairness."
    )

    # Quick scenario buttons
    b1, b2, b3 = st.columns([1.4, 1.4, 4])
    with b1:
        st.button(
            "🔥 Break it! (α=0.1, small C)",
            on_click=_apply_preset_break_it,
            use_container_width=True,
            help="Sets extreme non-IID (α=0.1) with small fixed clip norm C=0.15 to expose severe bias.",
        )
    with b2:
        st.button(
            "🔄 Reset Defaults",
            on_click=_reset_defaults,
            use_container_width=True,
            help="Restore balanced baseline parameters.",
        )

    mode = st.radio(
        "Execution Mode",
        ["Live (Synthetic LogReg)", "MNIST (Precomputed + Custom Run)"],
        horizontal=True,
        key="pg_mode",
        help="Live synthetic runs instantly on the fly; MNIST mode loads precomputed sweeps or runs a short custom session.",
    )

    # Parameter controls
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        num_clients = st.slider(
            "Total Clients (N)", 10, 100, step=5, key="pg_num_clients",
            help="Total number of federated clients holding partitioned data.",
        )
        clients_per_round = st.slider(
            "Clients / Round (m)", 2, min(40, num_clients), step=1, key="pg_clients_per_round",
            help="Sampled clients per communication round (sampling rate q = m / N).",
        )
    with c2:
        alpha = st.select_slider(
            "Dirichlet α (Non-IID)",
            options=[0.05, 0.1, 0.25, 0.5, 1.0, 5.0, 100.0],
            key="pg_alpha",
            help="Lower α = more skewed label distribution across clients; 100 = near-IID.",
        )
        local_epochs = st.slider(
            "Local Epochs (E)", 1, 5, step=1, key="pg_local_epochs",
            help="More local epochs increase client drift and update norms under non-IID data.",
        )
    with c3:
        clip_norm = st.slider(
            "Clip Norm (C)", 0.05, 10.0, step=0.05, key="pg_clip_norm",
            help="L2 clipping threshold C (initial C_0 for adaptive clipping).",
        )
        noise_z = st.slider(
            "Noise Multiplier (z)", 0.0, 2.5, step=0.1, key="pg_noise_z",
            help="Gaussian noise std added to aggregate is z * C / m.",
        )
    with c4:
        method = st.selectbox(
            "Clipping Method",
            ["fixed", "adaptive", "normalize", "per_layer", "none"],
            key="pg_method",
            help="fixed: L2 clip; adaptive: Andrew et al. quantile 0.5; normalize: rescale all to C; per_layer: layerwise budgets; none: non-private FedAvg.",
        )
        rounds = st.slider(
            "Rounds (T)", 5, 50, step=5, key="pg_rounds",
            help="Total communication rounds.",
        )

    with st.expander("Advanced Options (Seed, Learning Rate, Quantity Skew)", expanded=False):
        a1, a2, a3 = st.columns(3)
        with a1:
            seed = st.number_input("Random Seed", min_value=0, max_value=9999, step=1, key="pg_seed")
        with a2:
            client_lr = st.number_input("Client LR", min_value=0.005, max_value=0.5, step=0.01, key="pg_client_lr")
        with a3:
            qty_skew = st.checkbox(
                "Enable Quantity Skew",
                key="pg_qty_skew",
                help="Clients also receive unequal numbers of samples via Dirichlet(0.5).",
            )

    if mode == "Live (Synthetic LogReg)":
        cfg = FLConfig(
            dataset="synthetic",
            model_type="logreg",
            num_clients=int(num_clients),
            clients_per_round=min(int(clients_per_round), int(num_clients)),
            local_epochs=int(local_epochs),
            client_lr=float(client_lr),
            alpha=float(alpha),
            clip_norm=float(clip_norm),
            noise_multiplier=float(noise_z),
            method=str(method),
            rounds=int(rounds),
            seed=int(seed),
            quantity_skew_beta=0.5 if qty_skew else None,
        )
        with st.spinner("Running live DP-FedAvg simulation..."):
            res: SimulationResult = run_simulation(cfg)
        _render_charts(
            hist=res.history,
            per_class_acc=res.final_per_class_acc,
            norms_hist_vals=res.last_round_norms,
            clip_norm_line=res.last_round_clip_norm,
            group_clip_rates=res.group_clip_summary,
            title_prefix=f"Live Synthetic (α={alpha}, C={clip_norm}, z={noise_z}, {method})",
        )
    else:
        summary_df, history_df = load_precomputed_sweeps()
        col_run, col_info = st.columns([1.4, 3])
        custom_clicked = col_run.button(
            "🚀 Run Custom MNIST Config",
            help="Runs live MNIST SmallCNN with up to 15 rounds for quick custom testing.",
        )
        if custom_clicked:
            capped_rounds = min(int(rounds), 15)
            col_info.info(f"Running custom MNIST SmallMLP simulation for {capped_rounds} rounds...")
            cfg = FLConfig(
                dataset="mnist",
                model_type="small_mlp",
                num_clients=int(num_clients),
                clients_per_round=min(int(clients_per_round), int(num_clients)),
                local_epochs=int(local_epochs),
                batch_size=128,
                client_lr=0.1,
                alpha=float(alpha),
                clip_norm=float(clip_norm),
                noise_multiplier=float(noise_z),
                method=str(method),
                rounds=capped_rounds,
                seed=int(seed),
                quantity_skew_beta=0.5 if qty_skew else None,
            )
            progress_bar = st.progress(0.0)
            res = run_simulation(
                cfg,
                progress_callback=lambda r, tot, _: progress_bar.progress(r / tot),
            )
            progress_bar.empty()
            _render_charts(
                hist=res.history,
                per_class_acc=res.final_per_class_acc,
                norms_hist_vals=res.last_round_norms,
                clip_norm_line=res.last_round_clip_norm,
                group_clip_rates=res.group_clip_summary,
                title_prefix=f"Custom MNIST CNN (α={alpha}, C={clip_norm}, z={noise_z}, {method})",
            )
        elif summary_df is not None and history_df is not None and not summary_df.empty:
            match = _find_closest_precomputed(
                summary_df, history_df, float(alpha), float(clip_norm), float(noise_z), str(method), int(seed)
            )
            if match is not None:
                srow = match["summary"]
                rhist = match["history"]
                col_info.success(
                    f"Showing closest precomputed MNIST run: α={srow['alpha']}, C={srow['clip_norm']}, "
                    f"z={srow['noise_multiplier']}, method={srow['method']}, seed={int(srow['seed'])}"
                )
                per_cls = [float(srow[f"acc_class_{i}"]) for i in range(10) if f"acc_class_{i}" in srow]
                grp_clip = {
                    i: float(srow[f"group_clip_{i}"])
                    for i in range(10)
                    if f"group_clip_{i}" in srow and pd.notna(srow[f"group_clip_{i}"])
                }
                _render_charts(
                    hist=rhist,
                    per_class_acc=per_cls,
                    norms_hist_vals=None,
                    clip_norm_line=float(srow["clip_norm"]),
                    group_clip_rates=grp_clip,
                    title_prefix=f"Precomputed MNIST (α={srow['alpha']}, C={srow['clip_norm']}, {srow['method']})",
                )
        else:
            col_info.warning(
                "No precomputed MNIST sweeps found in `results/`. Run `python experiments/run_sweeps.py` or click **Run Custom MNIST Config**."
            )
