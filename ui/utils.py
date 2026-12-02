"""Shared data-loading and export helpers for the Streamlit UI."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


@st.cache_data(show_spinner=False)
def load_precomputed_sweeps(
    results_dir: str = str(RESULTS_DIR),
) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """Load cached sweep summary and round-by-round history if available."""
    base = Path(results_dir)
    summary_path = base / "sweeps_summary.parquet"
    history_path = base / "sweeps_history.parquet"

    summary_df = pd.read_parquet(summary_path) if summary_path.exists() else None
    history_df = pd.read_parquet(history_path) if history_path.exists() else None

    if summary_df is None and (base / "sweeps_summary.csv").exists():
        summary_df = pd.read_csv(base / "sweeps_summary.csv")
    if history_df is None and (base / "sweeps_history.csv").exists():
        history_df = pd.read_csv(base / "sweeps_history.csv")

    return summary_df, history_df


def build_summary_png(
    history_df: pd.DataFrame,
    per_class_acc: List[float],
    title: str = "DP-FedAvg Clipping Bias Summary",
) -> bytes:
    """Render a 2x2 matplotlib PNG summary for reliable one-click PNG export."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), dpi=140)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    rounds = history_df["round"]

    # Panel 1: Accuracy & Loss
    ax = axes[0, 0]
    ax.plot(rounds, history_df["test_acc"] * 100.0, color="#2563eb", lw=2, label="Test Acc (%)")
    ax.set_xlabel("Round")
    ax.set_ylabel("Accuracy (%)", color="#2563eb")
    ax.grid(alpha=0.25)
    ax2 = ax.twinx()
    ax2.plot(rounds, history_df["test_loss"], color="#dc2626", lw=1.6, ls="--", label="Test Loss")
    ax2.set_ylabel("Loss", color="#dc2626")
    ax.set_title("Test Accuracy & Loss")

    # Panel 2: Clipping Rate & Adaptive C
    ax = axes[0, 1]
    ax.plot(rounds, history_df["clip_rate"] * 100.0, color="#d97706", lw=2, label="Clip Rate (%)")
    ax.set_xlabel("Round")
    ax.set_ylabel("Clip Rate (%)")
    ax.set_ylim(-5, 105)
    ax.grid(alpha=0.25)
    ax.set_title("Client Clipping Rate per Round")

    # Panel 3: Bias Norm & Cosine Similarity
    ax = axes[1, 0]
    ax.plot(rounds, history_df["bias_norm"], color="#7c3aed", lw=2, label="||Bias||")
    ax.set_xlabel("Round")
    ax.set_ylabel("Bias Magnitude ||b_t||", color="#7c3aed")
    ax.grid(alpha=0.25)
    ax2 = ax.twinx()
    ax2.plot(rounds, history_df["cosine_sim"], color="#059669", lw=1.8, ls=":", label="Cosine Sim")
    ax2.set_ylabel("Cosine Similarity", color="#059669")
    ax2.set_ylim(-1.05, 1.05)
    ax.set_title("Clipping Bias & Directional Alignment")

    # Panel 4: Per-class Accuracy
    ax = axes[1, 1]
    classes = [f"C{i}" for i in range(len(per_class_acc))]
    ax.bar(classes, [a * 100.0 for a in per_class_acc], color="#0ea5e9", edgecolor="#0369a1")
    ax.set_ylim(0, 105)
    ax.set_xlabel("Class")
    ax.set_ylabel("Accuracy (%)")
    ax.grid(axis="y", alpha=0.25)
    ax.set_title("Per-Class Accuracy (Fairness View)")

    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()
