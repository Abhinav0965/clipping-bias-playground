"""Streamlit entry point for Clipping Bias Playground."""

from __future__ import annotations

import streamlit as st

from ui import render_arena, render_intuition, render_playground, render_privacy


def main() -> None:
    st.set_page_config(
        page_title="Clipping Bias Playground",
        page_icon="📐",
        layout="wide",
    )

    st.title("📐 Clipping Bias Playground")
    st.caption(
        "An interactive study: *As data heterogeneity increases, how does the optimal fixed clip norm change, "
        "and how much utility is lost by using a fixed $C$ instead of an adaptive one?*"
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🎛️ Playground",
            "📐 Intuition (2D)",
            "⚔️ Arena",
            "🔒 Privacy-Utility",
        ]
    )

    with tab1:
        render_playground()
    with tab2:
        render_intuition()
    with tab3:
        render_arena()
    with tab4:
        render_privacy()


if __name__ == "__main__":
    main()
