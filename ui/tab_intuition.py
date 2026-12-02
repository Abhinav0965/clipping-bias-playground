"""Tab 2: Interactive 2D Geometry Intuition Tool."""

from __future__ import annotations

import json
from typing import Dict, List

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

PRESETS: Dict[str, List[Dict[str, float]]] = {
    "IID-like (similar norms)": [
        {"client": "Client 1", "x": 1.1, "y": 0.6},
        {"client": "Client 2", "x": 0.9, "y": 1.0},
        {"client": "Client 3", "x": 1.3, "y": 0.4},
        {"client": "Client 4", "x": 0.8, "y": 0.8},
        {"client": "Client 5", "x": 1.0, "y": 0.5},
    ],
    "Heterogeneous (few huge-norm clients)": [
        {"client": "Client 1", "x": 0.6, "y": 0.7},
        {"client": "Client 2", "x": 0.5, "y": 0.8},
        {"client": "Client 3", "x": 0.7, "y": 0.5},
        {"client": "Client 4 (Rare/Heavy)", "x": 3.6, "y": -1.4},
        {"client": "Client 5 (Rare/Heavy)", "x": 3.2, "y": -1.8},
    ],
    "Adversarial-looking outlier": [
        {"client": "Client 1", "x": 1.0, "y": 0.7},
        {"client": "Client 2", "x": 0.8, "y": 0.9},
        {"client": "Client 3", "x": 1.1, "y": 0.6},
        {"client": "Client 4", "x": 0.9, "y": 0.8},
        {"client": "Outlier", "x": -3.8, "y": -2.4},
    ],
}


def _compute_geometry_stats(vectors: np.ndarray, clip_c: float, mode: str) -> Dict[str, object]:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if mode == "Normalize-then-clip":
        scales = np.where(norms > 1e-9, clip_c / np.maximum(norms, 1e-9), 0.0)
        clipped = vectors * scales
    else:
        scales = np.minimum(1.0, clip_c / np.maximum(norms, 1e-9))
        clipped = vectors * scales

    true_mean = vectors.mean(axis=0)
    clipped_mean = clipped.mean(axis=0)
    bias_vec = clipped_mean - true_mean
    bias_mag = float(np.linalg.norm(bias_vec))

    tm_norm = float(np.linalg.norm(true_mean))
    cm_norm = float(np.linalg.norm(clipped_mean))
    if tm_norm > 1e-9 and cm_norm > 1e-9:
        cos_sim = float(np.clip(np.dot(true_mean, clipped_mean) / (tm_norm * cm_norm), -1.0, 1.0))
        angle_err = float(np.degrees(np.arccos(cos_sim)))
    else:
        cos_sim = 1.0
        angle_err = 0.0

    clip_rate = float(np.mean(norms.squeeze(-1) > clip_c))
    return {
        "clipped": clipped,
        "true_mean": true_mean,
        "clipped_mean": clipped_mean,
        "bias_vec": bias_vec,
        "bias_mag": bias_mag,
        "cos_sim": cos_sim,
        "angle_err": angle_err,
        "clip_rate": clip_rate,
    }


def _render_draggable_canvas(vectors: List[Dict[str, float]], clip_c: float, mode: str) -> None:
    """Embed an interactive HTML5 Canvas where users can drag client vector tips at 60fps."""
    vectors_json = json.dumps(vectors)
    mode_js = "normalize" if mode == "Normalize-then-clip" else "fixed"
    html_code = f"""
    <div style="font-family: Inter, system-ui, sans-serif; color: #1e293b;">
      <div style="display:flex; gap:16px; flex-wrap:wrap; align-items:flex-start;">
        <canvas id="geomCanvas" width="540" height="440"
          style="border:1px solid #cbd5e1; border-radius:10px; background:#ffffff; cursor:grab; touch-action:none;">
        </canvas>
        <div style="flex:1; min-width:220px; background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px; padding:14px;">
          <div style="font-weight:700; font-size:15px; margin-bottom:8px;">Live 2D Readouts (Drag any circle tip!)</div>
          <div id="readouts" style="font-size:14px; line-height:1.7;"></div>
          <hr style="border:none; border-top:1px solid #e2e8f0; margin:10px 0;">
          <div style="font-size:12px; color:#475569; line-height:1.5;">
            <div><span style="color:#64748b;">● Gray dashed:</span> Unclipped client updates</div>
            <div><span style="color:#0f172a;">● Dark solid:</span> Clipped client updates</div>
            <div><span style="color:#2563eb; font-weight:700;">● Blue arrow:</span> True unclipped mean</div>
            <div><span style="color:#dc2626; font-weight:700;">● Red arrow:</span> Clipped mean</div>
            <div><span style="color:#d97706; font-weight:700;">● Amber arrow:</span> Bias vector (b = clipped - true)</div>
          </div>
        </div>
      </div>
    </div>
    <script>
      const canvas = document.getElementById('geomCanvas');
      const ctx = canvas.getContext('2d');
      const readoutsEl = document.getElementById('readouts');
      let points = {vectors_json};
      const C = {float(clip_c):.4f};
      const MODE = "{mode_js}";

      const W = canvas.width, H = canvas.height;
      const cx = W / 2, cy = H / 2;
      const scale = 50; // 1 unit = 50px (range roughly -5..+5)
      let draggingIdx = -1;

      function toScreen(x, y) {{
        return [cx + x * scale, cy - y * scale];
      }}
      function toWorld(px, py) {{
        return [(px - cx) / scale, (cy - py) / scale];
      }}

      function drawArrow(x1, y1, x2, y2, color, width, dashed=false, label="") {{
        const [sx1, sy1] = toScreen(x1, y1);
        const [sx2, sy2] = toScreen(x2, y2);
        const dx = sx2 - sx1, dy = sy2 - sy1;
        const len = Math.hypot(dx, dy);
        ctx.save();
        ctx.strokeStyle = color;
        ctx.fillStyle = color;
        ctx.lineWidth = width;
        if (dashed) ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(sx1, sy1);
        ctx.lineTo(sx2, sy2);
        ctx.stroke();
        ctx.setLineDash([]);
        if (len > 6) {{
          const ang = Math.atan2(dy, dx);
          const head = 8 + width * 0.8;
          ctx.beginPath();
          ctx.moveTo(sx2, sy2);
          ctx.lineTo(sx2 - head * Math.cos(ang - Math.PI / 7), sy2 - head * Math.sin(ang - Math.PI / 7));
          ctx.lineTo(sx2 - head * Math.cos(ang + Math.PI / 7), sy2 - head * Math.sin(ang + Math.PI / 7));
          ctx.closePath();
          ctx.fill();
        }}
        if (label) {{
          ctx.font = "600 11px Inter, sans-serif";
          ctx.fillText(label, sx2 + 6, sy2 - 6);
        }}
        ctx.restore();
      }}

      function render() {{
        ctx.clearRect(0, 0, W, H);

        // Grid
        ctx.strokeStyle = "#f1f5f9";
        ctx.lineWidth = 1;
        for (let g = -5; g <= 5; g++) {{
          const [gx, _] = toScreen(g, 0);
          const [__, gy] = toScreen(0, g);
          ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, H); ctx.stroke();
          ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(W, gy); ctx.stroke();
        }}

        // Axes
        ctx.strokeStyle = "#cbd5e1";
        ctx.lineWidth = 1.3;
        ctx.beginPath(); ctx.moveTo(0, cy); ctx.lineTo(W, cy); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(cx, 0); ctx.lineTo(cx, H); ctx.stroke();

        // Clip circle
        ctx.save();
        ctx.strokeStyle = "#0ea5e9";
        ctx.fillStyle = "rgba(14, 165, 233, 0.06)";
        ctx.lineWidth = 2;
        ctx.setLineDash([6, 4]);
        ctx.beginPath();
        ctx.arc(cx, cy, C * scale, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.restore();

        // Compute clipped and means
        let sumX = 0, sumY = 0, cSumX = 0, cSumY = 0, clippedCount = 0;
        const clippedPts = [];
        for (const p of points) {{
          const norm = Math.hypot(p.x, p.y);
          if (norm > C) clippedCount++;
          let s = 1.0;
          if (MODE === "normalize") {{
            s = norm > 1e-9 ? C / norm : 0.0;
          }} else {{
            s = norm > C ? C / norm : 1.0;
          }}
          const cxp = p.x * s, cyp = p.y * s;
          clippedPts.push({{x: cxp, y: cyp, orig: p}});
          sumX += p.x; sumY += p.y;
          cSumX += cxp; cSumY += cyp;
        }}
        const n = Math.max(1, points.length);
        const tm = {{x: sumX / n, y: sumY / n}};
        const cm = {{x: cSumX / n, y: cSumY / n}};
        const bias = {{x: cm.x - tm.x, y: cm.y - tm.y}};

        // Draw client vectors
        clippedPts.forEach((cp, idx) => {{
          const p = cp.orig;
          drawArrow(0, 0, p.x, p.y, "#94a3b8", 1.6, true);
          drawArrow(0, 0, cp.x, cp.y, "#334155", 2.0, false);
          const [sx, sy] = toScreen(p.x, p.y);
          ctx.beginPath();
          ctx.arc(sx, sy, 6, 0, Math.PI * 2);
          ctx.fillStyle = idx === draggingIdx ? "#0284c7" : "#475569";
          ctx.fill();
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 1.5;
          ctx.stroke();
          ctx.fillStyle = "#334155";
          ctx.font = "11px Inter, sans-serif";
          ctx.fillText(p.client, sx + 8, sy + 4);
        }});

        // Means and Bias
        drawArrow(0, 0, tm.x, tm.y, "#2563eb", 3.2, false, "True Mean");
        drawArrow(0, 0, cm.x, cm.y, "#dc2626", 3.2, false, "Clipped Mean");
        drawArrow(tm.x, tm.y, cm.x, cm.y, "#d97706", 2.8, false, "Bias b");

        const biasMag = Math.hypot(bias.x, bias.y);
        const tmNorm = Math.hypot(tm.x, tm.y);
        const cmNorm = Math.hypot(cm.x, cm.y);
        let cosSim = 1.0, angDeg = 0.0;
        if (tmNorm > 1e-9 && cmNorm > 1e-9) {{
          cosSim = Math.max(-1, Math.min(1, (tm.x * cm.x + tm.y * cm.y) / (tmNorm * cmNorm)));
          angDeg = Math.acos(cosSim) * 180 / Math.PI;
        }}
        const clipRate = (clippedCount / n) * 100;

        readoutsEl.innerHTML = `
          <div><b>Clip Radius C:</b> ${{C.toFixed(2)}} (${{MODE}})</div>
          <div><b>Bias Magnitude ||b||:</b> <span style="color:#d97706;font-weight:700;">${{biasMag.toFixed(3)}}</span></div>
          <div><b>Angle Error:</b> <span style="color:#dc2626;font-weight:700;">${{angDeg.toFixed(1)}}°</span></div>
          <div><b>Cosine Similarity:</b> ${{cosSim.toFixed(3)}}</div>
          <div><b>Client Clip Rate:</b> ${{clipRate.toFixed(0)}}% (${{clippedCount}}/${{n}})</div>
        `;
      }}

      function getPos(e) {{
        const rect = canvas.getBoundingClientRect();
        const clientX = e.touches ? e.touches[0].clientX : e.clientX;
        const clientY = e.touches ? e.touches[0].clientY : e.clientY;
        return [clientX - rect.left, clientY - rect.top];
      }}

      canvas.addEventListener('pointerdown', (e) => {{
        const [mx, my] = getPos(e);
        let best = -1, bestDist = 18;
        points.forEach((p, idx) => {{
          const [sx, sy] = toScreen(p.x, p.y);
          const d = Math.hypot(mx - sx, my - sy);
          if (d < bestDist) {{ bestDist = d; best = idx; }}
        }});
        draggingIdx = best;
        if (best >= 0) canvas.style.cursor = 'grabbing';
      }});

      window.addEventListener('pointermove', (e) => {{
        if (draggingIdx < 0) return;
        const [mx, my] = getPos(e);
        const [wx, wy] = toWorld(mx, my);
        points[draggingIdx].x = Math.max(-5.0, Math.min(5.0, wx));
        points[draggingIdx].y = Math.max(-5.0, Math.min(5.0, wy));
        render();
      }});

      window.addEventListener('pointerup', () => {{
        draggingIdx = -1;
        canvas.style.cursor = 'grab';
      }});

      render();
    </script>
    """
    components.html(html_code, height=465)


def render_intuition() -> None:
    st.subheader("2D Geometric Intuition: Why Clipping Introduces Bias")
    st.markdown(
        "When client updates have **heterogeneous magnitudes**, fixed L2 clipping shrinks large updates "
        "disproportionately. Even when all updates point in valid directions, the **clipped mean (red)** "
        "pulls away from the **true mean (blue)**, creating a systematic **bias vector $b$ (amber)**."
    )

    c1, c2, c3, c4 = st.columns([2, 1.5, 1.5, 1.4])
    with c1:
        preset_name = st.selectbox(
            "Preset Scenario",
            list(PRESETS.keys()),
            help="Choose a canonical client update geometry or edit vectors manually.",
        )
    with c2:
        clip_c = st.slider(
            "Clip Circle Radius C",
            min_value=0.2,
            max_value=4.0,
            value=1.2,
            step=0.1,
            help="Updates outside this circle are rescaled onto the boundary.",
        )
    with c3:
        geom_mode = st.selectbox(
            "Clipping Rule",
            ["Fixed L2 Clip", "Normalize-then-clip"],
            help="Fixed L2 clips norms > C; Normalize-then-clip puts all vectors on the circle.",
        )
    with c4:
        add_byzantine = st.checkbox(
            "Add Byzantine Outlier",
            value=False,
            help="Inject an extreme adversarial vector (-4.2, -3.5) to test robustness vs bias.",
        )

    vectors = [dict(v) for v in PRESETS[preset_name]]
    if add_byzantine:
        vectors.append({"client": "Byzantine", "x": -4.2, "y": -3.5})

    _render_draggable_canvas(vectors, clip_c=clip_c, mode=geom_mode)

    with st.expander("Numeric Vector Editor & Static Analytical View", expanded=False):
        df_init = pd.DataFrame(vectors)
        edited_df = st.data_editor(
            df_init,
            num_rows="dynamic",
            use_container_width=True,
            key=f"geom_editor_{preset_name}_{add_byzantine}",
        )
        clean_df = edited_df.dropna(subset=["x", "y"])
        if len(clean_df) >= 1:
            mat = clean_df[["x", "y"]].to_numpy(dtype=np.float64)
            stats = _compute_geometry_stats(mat, clip_c=clip_c, mode=geom_mode)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Bias ||b||", f"{stats['bias_mag']:.3f}")
            m2.metric("Angle Error", f"{stats['angle_err']:.1f}°")
            m3.metric("Cosine Similarity", f"{stats['cos_sim']:.3f}")
            m4.metric("Clip Rate", f"{stats['clip_rate'] * 100:.0f}%")

            fig = go.Figure()
            theta = np.linspace(0, 2 * np.pi, 180)
            fig.add_trace(
                go.Scatter(
                    x=clip_c * np.cos(theta),
                    y=clip_c * np.sin(theta),
                    mode="lines",
                    name=f"Clip Circle (C={clip_c:.2f})",
                    line=dict(color="#0ea5e9", dash="dash"),
                )
            )
            for idx, row in clean_df.iterrows():
                fig.add_trace(
                    go.Scatter(
                        x=[0, row["x"]],
                        y=[0, row["y"]],
                        mode="lines+markers",
                        name=str(row["client"]),
                        line=dict(color="#94a3b8", dash="dot"),
                    )
                )
            tm = stats["true_mean"]
            cm = stats["clipped_mean"]
            fig.add_trace(
                go.Scatter(
                    x=[0, tm[0]],
                    y=[0, tm[1]],
                    mode="lines+markers",
                    name="True Mean",
                    line=dict(color="#2563eb", width=4),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[0, cm[0]],
                    y=[0, cm[1]],
                    mode="lines+markers",
                    name="Clipped Mean",
                    line=dict(color="#dc2626", width=4),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[tm[0], cm[0]],
                    y=[tm[1], cm[1]],
                    mode="lines+markers",
                    name="Bias b",
                    line=dict(color="#d97706", width=3),
                )
            )
            fig.update_layout(
                height=420,
                xaxis=dict(scaleanchor="y", scaleratio=1, zeroline=True),
                yaxis=dict(zeroline=True),
                margin=dict(l=20, r=20, t=20, b=20),
            )
            st.plotly_chart(fig, use_container_width=True)
