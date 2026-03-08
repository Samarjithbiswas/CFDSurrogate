"""CFDSurrogate Dashboard. Author: Samarjith Biswas"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, streamlit as st, plotly.graph_objects as go
from cfdsurrogate.physics.airfoil import naca4_airfoil, generate_mesh_around_airfoil
from cfdsurrogate.physics.panel_method import HessSmithPanelMethod

st.set_page_config(page_title="CFDSurrogate", page_icon="✈️", layout="wide")
st.title("CFDSurrogate: Airfoil Flow Prediction")

st.sidebar.header("Airfoil")
code = st.sidebar.selectbox("NACA 4-digit", ["0012", "0015", "0018", "2412", "4412", "4415"])
aoa = st.sidebar.slider("Angle of Attack [deg]", -5.0, 15.0, 2.0, 0.5)
n_pts = st.sidebar.slider("Surface points", 30, 100, 60, 10)

coords = naca4_airfoil(code, n_points=n_pts)
mesh = generate_mesh_around_airfoil(coords, n_interior=200, seed=42)

col1, col2 = st.columns(2)
with col1:
    st.subheader(f"NACA {code} Airfoil")
    fig_a = go.Figure()
    fig_a.add_trace(go.Scatter(x=coords[:, 0], y=coords[:, 1], mode="lines", fill="toself"))
    fig_a.update_layout(yaxis=dict(scaleanchor="x"), height=300, template="plotly_white")
    st.plotly_chart(fig_a, use_container_width=True)

with col2:
    st.subheader(f"Mesh ({mesh.n_nodes} nodes, {mesh.n_edges} edges)")
    fig_m = go.Figure()
    for e in mesh.edges[:500]:  # Plot subset of edges
        x0, y0 = mesh.nodes[e[0]]
        x1, y1 = mesh.nodes[e[1]]
        fig_m.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines",
                                    line=dict(color="gray", width=0.3), showlegend=False))
    fig_m.update_layout(yaxis=dict(scaleanchor="x"), height=300, template="plotly_white")
    st.plotly_chart(fig_m, use_container_width=True)

if st.button("Solve (Panel Method)"):
    with st.spinner("Computing..."):
        panel = HessSmithPanelMethod(coords)
        sol = panel.compute_field(mesh.nodes, aoa)
    st.metric("Lift coefficient Cl", f"{sol.Cl:.4f}")
    st.metric("Thin airfoil theory Cl", f"{2*np.pi*np.radians(aoa):.4f}")

    fig_cp = go.Figure()
    fig_cp.add_trace(go.Scatter(x=panel.xm, y=sol.Cp_surface, mode="lines+markers", name="Cp"))
    fig_cp.update_layout(yaxis=dict(autorange="reversed"), xaxis_title="x/c",
                          yaxis_title="Cp", height=400, template="plotly_white")
    st.plotly_chart(fig_cp, use_container_width=True)

st.caption("CFDSurrogate v1.0.0 | Samarjith Biswas | University of Arizona")
