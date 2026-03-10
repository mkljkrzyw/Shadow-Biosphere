import streamlit as st
import plotly.graph_objects as go
import networkx as nx
import numpy as np
import torch
import sys
import os

# Fix ścieżek
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(current_dir))

from scripts.build_graph import build_full_kida_graph, BASE_DIR
from scripts.train_prep import convert_to_pyg
from scripts.model import GE_GNN
from scripts.guardrails import compute_physical_guardrails
from scripts.genai_simulator import generate_shadow_biosphere

# --- KONFIGURACJA UI ---
st.set_page_config(page_title="Cyfrowy Bliźniak | HACK-4-SAGE", layout="wide", initial_sidebar_state="expanded")

# Wymuszenie czarnego tła i neonowych akcentów CSS
st.markdown("""
    <style>
    .stApp { background-color: #050505; color: #00ffcc; font-family: 'Courier New', monospace; }
    h1, h2, h3 { color: #00ffcc; text-shadow: 0 0 5px #00ffcc; }
    .stMetric label { color: #888 !important; }
    .stMetric value { color: #00ffcc !important; text-shadow: 0 0 5px #00ffcc; }
    </style>
""", unsafe_allow_html=True)

# --- BACKEND CACHE ---
@st.cache_resource
def init_system():
    G = build_full_kida_graph(BASE_DIR)
    pyg_data = convert_to_pyg(G)
    model = GE_GNN(in_channels=1)
    gE_baseline, _ = compute_physical_guardrails(model, pyg_data)
    # Generowanie pozycji 3D dla grafu
    pos_3d = nx.spring_layout(G, dim=3, seed=42)
    return G, pyg_data, model, gE_baseline, pos_3d

G, pyg_data, model, gE_baseline, pos_3d = init_system()

# --- SIDEBAR: KONTROLA MISJI ---
st.sidebar.title("🚀 MISSION CONTROL")
st.sidebar.markdown("---")
planet = st.sidebar.selectbox("CEL OBSERWACJI", ["K2-18 b", "LHS 1140 b", "TRAPPIST-1 e"])
st.sidebar.markdown("### 🧬 GenAI SIMULATOR")
perturbation = st.sidebar.slider("Wstrzyknij Anomalię (Shadow Biosphere)", min_value=0.0, max_value=10.0, value=0.0, step=0.5)

# Symulacja GenAI na podstawie suwaka
if perturbation > 0:
    synth_x = generate_shadow_biosphere(pyg_data.x, perturbation)
    pyg_data_synth = pyg_data.clone()
    pyg_data_synth.x = synth_x
    gE_current, _ = compute_physical_guardrails(model, pyg_data_synth)
else:
    gE_current = gE_baseline

anomaly_score = torch.abs(gE_current - gE_baseline).item() * 100

# --- NAGŁÓWEK ---
st.title("🛰️ SHADOW BIOSPHERE DETECTOR")
st.markdown(f"**CEL:** `{planet}` | **MODEL:** `GE-GNN (Physics-Informed)` | **STATUS:** `ONLINE`")
st.markdown("---")

# --- WSKAŹNIKI TOP ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("WĘZŁY CHEMICZNE", len(G.nodes()))
col2.metric("POŁĄCZENIA (REAKCJE)", len(G.edges()))
col3.metric("ENERGIA GIBBSA (BASELINE)", f"{gE_baseline.item():.4f}")
col4.metric("ENERGIA GIBBSA (CURRENT)", f"{gE_current.item():.4f}", delta=f"{(gE_current - gE_baseline).item():.4f}")

# --- SEKCJA GŁÓWNA: GRAF 3D I GAUGE ---
c1, c2 = st.columns([2, 1])

with c1:
    st.markdown("### 🕸️ MAPA REAKCJI ATMOSFERYCZNYCH (3D)")
    # --- RYSOWANIE GRAFU 3D PLOTLY ---
    edge_x, edge_y, edge_z = [], [], []
    for edge in G.edges():
        x0, y0, z0 = pos_3d[edge[0]]
        x1, y1, z1 = pos_3d[edge[1]]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
        edge_z.extend([z0, z1, None])

    edge_trace = go.Scatter3d(x=edge_x, y=edge_y, z=edge_z, mode='lines', 
                              line=dict(color='#203040', width=1), hoverinfo='none')

    node_x, node_y, node_z, node_colors, node_texts = [], [], [], [], []
    for node in G.nodes():
        x, y, z = pos_3d[node]
        node_x.append(x)
        node_y.append(y)
        node_z.append(z)
        is_species = G.nodes[node]['node_type'] == 'species'
        # Cyan dla cząsteczek, Ciemny niebieski/szary dla reakcji
        node_colors.append('#00ffcc' if is_species else '#ff0055')
        node_texts.append(f"Węzeł: {node} <br>Typ: {'Species' if is_species else 'Reaction'}")

    node_trace = go.Scatter3d(x=node_x, y=node_y, z=node_z, mode='markers', hoverinfo='text', text=node_texts,
                              marker=dict(size=4, color=node_colors, opacity=0.8))

    fig3d = go.Figure(data=[edge_trace, node_trace])
    fig3d.update_layout(
        scene=dict(xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False),
                   bgcolor="#050505"),
        margin=dict(l=0, r=0, b=0, t=0), paper_bgcolor="#050505", height=500
    )
    st.plotly_chart(fig3d, use_container_width=True)

with c2:
    st.markdown("### 🚨 TERMODYNAMIKA")
    # --- GAUGE CHART ---
    fig_gauge = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = anomaly_score,
        title = {'text': "WSPÓŁCZYNNIK ANOMALII (%)", 'font': {'color': "#00ffcc"}},
        gauge = {
            'axis': {'range': [0, 200], 'tickcolor': "#00ffcc"},
            'bar': {'color': "#ff0055" if anomaly_score > 50 else "#00ffcc"},
            'bgcolor': "#050505",
            'steps': [
                {'range': [0, 50], 'color': "#112233"},
                {'range': [50, 200], 'color': "#330011"}
            ],
            'threshold': {'line': {'color': "red", 'width': 4}, 'thickness': 0.75, 'value': 50}
        },
        number = {'font': {'color': "#ff0055" if anomaly_score > 50 else "#00ffcc"}}
    ))
    fig_gauge.update_layout(paper_bgcolor="#050505", font={'color': "#00ffcc"}, height=300, margin=dict(l=20, r=20, b=20, t=50))
    st.plotly_chart(fig_gauge, use_container_width=True)
    
    if anomaly_score > 50:
        st.error("⚠️ STATUS KRYTYCZNY: WYKRYTO SHADOW BIOSPHERE")
    else:
        st.success("✅ STATUS: RÓWNOWAGA ABIOTYCZNA (MARTWA NATURA)")

# --- WYKRES WIDMA (SPECTRUM) ---
st.markdown("### 📊 DEWIACJA SYGNAŁU (ABIOTIC vs CURRENT)")
x_vals = np.linspace(0, 10, 100)
# Symulacja widma na podstawie błędu
y_base = np.sin(x_vals) + np.random.normal(0, 0.1, 100)
y_current = y_base + (np.exp(-(x_vals-5)**2) * (anomaly_score/20))

fig_line = go.Figure()
fig_line.add_trace(go.Scatter(x=x_vals, y=y_base, mode='lines', name='Baseline (Martwe Tło)', line=dict(color='#888', dash='dash')))
fig_line.add_trace(go.Scatter(x=x_vals, y=y_current, mode='lines', name='Detekcja (Sensor)', line=dict(color='#00ffcc' if anomaly_score < 50 else '#ff0055')))
fig_line.update_layout(paper_bgcolor="#050505", plot_bgcolor="#050505", font=dict(color="#00ffcc"), height=250, margin=dict(l=0, r=0, b=0, t=30))
st.plotly_chart(fig_line, use_container_width=True)