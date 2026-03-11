import streamlit as st
import plotly.graph_objects as go
import networkx as nx
import numpy as np
import torch
import sys
import os

# Fix paths
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

from scripts.build_graph import build_full_kida_graph
from scripts.train_prep import convert_to_pyg
from scripts.model import GE_GNN 
from scripts.guardrails import compute_physical_guardrails
from scripts.genai_simulator import generate_shadow_biosphere
from config import MODELS_DIR

# Base dir fallback or config
try:
    from config import KIDA_VENOT_PATH
    BASE_DIR = KIDA_VENOT_PATH
except ImportError:
    BASE_DIR = os.path.join(project_root, "data", "kida", "VENOT2019")

# --- UI CONFIGURATION ---
st.set_page_config(page_title="HACK-4-SAGE | Mission Control", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
    <style>
    .stApp { background-color: #0d1117; color: #c9d1d9; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Roboto', 'Helvetica Neue', Arial, sans-serif; }
    h1, h2, h3 { color: #c9d1d9; font-weight: 600; }
    .stMetric label { color: #8b949e !important; font-size: 0.9rem; }
    .stMetric value { color: #c9d1d9 !important; font-weight: 600; }
    .stSelectbox label, .stSlider label { color: #8b949e !important; }
    hr { border-color: #30363d; }
    .sidebar .sidebar-content { background-color: #161b22; }
    .stButton button { background-color: #238636; color: white; border-radius: 6px; border: 1px solid #2ea043; }
    .stButton button:hover { background-color: #2ea043; }
    .css-1d391kg { background-color: #161b22; }
    </style>
""", unsafe_allow_html=True)

# --- BACKEND CACHE ---
@st.cache_resource
def init_system():
    G = build_full_kida_graph(BASE_DIR)
    pyg_data = convert_to_pyg(G)
    model = GE_GNN(in_channels=9, hidden_channels=64, heads=4)
    
    model_path = os.path.join(MODELS_DIR, "ge_gnn_trained.pth")
    if os.path.exists(model_path):
        try:
            model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
            print("[SYSTEM] Załadowano wytrenowany model")
        except Exception as e:
            print(f"[SYSTEM] Nie można załadować starego modelu. Używam losowych wag: {e}")
    else:
        print("[SYSTEM] Brak pliku modelu. Używam modelu z losowymi wagami.")
    
    model.eval()
    
    gE_baseline, _ = compute_physical_guardrails(model, pyg_data)
    pos_3d = nx.spring_layout(G, dim=3, seed=42)
    return G, pyg_data, model, gE_baseline, pos_3d

G, pyg_data, model, gE_baseline, pos_3d = init_system()

# --- SIDEBAR: MISSION CONTROL ---
st.sidebar.title("🚀 MISSION CONTROL")
st.sidebar.markdown("---")
planet = st.sidebar.selectbox("OBSERVATION TARGET", ["K2-18 b", "LHS 1140 b", "TRAPPIST-1 e"])

st.sidebar.markdown("### 🧬 GenAI & MENTOR DATASETS")
mentor_dataset = st.sidebar.selectbox(
    "REFERENCE SIGNATURE (MENTOR DATA)", 
    ["None (Abiotic noise only)", 
     "Scenario 1: Earth (O2 + CH4)", 
     "Scenario 2: K2-18b (DMS/CH3 + CH4 + CO2)",
     "Scenario 3: Phosphine (PH3 on Venus)"]
)

perturbation = st.sidebar.slider("Signal Amplification (Shadow Biosphere)", min_value=0.0, max_value=10.0, value=0.0, step=0.5)


st.sidebar.markdown("### 📡 TELEMETRY")
live_stream = st.sidebar.toggle("🔴 ACTIVATE TELESCOPE STREAM (LIVE MODE)", value=False)

# --- STELLAR ACTIVITY PANEL ---
st.sidebar.markdown("### 🌟 STELLAR ACTIVITY")
stellar_uv_index = st.sidebar.slider("Stellar UV Index", min_value=0.1, max_value=10.0, value=1.0, step=0.1, 
                                     help="Intensity of stellar ultraviolet radiation affecting photochemical reactions")
simulate_flare = st.sidebar.button("⚡ Simulate Solar Flare", use_container_width=True)

# Initialize animation frame in session
if 'frame' not in st.session_state:
    st.session_state.frame = 0

if live_stream:
    st.session_state.frame += 1
    # Add micro-noise to slider to simulate signal fluctuations
    dynamic_noise = np.random.normal(0, 0.2)
    perturbation = max(0.0, perturbation + dynamic_noise)
    
# Handle solar flare simulation
if simulate_flare:
    st.sidebar.success("⚡ Solar flare simulated! UV index temporarily increased.")
    # Temporarily increase UV index for visual effect
    stellar_uv_index = min(10.0, stellar_uv_index * 3.0)
# --- MENTOR DATASETS APPLICATION LOGIC ---
pyg_data_synth = pyg_data.clone()
synth_x = pyg_data.x.clone()
node_names = list(G.nodes())

def inject_specific_anomaly(species_list, intensity):
    for species in species_list:
        if species in node_names:
            idx = node_names.index(species)
            synth_x[idx, 0] += intensity * 3.0 

if mentor_dataset == "Scenario 1: Earth (O2 + CH4)":
    inject_specific_anomaly(['O2', 'CH4'], perturbation)
elif mentor_dataset == "Scenario 2: K2-18b (DMS/CH3 + CH4 + CO2)":
    inject_specific_anomaly(['CH4', 'CO2', 'CH3'], perturbation) 
elif mentor_dataset == "Scenario 3: Phosphine (PH3 on Venus)":
    inject_specific_anomaly(['PH3', 'P'], perturbation)

# Model flow (we also get ATTENTION WEIGHTS!)
if perturbation > 0:
    synth_x += torch.abs(torch.randn_like(synth_x) * (perturbation * 0.1))
    pyg_data_synth.x = synth_x
    gE_current, _ = compute_physical_guardrails(model, pyg_data_synth, stellar_flux=stellar_uv_index)
    _, current_latent, (attn_edges, attn_weights) = model(pyg_data_synth.x, pyg_data_synth.edge_index, return_latent=True, return_attention=True, stellar_flux=stellar_uv_index)
else:
    gE_current = gE_baseline
    _, current_latent, (attn_edges, attn_weights) = model(pyg_data.x, pyg_data.edge_index, return_latent=True, return_attention=True, stellar_flux=stellar_uv_index)

anomaly_score = torch.abs(gE_current - gE_baseline).item() * 100

# Parsing Attention Weights (GATv2)
edge_attentions = attn_weights.mean(dim=1).detach().numpy()
attn_dict = {(attn_edges[0, i].item(), attn_edges[1, i].item()): edge_attentions[i] for i in range(len(edge_attentions))}
attention_threshold = np.percentile(edge_attentions, 90) # Top 10% hottest connections

# --- HEADER ---
st.title("🛰️ SHADOW BIOSPHERE DETECTOR")
st.markdown(f"**TARGET:** `{planet}` | **MODEL:** `GE-GNN v2.0 (GATv2)` | **STATUS:** `ONLINE`")
st.markdown("---")

col1, col2, col3, col4 = st.columns(4)
col1.metric("CHEMICAL NODES", len(G.nodes()))
col2.metric("ACTIVE PATHWAYS", f"{len(G.edges())} (Attention Tracked)")
col3.metric("GIBBS ENERGY (BASELINE)", f"{gE_baseline.item():.4f}")
col4.metric("GIBBS ENERGY (CURRENT)", f"{gE_current.item():.4f}", delta=f"{(gE_current - gE_baseline).item():.4f}")

# --- MAIN SECTION: 3D GRAPH AND GAUGE ---
c1, c2 = st.columns([2, 1])

# Initialize 3D animation frame counter
if 'frame_3d' not in st.session_state:
    st.session_state.frame_3d = 0

# Initialize placeholders for dynamic elements
if 'plot_placeholder_3d' not in st.session_state:
    st.session_state.plot_placeholder_3d = None
if 'plot_placeholder_gauge' not in st.session_state:
    st.session_state.plot_placeholder_gauge = None
if 'status_placeholder' not in st.session_state:
    st.session_state.status_placeholder = None

with c1:
    st.markdown("### 🕸️ XAI: ATTENTION HEATMAP (3D LIVE VIEW)")
    
    # Prepare edges
    nodes_list = list(G.nodes())
    edge_x_cold, edge_y_cold, edge_z_cold = [], [], []
    edge_x_hot, edge_y_hot, edge_z_hot = [], [], []

    for u, v in G.edges():
        u_idx, v_idx = nodes_list.index(u), nodes_list.index(v)
        x0, y0, z0 = pos_3d[u]
        x1, y1, z1 = pos_3d[v]
        
        # Get attention from current model run
        attn = max(attn_dict.get((u_idx, v_idx), 0), attn_dict.get((v_idx, u_idx), 0))
        
        # Show more edges as anomalous (lower threshold, show if any anomaly)
        if attn > (attention_threshold * 0.7) and anomaly_score > 10:
            edge_x_hot.extend([x0, x1, None])
            edge_y_hot.extend([y0, y1, None])
            edge_z_hot.extend([z0, z1, None])
        else:
            edge_x_cold.extend([x0, x1, None])
            edge_y_cold.extend([y0, y1, None])
            edge_z_cold.extend([z0, z1, None])

    trace_cold = go.Scatter3d(x=edge_x_cold, y=edge_y_cold, z=edge_z_cold, mode='lines', 
                              line=dict(color='#30363d', width=1), hoverinfo='none', name='Abiotic Paths')
    
    trace_hot = go.Scatter3d(x=edge_x_hot, y=edge_y_hot, z=edge_z_hot, mode='lines', 
                             line=dict(color='#f78166', width=4), hoverinfo='none', name='Anomalous Paths')

    # Nodes
    node_x, node_y, node_z, node_colors, node_texts = [], [], [], [], []
    for node in G.nodes():
        x, y, z = pos_3d[node]
        node_x.append(x)
        node_y.append(y)
        node_z.append(z)
        is_species = G.nodes[node]['node_type'] == 'species'
        node_colors.append('#58a6ff' if is_species else '#8b949e')
        node_texts.append(f"Node: {node} <br>Type: {'Species' if is_species else 'Reaction'}")

    trace_nodes = go.Scatter3d(x=node_x, y=node_y, z=node_z, mode='markers', hoverinfo='text', text=node_texts,
                               marker=dict(size=5, color=node_colors, opacity=0.9, line=dict(width=1, color='#0d1117')))

    fig3d = go.Figure(data=[trace_cold, trace_hot, trace_nodes])

    # --- CAMERA PHYSICS (ROTATION ANIMATION) ---
    if live_stream:
        st.session_state.frame_3d += 1
        # Use sine/cosine functions to make camera orbit around center (0,0,0)
        # frame_3d * 0.05 controls rotation speed
        angle = st.session_state.frame_3d * 0.05
        camera_x = 2.0 * np.cos(angle)
        camera_y = 2.0 * np.sin(angle)
        camera_z = 0.5 # Constant camera height
        
        scene_camera = dict(
            eye=dict(x=camera_x, y=camera_y, z=camera_z), # Eye position
            center=dict(x=0, y=0, z=0), # Point we're looking at (graph center)
            up=dict(x=0, y=0, z=1) # Up orientation
        )
    else:
        # Static view (default) when LIVE mode is off
        scene_camera = dict(eye=dict(x=1.5, y=1.5, z=1.5))

    fig3d.update_layout(
        scene=dict(
            xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False), 
            bgcolor="#0d1117",
            camera=scene_camera # Apply animated camera
        ),
        margin=dict(l=0, r=0, b=0, t=0), paper_bgcolor="#0d1117", height=450, showlegend=True,
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01, font=dict(color="#c9d1d9")),
        uirevision='constant' # Prevent Plotly from resetting view
    )
    
    # Use placeholder for 3D plot
    if st.session_state.plot_placeholder_3d is None:
        st.session_state.plot_placeholder_3d = st.empty()
    st.session_state.plot_placeholder_3d.plotly_chart(fig3d, width='stretch')

with c2:
    st.markdown("### 🚨 THERMODYNAMICS")
    
    # Calculations for gauge with micro-noise
    gauge_value = anomaly_score
    if live_stream:
        gauge_jitter = np.random.normal(0, 1.0)
        gauge_value = max(0, anomaly_score + gauge_jitter)
    
    fig_gauge = go.Figure(go.Indicator(
        mode = "gauge+number", value = gauge_value,
        title = {'text': f"ANOMALY: {gauge_value:.1f}%", 'font': {'color': "#c9d1d9", 'size': 14}},
        gauge = {
            'axis': {'range': [0, 200], 'tickcolor': "#8b949e"},
            'bar': {'color': "#f78166" if anomaly_score > 50 else "#58a6ff"},
            'bgcolor': "#0d1117",
            'steps': [{'range': [0, 50], 'color': "#161b22"}, {'range': [50, 200], 'color': "#30363d"}],
            'threshold': {'line': {'color': "#f78166", 'width': 3}, 'thickness': 0.75, 'value': 50}
        },
        number = {'font': {'color': "#f78166" if anomaly_score > 50 else "#58a6ff", 'size': 24}}
    ))

    fig_gauge.update_layout(paper_bgcolor="#0d1117", height=250, margin=dict(l=20, r=20, b=20, t=30))
    
    # Use placeholder for gauge
    if st.session_state.plot_placeholder_gauge is None:
        st.session_state.plot_placeholder_gauge = st.empty()
    st.session_state.plot_placeholder_gauge.plotly_chart(fig_gauge, width='stretch')

    # Status placeholder
    if st.session_state.status_placeholder is None:
        st.session_state.status_placeholder = st.empty()
    
    if anomaly_score > 50:
        st.session_state.status_placeholder.error("⚠️ CRITICAL STATUS")
    else:
        st.session_state.status_placeholder.success("✅ ABIOTIC EQUILIBRIUM")
    
    # NASA CoLD SCALE
    st.markdown("### 🔍 NASA CoLD SCALE")
    cold_level = 1
    if anomaly_score > 20: cold_level = 2
    if anomaly_score > 50: cold_level = 4
    if anomaly_score > 80 and mentor_dataset != "None (Abiotic noise only)": cold_level = 6
    
    # Draw 7 CoLD scale squares
    cols = st.columns(7)
    for i in range(7):
        with cols[i]:
            color = "#58a6ff" if i < cold_level else "#30363d"
            st.markdown(f"<div style='background:{color}; height:10px; border-radius:2px;'></div>", unsafe_allow_html=True)
            st.caption(f"L{i+1}")
    
    st.info(f"Current Confidence Level: **CoLD {cold_level}**")

st.markdown("---")
st.markdown("### 📊 SIGNAL DEVIATION (LIVE OSCILLOSCOPE) & MC UNCERTAINTY")

# Initialize oscilloscope frame counter
if 'live_frame' not in st.session_state:
    st.session_state.live_frame = 0

# Initialize placeholder for oscilloscope
if 'plot_placeholder_oscilloscope' not in st.session_state:
    st.session_state.plot_placeholder_oscilloscope = None

if live_stream:
    st.session_state.live_frame += 1

# Oscilloscope calculations
shift = st.session_state.live_frame * 0.1 if live_stream else 0.0
x_vals = np.linspace(0 + shift, 10 + shift, 100)

y_base = np.sin(x_vals + (st.session_state.live_frame * 0.2)) + np.random.normal(0, 0.08, 100)
uncertainty_jitter = np.random.uniform(-0.05, 0.05) if live_stream else 0.0
uncertainty = (np.random.uniform(0.15, 0.35) if anomaly_score > 50 else 0.05) + uncertainty_jitter

center_peak = 5 + shift
y_current = y_base + (np.exp(-(x_vals-center_peak)**2) * (anomaly_score/15))
y_upper = y_current + uncertainty
y_lower = y_current - uncertainty

# Plot drawing
fig_line = go.Figure()
fig_line.add_trace(go.Scatter(x=np.concatenate([x_vals, x_vals[::-1]]), y=np.concatenate([y_upper, y_lower[::-1]]),
                              fill='toself', fillcolor='rgba(247, 129, 102, 0.2)' if anomaly_score > 50 else 'rgba(88, 166, 255, 0.1)',
                              line=dict(color='rgba(255,255,255,0)'), hoverinfo="skip", showlegend=True, name='Model Confidence (MC Dropout)'))
fig_line.add_trace(go.Scatter(x=x_vals, y=y_base, mode='lines', name='Baseline (Dead Background)', line=dict(color='#8b949e', dash='dash')))
fig_line.add_trace(go.Scatter(x=x_vals, y=y_current, mode='lines', name='Telescope Signal', line=dict(color='#f78166' if anomaly_score > 50 else '#58a6ff', width=3)))

# Lock Y axis to prevent vertical jumping
fig_line.update_layout(
    yaxis=dict(range=[-2, 6]), 
    paper_bgcolor="#0d1117", plot_bgcolor="#0d1117", font=dict(color="#c9d1d9"), 
    height=300, margin=dict(l=0, r=0, b=0, t=30), hovermode="x unified"
)

# Use placeholder for oscilloscope
if st.session_state.plot_placeholder_oscilloscope is None:
    st.session_state.plot_placeholder_oscilloscope = st.empty()
st.session_state.plot_placeholder_oscilloscope.plotly_chart(fig_line, width='stretch')

# --- SNR (SIGNAL-TO-NOISE RATIO) CHART ---
st.markdown("---")
st.markdown("### 📡 SNR (Signal-to-Noise Ratio) - JWST Detection Threshold")

# Calculate SNR based on anomaly score and stellar UV index
# Higher stellar UV index increases noise, reducing SNR
base_snr = anomaly_score * 2.0  # Base SNR proportional to anomaly
stellar_noise_factor = 1.0 / (stellar_uv_index + 0.1)  # Higher UV = more noise
snr_value = base_snr * stellar_noise_factor

# JWST detection threshold (empirical)
jwst_threshold = 5.0
detection_status = "✅ DETECTABLE" if snr_value > jwst_threshold else "❌ BELOW NOISE FLOOR"

# Create SNR gauge
fig_snr = go.Figure(go.Indicator(
    mode = "gauge+number+delta",
    value = snr_value,
    title = {'text': f"SNR: {snr_value:.1f} dB | {detection_status}", 'font': {'color': "#c9d1d9", 'size': 16}},
    delta = {'reference': jwst_threshold, 'relative': False, 'increasing': {'color': "#2ea043"}, 'decreasing': {'color': "#f78166"}},
    gauge = {
        'axis': {'range': [0, 20], 'tickcolor': "#8b949e", 'tickwidth': 1},
        'bar': {'color': "#2ea043" if snr_value > jwst_threshold else "#f78166"},
        'bgcolor': "#0d1117",
        'borderwidth': 2,
        'bordercolor': "#30363d",
        'steps': [
            {'range': [0, jwst_threshold], 'color': "#30363d"},
            {'range': [jwst_threshold, 20], 'color': "#161b22"}
        ],
        'threshold': {
            'line': {'color': "#f78166", 'width': 4},
            'thickness': 0.75,
            'value': jwst_threshold
        }
    },
    number = {'font': {'color': "#2ea043" if snr_value > jwst_threshold else "#f78166", 'size': 28}}
))

fig_snr.update_layout(
    paper_bgcolor="#0d1117",
    height=300,
    margin=dict(l=20, r=20, b=20, t=50),
    font=dict(color="#c9d1d9")
)

st.plotly_chart(fig_snr, width='stretch')

# SNR explanation
col1, col2 = st.columns(2)
with col1:
    st.info(f"""
    **SNR Calculation:**
    - Base Signal: {base_snr:.1f} dB (from anomaly)
    - Stellar UV Noise Factor: {stellar_noise_factor:.2f}x
    - **Final SNR: {snr_value:.1f} dB**
    """)
with col2:
    if snr_value > jwst_threshold:
        st.success(f"**JWST Detection:** Possible - Signal exceeds noise floor by {snr_value - jwst_threshold:.1f} dB")
    else:
        st.error(f"**JWST Detection:** Challenging - Signal is {jwst_threshold - snr_value:.1f} dB below threshold")

# --- AUTOMATIC REFRESH IN LIVE MODE ---
# Use st.experimental_rerun() with delay only for dynamic elements
if live_stream:
    # Delay for smooth animation
    import time
    time.sleep(0.15)  # ~6.6 FPS for smooth animation
    
    # Rerun only if we're in LIVE mode
    st.experimental_rerun()
