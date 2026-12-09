# ============================================================
# STEP 5 (v4): Live Demo Dashboard
#   - 3 views: Known attacks | Unseen (zero-day) attacks | All categories (attack names)
#   - shows attack category name + whether it was SEEN or UNSEEN in training
#   - "How it works" tab: model, training data, how unseen attacks are detected
#   - "Datasets" tab: unseen-attack dataset + training sample (preview + download)
#
# HOW TO RUN (on your laptop, in this project folder):
#   streamlit run app.py
#
# Needed files in the folder:
#   best_gnn_model.pt, known_graph_data.pt, zero_day_graph_data.pt       (from Step 3)
#   + everything from step7_outputs.zip (meta.json, *.npy, *.csv, all_graph_data.pt)
# ============================================================

import os
import json
import copy
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from torch_geometric.explain import Explainer, GNNExplainer
from torch_geometric.explain.algorithm.utils import clear_masks
from torch_geometric.utils import k_hop_subgraph
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from datetime import datetime

st.set_page_config(page_title="GNN-IDS | Zero-Day Attack Detector", layout="wide", page_icon="🛡️")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

FEATURE_COLS = ['L4_SRC_PORT', 'L4_DST_PORT', 'PROTOCOL', 'L7_PROTO', 'IN_BYTES', 'IN_PKTS',
                 'OUT_BYTES', 'OUT_PKTS', 'TCP_FLAGS', 'CLIENT_TCP_FLAGS', 'SERVER_TCP_FLAGS',
                 'FLOW_DURATION_MILLISECONDS', 'DURATION_IN', 'DURATION_OUT', 'MIN_TTL', 'MAX_TTL',
                 'LONGEST_FLOW_PKT', 'SHORTEST_FLOW_PKT', 'MIN_IP_PKT_LEN', 'MAX_IP_PKT_LEN',
                 'SRC_TO_DST_SECOND_BYTES', 'DST_TO_SRC_SECOND_BYTES', 'RETRANSMITTED_IN_BYTES',
                 'RETRANSMITTED_IN_PKTS', 'RETRANSMITTED_OUT_BYTES', 'RETRANSMITTED_OUT_PKTS',
                 'SRC_TO_DST_AVG_THROUGHPUT', 'DST_TO_SRC_AVG_THROUGHPUT', 'NUM_PKTS_UP_TO_128_BYTES',
                 'NUM_PKTS_128_TO_256_BYTES', 'NUM_PKTS_256_TO_512_BYTES', 'NUM_PKTS_512_TO_1024_BYTES',
                 'NUM_PKTS_1024_TO_1514_BYTES', 'TCP_WIN_MAX_IN', 'TCP_WIN_MAX_OUT', 'ICMP_TYPE',
                 'ICMP_IPV4_TYPE', 'DNS_QUERY_ID', 'DNS_QUERY_TYPE', 'DNS_TTL_ANSWER', 'FTP_COMMAND_RET_CODE']


# ============================================================
# DARK THEME CSS
# ============================================================
st.markdown("""
<style>
    .stApp { background-color: #0e1117; }
    .metric-card {
        background: linear-gradient(145deg, #1a1f2b, #161a24);
        border: 1px solid #2a2f3d;
        border-radius: 12px;
        padding: 18px 20px;
        text-align: left;
    }
    .metric-label { color: #8b92a8; font-size: 13px; font-weight: 500; margin-bottom: 6px; }
    .metric-value { font-size: 28px; font-weight: 700; }
    .metric-green { color: #2ecc71; }
    .metric-red { color: #e74c3c; }
    .metric-orange { color: #f39c12; }
    .metric-blue { color: #3498db; }
    .section-header {
        font-size: 20px; font-weight: 700; color: #e8eaf0;
        margin-top: 10px; margin-bottom: 10px;
    }
    .info-strip {
        background: #151a26; border: 1px solid #2a2f3d; border-left: 4px solid #3498db;
        border-radius: 8px; padding: 10px 16px; color: #c9cedc; font-size: 14px; margin-bottom: 14px;
    }
    div[data-testid="stSidebar"] { background-color: #12151d; }
    [data-testid="stHeaderActionElements"] { display: none !important; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# MODEL DEFINITION
# ============================================================
class GraphSAGE(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels)
        self.classifier = nn.Linear(hidden_channels, out_channels)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        out = self.classifier(x)
        return out


def _exists(name):
    return os.path.exists(name)


@st.cache_resource
def load_everything():
    """Loads the model, the graphs and (if Step 7 was run) the category information."""
    model = GraphSAGE(in_channels=41, hidden_channels=64, out_channels=2).to(device)
    model.load_state_dict(torch.load('best_gnn_model.pt', map_location=device, weights_only=True))
    model.eval()

    graphs = {
        "known": torch.load('known_graph_data.pt', map_location=device, weights_only=False),
        "zeroday": torch.load('zero_day_graph_data.pt', map_location=device, weights_only=False),
    }
    cats, extra = {}, {"source_all": None, "centroids": None, "meta": None}

    if _exists('known_graph_cats.npy'):
        cats["known"] = np.load('known_graph_cats.npy', allow_pickle=False)
    if _exists('zero_day_graph_cats.npy'):
        cats["zeroday"] = np.load('zero_day_graph_cats.npy', allow_pickle=False)
    if _exists('all_graph_data.pt') and _exists('all_graph_cats.npy'):
        graphs["all"] = torch.load('all_graph_data.pt', map_location=device, weights_only=False)
        cats["all"] = np.load('all_graph_cats.npy', allow_pickle=False)
        if _exists('all_graph_source.npy'):
            extra["source_all"] = np.load('all_graph_source.npy', allow_pickle=False)
    if _exists('family_centroids.npy'):
        extra["centroids"] = np.load('family_centroids.npy', allow_pickle=False)
    if _exists('meta.json'):
        with open('meta.json', encoding='utf-8') as f:
            extra["meta"] = json.load(f)
    return model, graphs, cats, extra


@st.cache_data
def compute_full_metrics(_model, _graph, graph_name):
    clear_masks(_model)          # an interrupted GNNExplainer run can leave a mask on the shared model
    _model.eval()
    with torch.no_grad():
        out = _model(_graph.x, _graph.edge_index)
        probs = F.softmax(out, dim=1).cpu().numpy()
        preds = out.argmax(dim=1).cpu().numpy()
    true = _graph.y.cpu().numpy()

    acc = accuracy_score(true, preds)
    prec = precision_score(true, preds, zero_division=0)
    rec = recall_score(true, preds, zero_division=0)
    f1 = f1_score(true, preds, zero_division=0)

    return {
        "preds": preds, "probs": probs, "true": true,
        "accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
        "n_attack": int((preds == 1).sum()), "n_benign": int((preds == 0).sum()),
        "n_nodes": _graph.num_nodes, "n_edges": _graph.edge_index.shape[1],
    }


@st.cache_data(show_spinner=False)
def compute_novelty(_model, _graph, graph_name, _centroids):
    """Distance of every flow's 64-d GNN embedding to the nearest KNOWN attack family."""
    clear_masks(_model)
    _model.eval()
    with torch.no_grad():
        h = F.relu(_model.conv1(_graph.x, _graph.edge_index))
        h = F.relu(_model.conv2(h, _graph.edge_index)).cpu().numpy()
    d = np.linalg.norm(h[:, None, :] - _centroids[None, :, :], axis=2)
    return d.min(axis=1), d.argmin(axis=1)


# --- GRAPH HELPERS START ---
def build_adjacency(edge_index_np, n_nodes):
    adj = [[] for _ in range(n_nodes)]
    for s_, t_ in zip(edge_index_np[0].tolist(), edge_index_np[1].tolist()):
        adj[s_].append(t_)
    return [sorted(set(a)) for a in adj]


def pick_subgraph(adj, preds, focus_node=None, seed=1, per_class_seeds=2, per_seed=14, extra_pool=None):
    """Pick a few CONNECTED neighbourhoods (ego-networks) so edges are actually visible.
    (A random sample of nodes from a big graph almost never contains edges.)"""
    rng = np.random.default_rng(seed)
    seeds = []
    if focus_node is not None:
        seeds.append(int(focus_node))
    pools = [np.where(preds == 1)[0], np.where(preds == 0)[0]]
    if extra_pool is not None and len(extra_pool) > 0:
        pools.append(np.asarray(extra_pool))          # e.g. flows of unseen categories
    for pool in pools:
        if len(pool) > 0:
            k = min(per_class_seeds, len(pool))
            seeds.extend(rng.choice(pool, size=k, replace=False).tolist())

    selected = set()
    for sd in seeds:
        selected.add(sd)
        nbrs = adj[sd]
        if nbrs:
            take = min(per_seed, len(nbrs))
            selected.update(rng.choice(nbrs, size=take, replace=False).tolist())

    edges = set()
    for u in selected:
        for v in adj[u]:
            if v in selected and u != v:
                edges.add((min(u, v), max(u, v)))
    return sorted(selected), sorted(edges), seeds


def draw_subgraph(ax, nodes, edges, preds, focus_node=None, unseen_mask=None):
    G_ = nx.Graph()
    G_.add_nodes_from(nodes)
    G_.add_edges_from(edges)
    pos_ = nx.spring_layout(G_, seed=42, k=0.35, iterations=80)
    colors_ = ['#e74c3c' if preds[n] == 1 else '#2ecc71' for n in G_.nodes()]
    nx.draw_networkx_edges(G_, pos_, ax=ax, edge_color='#8a94ad', width=1.3, alpha=0.9)
    nx.draw_networkx_nodes(G_, pos_, ax=ax, node_color=colors_, node_size=130, alpha=0.95)
    if unseen_mask is not None:
        un_nodes = [n for n in G_.nodes() if unseen_mask[n]]
        if un_nodes:   # orange ring = this flow belongs to an UNSEEN attack category
            nx.draw_networkx_nodes(G_, pos_, ax=ax, nodelist=un_nodes,
                                   node_color=[('#e74c3c' if preds[n] == 1 else '#2ecc71') for n in un_nodes],
                                   node_size=200, edgecolors='#f39c12', linewidths=2.5)
    if focus_node is not None and focus_node in G_:
        c_ = '#e74c3c' if preds[focus_node] == 1 else '#2ecc71'
        nx.draw_networkx_nodes(G_, pos_, ax=ax, nodelist=[focus_node], node_color=c_,
                               node_size=460, edgecolors='white', linewidths=2.5)
    ax.axis('off')
# --- GRAPH HELPERS END ---


@st.cache_data(show_spinner=False)
def cached_adjacency(_graph, graph_name):
    return build_adjacency(_graph.edge_index.cpu().numpy(), _graph.num_nodes)


@st.cache_data(show_spinner=False)
def explain_flow(_model, _graph, graph_name, node_idx, runs=5):
    """GNNExplainer for ONE flow.
    - Works on a COPY of the model, so the shared cached model is never left in 'explain mode'
      (that was the cause of the AssertionError when switching views).
    - Works on the 2-hop neighbourhood of the flow. A 2-layer GNN gives exactly the same prediction
      there as on the full graph, but the explainer runs ~100x faster (seconds, not minutes).
    - Averages `runs` explainer runs with fixed seeds, so the same click always gives the same answer."""
    subset, sub_ei, mapping, _ = k_hop_subgraph(int(node_idx), 2, _graph.edge_index,
                                                relabel_nodes=True, num_nodes=_graph.num_nodes)
    centre = int(mapping.item())
    sub_x = _graph.x[subset]
    masks = []
    for r in range(runs):
        m = copy.deepcopy(_model).eval()
        clear_masks(m)
        torch.manual_seed(1000 * int(node_idx) + r)
        explainer = Explainer(
            model=m,
            algorithm=GNNExplainer(epochs=100),
            explanation_type='model',
            node_mask_type='attributes',
            edge_mask_type='object',
            model_config=dict(mode='multiclass_classification', task_level='node', return_type='raw'),
        )
        try:
            explanation = explainer(sub_x, sub_ei, index=centre)
            masks.append(explanation.node_mask[centre].detach().cpu().numpy())
        finally:
            clear_masks(m)
    return np.mean(masks, axis=0), int(len(subset)), int(sub_ei.size(1))


@st.cache_data(show_spinner=False)
def load_csv(path):
    return pd.read_csv(path)


model, graphs, cats_all_views, extra = load_everything()
clear_masks(model)   # safety: remove any leftover explainer mask on the shared model
meta = extra["meta"]
centroids = extra["centroids"]
UNSEEN_CATS = set(meta["unseen_categories"]) if meta else {"Worms", "Backdoor"}
FAMILIES = meta["known_attack_families"] if meta else []
TAU = meta["novelty_threshold"] if meta else None


def status_of(cat):
    if cat == "Benign":
        return "Benign traffic"
    return "UNSEEN (zero-day)" if cat in UNSEEN_CATS else "Known (seen in training)"


# ---- Session state for alert history ----
if "history" not in st.session_state:
    st.session_state.history = []  # list of dicts


def log_to_history(graph_label, node_idx, pred_label, confidence, true_label, category="-", status="-"):
    st.session_state.history.insert(0, {
        "Time": datetime.now().strftime("%H:%M:%S"),
        "Graph": graph_label,
        "Node": int(node_idx),
        "Category (dataset label)": category,
        "Status": status,
        "Prediction": "Attack" if pred_label == 1 else "Benign",
        "Confidence": f"{confidence:.2f}%",
        "Ground Truth": "Attack" if true_label == 1 else "Benign",
        "Match": "✅" if pred_label == true_label else "❌",
    })
    st.session_state.history = st.session_state.history[:100]  # cap history size


# ============================================================
# SIDEBAR
# ============================================================
VIEWS = {
    "Known attacks (seen in training)": "known",
    "Unseen attacks (zero-day: Worms + Backdoor)": "zeroday",
    "All attack categories (known + unseen, with names)": "all",
}
available_views = {k: v for k, v in VIEWS.items() if v in graphs}

with st.sidebar:
    st.markdown("## 🛡️ GNN-IDS")
    st.markdown("**Explainable Zero-Day Attack Detector**")
    st.markdown("---")

    st.markdown("**Dataset**")
    st.code("NF-UNSW-NB15-v2 (NetFlow)", language=None)
    st.markdown("**Model**")
    st.code("GraphSAGE (2-layer GNN)", language=None)
    st.markdown("---")

    graph_choice = st.radio("Select view", list(available_views.keys()))
    graph_key = available_views[graph_choice]
    active_graph = graphs[graph_key]
    graph_label = {"known": "Known Attacks", "zeroday": "Zero-Day (Unseen)", "all": "All Categories"}[graph_key]
    if "all" not in graphs:
        st.caption("⚠️ The 'All categories' view appears after you run Step 7 and copy its files here.")

    st.markdown("---")
    st.markdown("**🔬 Detailed Flow Inspection**")
    node_idx = st.number_input(
        "Network Flow (Node Index)",
        min_value=0, max_value=active_graph.num_nodes - 1, value=0, step=1
    )
    analyze_btn = st.button("🔍 Analyze This Flow (with XAI)", width="stretch")

    st.markdown("---")
    st.markdown("**⚡ Live Traffic Simulation**")
    simulate_btn = st.button("▶️ Simulate Next Flow", width="stretch")

    st.markdown("---")
    st.markdown("**📦 Batch Analysis**")
    batch_n = st.slider("Number of flows to scan", 5, 50, 15)
    batch_btn = st.button("⚙️ Run Batch Scan", width="stretch")

    if st.session_state.history:
        st.markdown("---")
        if st.button("🗑️ Clear History", width="stretch"):
            st.session_state.history = []
            st.rerun()


# ============================================================
# COMMON DATA FOR THE ACTIVE VIEW
# ============================================================
metrics = compute_full_metrics(model, active_graph, graph_key)
cats = cats_all_views.get(graph_key)                      # attack names per node (or None)
unseen_mask = np.array([c in UNSEEN_CATS for c in cats]) if cats is not None else None
if centroids is not None and TAU is not None:
    nov_dist, nov_idx = compute_novelty(model, active_graph, graph_key, centroids)
else:
    nov_dist, nov_idx = None, None


def cat_of(n):
    return str(cats[n]) if cats is not None else "-"


def stat_of(n):
    return status_of(cat_of(n)) if cats is not None else "-"


def category_table():
    rows = []
    for c in sorted(set(cats.tolist()), key=lambda s: (s != "Benign", s)):
        m = cats == c
        det = m & (metrics["preds"] == 1)
        row = {"Category": c, "Status": status_of(c), "Flows": int(m.sum()),
               "Predicted Attack %": round(100 * float((metrics["preds"][m] == 1).mean()), 2),
               "Avg P(attack)": round(float(metrics["probs"][m][:, 1].mean()), 3)}
        if nov_dist is not None:
            row["Looks new (novel) % of detected"] = round(100 * float((nov_dist[det] > TAU).mean()), 1) if det.sum() else None
        rows.append(row)
    return pd.DataFrame(rows)


# ============================================================
# TABS
# ============================================================
tab_dash, tab_how, tab_data = st.tabs(["📊 Detection Dashboard", "🧠 How it works (model, data, unseen attacks)", "🗂️ Datasets"])

# ------------------------------------------------------------
# TAB 1: DASHBOARD
# ------------------------------------------------------------
with tab_dash:
    st.markdown(f"""
    <div style="margin-bottom:12px;">
        <h1 style="margin-bottom:0; color:#e8eaf0;">Explainable GNN for Zero-Day Attack Detection</h1>
        <p style="color:#8b92a8; margin-top:4px;">Currently viewing: <b style="color:#3498db;">{graph_label}</b></p>
    </div>
    """, unsafe_allow_html=True)

    if meta:
        trained_on = ", ".join(f"{k} ({v:,})" for k, v in meta["training_data"].items())
        st.markdown(f"""<div class="info-strip">
        <b>Model:</b> GraphSAGE (binary: Benign vs Attack) &nbsp;|&nbsp;
        <b>Trained on:</b> {trained_on} &nbsp;|&nbsp;
        <b>Never seen in training (unseen):</b> {", ".join(meta["unseen_categories"])}
        </div>""", unsafe_allow_html=True)

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.markdown(f"""<div class="metric-card"><div class="metric-label">Accuracy</div>
        <div class="metric-value metric-green">{metrics['accuracy']*100:.2f}%</div></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="metric-card"><div class="metric-label">Precision</div>
        <div class="metric-value metric-blue">{metrics['precision']*100:.2f}%</div></div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class="metric-card"><div class="metric-label">Recall</div>
        <div class="metric-value metric-blue">{metrics['recall']*100:.2f}%</div></div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""<div class="metric-card"><div class="metric-label">F1-Score</div>
        <div class="metric-value metric-blue">{metrics['f1']*100:.2f}%</div></div>""", unsafe_allow_html=True)
    with c5:
        st.markdown(f"""<div class="metric-card"><div class="metric-label">Detected Attacks</div>
        <div class="metric-value metric-red">{metrics['n_attack']}</div></div>""", unsafe_allow_html=True)

    if graph_key == "known":
        st.caption(f"ℹ️ Cards show the model's score over all {metrics['n_nodes']:,} sampled flows (this includes flows used in training). "
                   "Score on the held-out test split from training: Accuracy 99.72% · F1 99.84%.")
    elif graph_key == "zeroday":
        half = metrics['n_nodes'] // 2
        st.caption(f"ℹ️ Zero-day set: {half:,} attack flows from Worms + Backdoor (never seen in training) plus {half:,} benign flows. "
                   "Benign traffic is part of training too; only these attack types are unseen.")
    else:
        if meta and meta.get("split_verified"):
            st.caption("ℹ️ Mixed graph: held-out TEST flows of the known categories (never used to train the model) "
                       "together with the unseen-set flows (Worms + Backdoor + benign). Both kinds are in ONE graph, "
                       "so you can compare known and unseen attack names side by side.")
        else:
            st.caption("ℹ️ Mixed graph of known-category flows and unseen-set flows. The known flows may include flows "
                       "from the training sample, so scores for known categories can look better than on a pure test set.")

    st.markdown("<br>", unsafe_allow_html=True)

    # ---- Category-wise analysis ----
    if cats is not None:
        st.markdown('<div class="section-header">🏷️ Attack Categories (names) in this view</div>', unsafe_allow_html=True)
        cat_df = category_table()
        t1, t2 = st.columns([1.5, 1])
        with t1:
            st.dataframe(cat_df, width="stretch", hide_index=True)
            st.caption("**Predicted Attack %** = share of flows of that category the model calls Attack "
                       "(for Benign this is the false-alarm rate). The category NAME comes from the dataset label; "
                       "the model itself only decides Attack vs Benign.")
        with t2:
            att_df = cat_df[cat_df["Category"] != "Benign"]
            if len(att_df) > 0:
                figc, axc = plt.subplots(figsize=(5, max(2.6, 0.45 * len(att_df) + 1)))
                figc.patch.set_facecolor('#0e1117')
                axc.set_facecolor('#0e1117')
                colors_c = ['#f39c12' if s.startswith("UNSEEN") else '#3498db' for s in att_df["Status"]]
                axc.barh(att_df["Category"][::-1], att_df["Predicted Attack %"][::-1], color=colors_c[::-1])
                axc.set_xlim(0, 105)
                axc.set_xlabel('Detected as attack (%)', color='white')
                axc.tick_params(colors='white')
                for spine in axc.spines.values():
                    spine.set_color('#3a4050')
                st.pyplot(figc)
                st.caption("🔵 Known category (seen in training) &nbsp;|&nbsp; 🟠 Unseen category (never trained on)")

    # ---- Graph overview + Threat summary ----
    col_left, col_right = st.columns([1.6, 1])

    with col_left:
        st.markdown('<div class="section-header">🌐 Network Graph Overview</div>', unsafe_allow_html=True)
        adj = cached_adjacency(active_graph, graph_key)
        focus = int(node_idx) if analyze_btn else None
        extra_pool = np.where(unseen_mask & (metrics['preds'] == 1))[0] if unseen_mask is not None else None
        sub_nodes, sub_edges, _ = pick_subgraph(adj, metrics['preds'], focus_node=focus, extra_pool=extra_pool)

        fig, ax = plt.subplots(figsize=(7, 5))
        fig.patch.set_facecolor('#0e1117')
        ax.set_facecolor('#0e1117')
        draw_subgraph(ax, sub_nodes, sub_edges, metrics['preds'], focus_node=focus, unseen_mask=unseen_mask)
        st.pyplot(fig)
        cap = "🔴 Predicted Attack &nbsp;|&nbsp; 🟢 Predicted Benign &nbsp;|&nbsp; Lines = similar flows (KNN, k=8). A few connected neighbourhoods are shown, not the whole graph."
        if unseen_mask is not None and unseen_mask.any():
            cap += " &nbsp;🟠 Orange ring = flow of an UNSEEN attack category."
        if focus is not None:
            cap += " &nbsp;⚪ White ring = the flow being analyzed."
        st.caption(cap)

    with col_right:
        st.markdown('<div class="section-header">📊 Traffic Summary</div>', unsafe_allow_html=True)
        fig2, ax2 = plt.subplots(figsize=(4.5, 4.5))
        fig2.patch.set_facecolor('#0e1117')
        sizes = [metrics['n_benign'], metrics['n_attack']]
        colors = ['#2ecc71', '#e74c3c']
        ax2.pie(sizes, labels=['Benign', 'Attack'], colors=colors, autopct='%1.1f%%',
                startangle=90, textprops={'color': 'white', 'fontsize': 11}, wedgeprops={'width': 0.4})
        ax2.text(0, 0, f"{metrics['n_nodes']}\nFlows", ha='center', va='center',
                  fontsize=14, color='white', fontweight='bold')
        st.pyplot(fig2)
        st.markdown(f"""
        - **Total Nodes:** {metrics['n_nodes']}
        - **Total Edges:** {metrics['n_edges']}
        - **Graph Type:** KNN Flow-Similarity Graph
        """)
        if graph_key == "known":
            st.caption("Class-balanced sample (each attack type capped at 4,000 flows). In the full dataset about 96.2% of flows are benign.")
        else:
            st.caption("Test sets are built roughly balanced by design.")

    st.markdown("---")

    # ============================================================
    # LIVE SIMULATION (fast, no explainer - just prediction)
    # ============================================================
    if simulate_btn:
        rand_node = int(np.random.randint(0, active_graph.num_nodes))
        pred_label = int(metrics['preds'][rand_node])
        true_label = int(metrics['true'][rand_node])
        confidence = metrics['probs'][rand_node][pred_label] * 100
        log_to_history(graph_label, rand_node, pred_label, confidence, true_label, cat_of(rand_node), stat_of(rand_node))
        tag = f" · dataset label: **{cat_of(rand_node)}** ({stat_of(rand_node)})" if cats is not None else ""
        if pred_label == 1:
            st.error(f"🚨 **Live Flow Detected - Node #{rand_node} → ATTACK** ({confidence:.1f}% confidence){tag}")
        else:
            st.success(f"✅ **Live Flow Detected - Node #{rand_node} → BENIGN** ({confidence:.1f}% confidence){tag}")

    # ============================================================
    # BATCH ANALYSIS
    # ============================================================
    if batch_btn:
        with st.spinner(f"Scanning {batch_n} network flows..."):
            rand_nodes = np.random.choice(active_graph.num_nodes, size=batch_n, replace=False)
            rows = []
            for n in rand_nodes:
                n = int(n)
                pred_label = int(metrics['preds'][n])
                true_label = int(metrics['true'][n])
                confidence = metrics['probs'][n][pred_label] * 100
                rows.append({
                    "Node": n,
                    "Category (dataset label)": cat_of(n),
                    "Status": stat_of(n),
                    "Prediction": "Attack" if pred_label == 1 else "Benign",
                    "Confidence": f"{confidence:.2f}%",
                    "Ground Truth": "Attack" if true_label == 1 else "Benign",
                    "Match": "✅" if pred_label == true_label else "❌",
                })
                log_to_history(graph_label, n, pred_label, confidence, true_label, cat_of(n), stat_of(n))

        batch_df = pd.DataFrame(rows)
        st.session_state.last_batch = batch_df
        st.session_state.last_batch_summary = {
            "attacks": sum(1 for r in rows if r["Prediction"] == "Attack"),
            "benign": sum(1 for r in rows if r["Prediction"] == "Benign"),
            "acc": sum(1 for r in rows if r["Match"] == "✅") / len(rows) * 100,
        }

    if "last_batch" in st.session_state:
        st.markdown('<div class="section-header">📦 Batch Scan Results</div>', unsafe_allow_html=True)
        summ = st.session_state.last_batch_summary
        b1, b2, b3 = st.columns(3)
        b1.metric("Attacks Found", summ["attacks"])
        b2.metric("Benign Flows", summ["benign"])
        b3.metric("Batch Accuracy", f"{summ['acc']:.1f}%")
        st.dataframe(st.session_state.last_batch, width="stretch", hide_index=True)
        st.markdown("---")

    # ============================================================
    # FLOW-LEVEL ANALYSIS (full explainer)
    # ============================================================
    st.markdown('<div class="section-header">🔍 Flow-Level Analysis (Detailed XAI)</div>', unsafe_allow_html=True)

    if analyze_btn:
        pred_label = int(metrics['preds'][node_idx])
        true_label = int(metrics['true'][node_idx])
        confidence = metrics['probs'][node_idx][pred_label] * 100
        log_to_history(graph_label, node_idx, pred_label, confidence, true_label, cat_of(node_idx), stat_of(node_idx))

        r1, r2, r3 = st.columns(3)
        with r1:
            if pred_label == 1:
                st.error(f"🚨 **PREDICTION: ATTACK**  (Node #{node_idx})")
            else:
                st.success(f"✅ **PREDICTION: BENIGN**  (Node #{node_idx})")
        with r2:
            st.metric("Confidence", f"{confidence:.2f}%")
        with r3:
            true_str = "Attack" if true_label == 1 else "Benign"
            match = "✅ Correct" if pred_label == true_label else "❌ Incorrect"
            st.metric("Ground Truth", true_str, delta=match)

        if cats is not None:
            k1, k2, k3 = st.columns(3)
            with k1:
                st.metric("Attack name (dataset label)", cat_of(node_idx))
            with k2:
                st.metric("Seen in training?", stat_of(node_idx))
            with k3:
                if nov_dist is not None and pred_label == 1:
                    fam = FAMILIES[int(nov_idx[node_idx])]
                    if nov_dist[node_idx] > TAU:
                        st.metric("Looks like a NEW attack?", "Yes - unlike known families")
                    else:
                        st.metric("Looks like a NEW attack?", "No - matches a known family")
                else:
                    st.metric("Looks like a NEW attack?", "-")
            if nov_dist is not None and pred_label == 1:
                fam = FAMILIES[int(nov_idx[node_idx])]
                st.info(f"**Closest known attack family:** {fam} · **novelty score:** {nov_dist[node_idx]:.2f} "
                        f"(threshold {TAU:.2f}; above it = far from every known family). "
                        "The model only outputs Attack/Benign; the attack NAME above is the dataset's label, "
                        "shown so we can check the result.")

        with st.spinner("Running GNNExplainer on this flow's neighbourhood (a few seconds)..."):
            node_feat_mask, n_sub, e_sub = explain_flow(model, active_graph, graph_key, int(node_idx))
            top_indices = np.argsort(node_feat_mask)[::-1][:8]

        ex1, ex2 = st.columns([1.3, 1])
        with ex1:
            fig3, ax3 = plt.subplots(figsize=(7, 4.5))
            fig3.patch.set_facecolor('#0e1117')
            ax3.set_facecolor('#0e1117')
            top_features = [FEATURE_COLS[i] for i in top_indices][::-1]
            top_scores = node_feat_mask[top_indices][::-1]
            bar_color = '#e74c3c' if pred_label == 1 else '#2ecc71'
            ax3.barh(top_features, top_scores, color=bar_color)
            ax3.set_xlabel('Importance Score', color='white')
            ax3.tick_params(colors='white')
            for spine in ax3.spines.values():
                spine.set_color('#3a4050')
            st.pyplot(fig3)

        with ex2:
            st.markdown("**Explanation Summary**")
            verdict = "malicious" if pred_label == 1 else "benign"
            top3 = [FEATURE_COLS[i] for i in top_indices[:3]]
            st.markdown(f"""
            The model classified this flow as **{verdict.upper()}** with **{confidence:.1f}%** confidence,
            primarily driven by:
            - `{top3[0]}`
            - `{top3[1]}`
            - `{top3[2]}`

            These are the flow characteristics the GNN weighted most heavily
            (via GNNExplainer) when making this decision.
            """)
        st.caption(f"Explained on this flow's 2-hop neighbourhood ({n_sub} flows, {e_sub} links) - for a 2-layer GNN this gives the same "
                   "prediction as the full graph, but is much faster. Average of 5 explainer runs (fixed seeds). "
                   "Scores are close together, so read them as hints.")
    else:
        st.info("👈 Select a node index in the sidebar and click **Analyze This Flow** for a full explanation, or use **Simulate** / **Batch Scan** for quicker live-style checks.")

    st.markdown("---")

    # ============================================================
    # ALERT HISTORY + TREND
    # ============================================================
    st.markdown('<div class="section-header">🕒 Recent Alerts (Session History)</div>', unsafe_allow_html=True)

    if st.session_state.history:
        hist_df = pd.DataFrame(st.session_state.history)

        h1, h2 = st.columns([1.6, 1])
        with h1:
            st.dataframe(hist_df.head(15), width="stretch", hide_index=True)

        with h2:
            # Trend: cumulative attack vs benign over the recorded sequence (oldest -> newest)
            seq = hist_df.iloc[::-1].reset_index(drop=True)
            seq['is_attack'] = (seq['Prediction'] == 'Attack').astype(int)
            seq['cum_attacks'] = seq['is_attack'].cumsum()
            seq['cum_benign'] = (1 - seq['is_attack']).cumsum()

            fig4, ax4 = plt.subplots(figsize=(4.5, 4))
            fig4.patch.set_facecolor('#0e1117')
            ax4.set_facecolor('#0e1117')
            ax4.plot(seq.index, seq['cum_attacks'], color='#e74c3c', label='Attacks', linewidth=2)
            ax4.plot(seq.index, seq['cum_benign'], color='#2ecc71', label='Benign', linewidth=2)
            ax4.set_xlabel('Alert #', color='white')
            ax4.set_ylabel('Cumulative Count', color='white')
            ax4.tick_params(colors='white')
            ax4.legend(facecolor='#1a1f2b', labelcolor='white')
            for spine in ax4.spines.values():
                spine.set_color('#3a4050')
            st.pyplot(fig4)
    else:
        st.caption("No alerts yet - use **Simulate Next Flow**, **Run Batch Scan**, or **Analyze This Flow** to generate activity.")


# ------------------------------------------------------------
# TAB 2: HOW IT WORKS
# ------------------------------------------------------------
with tab_how:
    st.markdown('<div class="section-header">1. What does the model learn from the KNOWN data?</div>', unsafe_allow_html=True)
    st.markdown("""
    The model is trained on **benign traffic plus several known attack categories**. It is a *binary* classifier:
    it does **not** memorise attack names. It learns what separates **normal-looking flows** from **attack-looking flows**
    using 41 flow features (ports, packet counts, TCP flags, TTL, packet sizes, duration ...).
    Every flow is a node in a graph and is connected to its 8 most similar flows, so the GNN
    (GraphSAGE) looks at a flow **and its neighbours** before it decides.
    """)

    st.markdown('<div class="section-header">2. How is an UNSEEN attack detected?</div>', unsafe_allow_html=True)
    st.markdown("""
    1. **Hold-out:** whole attack categories (**Worms** and **Backdoor**) are removed from training. The model never saw a single flow of them.
    2. **New graph:** their flows are put into a *new* graph (the zero-day graph) and every flow is again linked to its most similar flows.
    3. **Same trained model, no retraining:** GraphSAGE is *inductive*, so the same weights can be applied to this new graph.
    4. **Why it works:** different attacks share traits that normal traffic does not have (unusual TTL, TCP flags, packet sizes, scan-like or flood-like patterns).
       The model learned these *general attack traits* from the known categories, so a new attack with similar traits falls on the **Attack** side of the boundary.
    5. **Check:** because we know the true labels of the held-out flows, we can measure how many were caught (recall) and how many benign flows were wrongly flagged.
    """)
    st.warning("An unseen attack is **simulated**: it comes from the same dataset (UNSW-NB15). A real zero-day in the wild may look different.")

    st.markdown('<div class="section-header">3. How do we know WHICH attack it is?</div>', unsafe_allow_html=True)
    st.markdown("""
    The trained model has only two outputs, **Benign** or **Attack**. It cannot give a *new* name to an attack it never saw.
    The dashboard therefore shows four layers of information:

    - **Decision:** Attack or Benign, with a confidence value.
    - **Closest known family:** which known attack category the flow's embedding is nearest to.
    - **Novelty score:** the distance to that nearest known family. A high score means *"this does not look like any known attack"*, which is the signal for a possible new attack.
    - **Dataset label (name):** the real name from the dataset (for example *Worms*). It is shown **only to check the result**; the model does not output it.
    """)
    if meta and meta.get("novelty_eval"):
        ne = meta["novelty_eval"]
        st.markdown("**Measured on this data (novelty check, only attack flows that the model detected):**")
        st.dataframe(pd.DataFrame([
            {"Group": "Unseen attacks (Worms + Backdoor)", "Flows": ne["unseen_attack_flows"], "Flagged as novel %": ne["unseen_flagged_novel_pct"]},
            {"Group": "Known attacks (held-out test flows)", "Flows": ne["known_attack_flows"], "Flagged as novel %": ne["known_flagged_novel_pct"]},
        ]), width="stretch", hide_index=True)
        st.caption(f"Separation between the two groups (AUC of the novelty score): **{ne['auc_unseen_vs_known']}** "
                   "(0.5 = no separation, 1.0 = perfect). The novelty score is a heuristic, not a guarantee: "
                   "if the two percentages are close, treat 'closest known family' as information only.")

    st.markdown('<div class="section-header">4. Which model is used?</div>', unsafe_allow_html=True)
    m_info = meta["model"] if meta else {"name": "GraphSAGE", "layers": "2 x SAGEConv(64) + Linear(2)", "input_features": 41,
                                           "task": "binary (Benign vs Attack)", "graph": "KNN flow-similarity graph (k=8)",
                                           "training": "Adam lr 0.01, 100 epochs, split 70/15/15 (seed 42)"}
    st.table(pd.DataFrame({"Item": ["Model", "Layers", "Input features", "Task", "Graph", "Training"],
                           "Detail": [str(x) for x in [m_info["name"], m_info["layers"], m_info["input_features"], m_info["task"], m_info["graph"], m_info["training"]]]}))
    st.caption("Explanations: GNNExplainer (feature importance for one flow). Comparison models used in the paper study: MLP, Random Forest, XGBoost.")

    st.markdown('<div class="section-header">5. Which data is it trained on, and which categories are analysed?</div>', unsafe_allow_html=True)
    if meta:
        tr = pd.DataFrame([{"Category": k, "Flows in training sample": v, "Role": ("Benign" if k == "Benign" else "Known attack (seen in training)")}
                           for k, v in meta["training_data"].items()])
        un = pd.DataFrame([{"Category": k, "Flows in zero-day test set": v,
                            "Role": ("Benign (for fair test)" if k == "Benign" else "UNSEEN attack (never in training)")}
                           for k, v in meta["unseen_data"].items()])
        a1, a2 = st.columns(2)
        with a1:
            st.markdown(f"**Training data** (total {sum(meta['training_data'].values()):,} flows; split 70/15/15 into train/validation/test)")
            st.dataframe(tr, width="stretch", hide_index=True)
        with a2:
            st.markdown("**Unseen / zero-day test data**")
            st.dataframe(un, width="stretch", hide_index=True)
        st.caption(f"Source: {meta['dataset']}, {meta['total_flows_in_dataset']:,} flows in total, no IP addresses. "
                   "Each attack category is capped at 4,000 flows for a class-balanced sample.")
    else:
        st.info("Run Step 7 and copy meta.json here to see the training-data tables.")

    st.markdown('<div class="section-header">6. Limitations (stated honestly)</div>', unsafe_allow_html=True)
    st.markdown("""
    - Unseen attacks are simulated from one dataset; real zero-days may behave differently.
    - The samples are balanced; in real traffic about 96% of flows are benign, so precision would be lower.
    - The novelty score and the closest-family hint are heuristics; the model itself only separates Attack from Benign.
    - In our comparison study, Random Forest and XGBoost detected unseen categories as well as or better than the GNN, so the graph is not claimed to be more accurate.
    """)


# ------------------------------------------------------------
# TAB 3: DATASETS
# ------------------------------------------------------------
with tab_data:
    st.markdown('<div class="section-header">🗂️ Datasets used in this demo</div>', unsafe_allow_html=True)
    st.markdown("These are the **raw (un-scaled) NetFlow records** behind the graphs, with the attack category and the model's output.")

    if _exists('unseen_attack_dataset.csv'):
        udf = load_csv('unseen_attack_dataset.csv')
        st.markdown(f"#### Unseen-attack dataset ({len(udf):,} flows: Worms + Backdoor + benign)")
        f1c, f2c = st.columns(2)
        with f1c:
            pick_cat = st.multiselect("Filter by category", sorted(udf["Category"].unique()), default=[])
        with f2c:
            pick_pred = st.selectbox("Filter by model prediction", ["All", "Attack", "Benign"])
        view_df = udf
        if pick_cat:
            view_df = view_df[view_df["Category"].isin(pick_cat)]
        if pick_pred != "All":
            view_df = view_df[view_df["Model_prediction"] == pick_pred]
        st.dataframe(view_df.head(500), width="stretch", hide_index=True)
        st.caption(f"Showing {min(len(view_df), 500):,} of {len(view_df):,} matching rows (first 500).")
        with open('unseen_attack_dataset.csv', 'rb') as fh:
            st.download_button("⬇️ Download unseen_attack_dataset.csv", fh.read(), file_name="unseen_attack_dataset.csv", mime="text/csv")
        st.markdown("---")
    else:
        st.info("unseen_attack_dataset.csv not found. Run Step 7 and copy the file into this folder.")

    if _exists('known_training_sample.csv'):
        kdf = load_csv('known_training_sample.csv')
        st.markdown(f"#### Training sample ({len(kdf):,} flows: Benign + known attack categories)")
        cnt = kdf.groupby(["Category", "Split"]).size().unstack(fill_value=0)
        st.dataframe(cnt, width="stretch")
        st.dataframe(kdf.head(300), width="stretch", hide_index=True)
        with open('known_training_sample.csv', 'rb') as fh:
            st.download_button("⬇️ Download known_training_sample.csv", fh.read(), file_name="known_training_sample.csv", mime="text/csv")
        st.markdown("---")

    if _exists('category_analysis.csv'):
        st.markdown("#### Category-wise analysis (mixed graph, from Step 7)")
        st.dataframe(load_csv('category_analysis.csv'), width="stretch", hide_index=True)