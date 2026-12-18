# Graph Neural Network Based Explainable Framework for Zero-Day Intrusion Detection in NetFlow Traffic

An end-to-end M.E. (Computer Science & Engineering) project pipeline and interactive Streamlit dashboard for evaluating **GraphSAGE** with **GNNExplainer** on **NF-UNSW-NB15-v2** NetFlow traffic, paired with a zero-day hold-out protocol and a 45-run leave-one-category-out baseline comparison against non-graph models.

> **Research Prototype Notice:** This repository documents an academic evaluation pipeline rather than a production detection claim. Across 45 leave-one-category-out runs (9 attack categories × 5 seeds), feature-similarity graph edges did **not** outperform strong tabular baselines (**Random Forest** and **XGBoost**) on detection metrics—the primary contributions are the explainable flow-graph workflow, benign-inclusive zero-day evaluation, and transparent reporting.

---

## Highlights & Key Results

| Evaluation Scope | Dataset / Split | Key Metrics | Notes |
| :--- | :--- | :--- | :--- |
| **Known Attacks (Held-Out)** | 3,931 test nodes (from 26,197-node balanced graph) | **99.72%** Acc · **99.88%** Prec · **99.79%** Rec · **99.84%** F1 | Dashboard cards show **99.70%** Acc over all 26,197 nodes (including train) |
| **Zero-Day (Unseen Categories)** | 1,328 nodes (664 Worms + Backdoor, 664 Benign) | **99.25%** Acc · **98.95%** Prec · **99.55%** Rec · **99.25%** F1 | **TP 661**, **TN 657**, **FN 3** (0.45%), **FP 7** (1.05%) |
| **45-Run LOCO Comparison** | 9 held-out categories × 5 seeds (isolated graph) | GraphSAGE: **98.42%** Rec, **1.41%** FPR, **99.42%** AUC | RF: **99.93%** Rec, **0.64%** FPR · XGB: **99.84%** AUC · MLP: **99.65%** Rec |

### Initial Zero-Day Evaluation Correction
An earlier zero-day run tested only the 664 attack flows and reported 100% across metrics because no benign flows were present to measure false alarms. Re-evaluating the same trained checkpoint with 664 benign flows added lowered reported accuracy to **99.25%**.

---

## Architecture & Pipeline

`NF-UNSW-NB15-v2` (1,986,745 flows, 43 columns, no IP addresses) → Balanced sampling & zero-day split (*Worms*, *Backdoor* held out) → StandardScaler (41 numeric features) → Undirected KNN similarity graph ($k = 8$, Euclidean distance) → 2-layer **GraphSAGE** (mean aggregation, ReLU, dropout 0.3, `Linear(64, 2)`) → Predictions + **GNNExplainer** feature attributions → **Streamlit** dashboard.

* **Model & Training Settings**
  * Architecture: `SAGEConv(41 → 64)` → ReLU → Dropout `0.3` → `SAGEConv(64 → 64)` → ReLU → `Linear(64 → 2)`
  * Optimization: Cross-entropy loss, Adam (`lr = 0.01`, `weight_decay = 5e-4`), full-batch, 100 epochs, seed `42`, 70/15/15 split (18,337 train / 3,929 val / 3,931 test)
  * Explainability: PyTorch Geometric `GNNExplainer` (`explanation_type="model"`, `node_mask_type="attributes"`, `edge_mask_type="object"`)

---

## Repository Structure

* **Scripts & Notebooks**
  * `notebooks/Explainable Graph Neural Network for Zero-Day Attack Detection in Network Traffic.ipynb` — Data inspection, sampling, scaling, KNN graph creation (`known_graph_data.pt`, `zero_day_graph_data.pt`), GraphSAGE training (`best_gnn_model.pt`), zero-day evaluation, and offline GNNExplainer runs
  * `notebooks/Zero_Day_Experiments_Colab.ipynb` — 45-run leave-one-category-out baseline comparison and CSV/figure exports
  * `app.py`, `requirements.txt`, `README.md`, and `.streamlit/config.toml` — Streamlit application and deployment config
  * `data/sample_netflow_1000.csv` (or root `sample_netflow_1000.csv`) — 1,000-row sample; full `NF-UNSW-NB15-V2.parquet` is attached under GitHub Releases

---

## Streamlit Dashboard

* **Core Capabilities**
  * Graph selector (**Known Attacks** vs. **Zero-Day Attacks**) with metric cards and scope notes
  * Connected-neighborhood **Network Graph Overview** and **Traffic Summary** donut/breakdown
  * **Analyze This Flow** (prediction, confidence, ground truth, GNNExplainer bar chart, summary)
  * **Simulate Next Flow**, **Batch Scan** (5–50 flows with match column), and **Alert History** with cumulative trend chart
  * Deployment: CPU-only PyTorch build on Streamlit Community Cloud (with local backup recommended due to free-tier memory/sleep limits)

---

## Environment & Reproduction

* **Software Stack**
  * Python `3.10.11` (local) · PyTorch `2.11.0` + CUDA `12.8` on Colab T4 GPU (`2.13.0` local, CPU-only on cloud)
  * PyTorch Geometric `2.8.0.post1` · scikit-learn `1.7.2` · pandas `2.3.3` · NumPy `2.2.6` · Matplotlib `3.10.9` · NetworkX `3.4.2` · Streamlit `1.61.1`

```bash
git clone [https://github.com/nehi2004/gnn-zero-day-detector.git](https://github.com/nehi2004/gnn-zero-day-detector.git)
cd gnn-zero-day-detector
pip install -r requirements.txt
streamlit run app.py
