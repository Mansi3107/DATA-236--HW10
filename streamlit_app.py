"""
streamlit_app.py
----------------
Streamlit application for Customer Segmentation using a trained KMeans model.
Run with:  streamlit run streamlit_app.py
"""

import pickle
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="🛍️",
    layout="wide",
)

# ── Load Resources ────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    with open("customer_kmeans_model_student.pkl", "rb") as f:
        obj = pickle.load(f)
    return obj["model"], obj["data"]

@st.cache_resource
def load_metadata():
    with open("customer_metadata.pkl", "rb") as f:
        return pickle.load(f)

model, data = load_model()
metadata = load_metadata()
feature_names = metadata["feature_names"]
cluster_centers = np.array(metadata["cluster_centers"])

# ── Sidebar Inputs ────────────────────────────────────────────────────────────
st.sidebar.title("🔧 Customer Input")
st.sidebar.markdown("---")

annual_income = st.sidebar.slider(
    label=feature_names[0],
    min_value=15,
    max_value=137,
    value=60,
    step=1,
    help="Annual income in thousands of dollars",
)

spending_score = st.sidebar.slider(
    label=feature_names[1],
    min_value=1,
    max_value=100,
    value=50,
    step=1,
    help="Spending score from 1 (lowest) to 100 (highest)",
)

# ── Prediction ────────────────────────────────────────────────────────────────
user_input = np.array([[annual_income, spending_score]])
cluster_id = int(model.predict(user_input)[0])

# ── Main Page ─────────────────────────────────────────────────────────────────
st.title("🛍️ Customer Segmentation Dashboard")
st.markdown("Use the **sidebar sliders** to enter a customer's profile and see which segment they belong to.")
st.markdown("---")

# KPIs row
col1, col2, col3 = st.columns(3)
col1.metric("💰 Annual Income", f"${annual_income}k")
col2.metric("🛒 Spending Score", spending_score)
col3.metric("🎯 Predicted Cluster", f"Cluster {cluster_id}")

st.markdown("---")

# ── Scatter Plot ──────────────────────────────────────────────────────────────
COLORS = ["#E63946", "#457B9D", "#2A9D8F", "#E9C46A", "#A8DADC"]
cluster_labels = model.predict(data)

fig, ax = plt.subplots(figsize=(10, 6))
fig.patch.set_facecolor("#0E1117")
ax.set_facecolor("#1A1A2E")

# Plot each cluster
for k in range(5):
    mask = cluster_labels == k
    ax.scatter(
        data[mask, 0],
        data[mask, 1],
        c=COLORS[k],
        s=50,
        alpha=0.65,
        label=f"Cluster {k}",
        edgecolors="none",
    )

# Cluster centers
ax.scatter(
    cluster_centers[:, 0],
    cluster_centers[:, 1],
    c="white",
    s=200,
    marker="X",
    zorder=5,
    label="Centers",
    edgecolors="#333",
    linewidths=0.5,
)

# Highlight predicted customer
ax.scatter(
    annual_income,
    spending_score,
    c="#FF6F00",
    s=350,
    marker="*",
    zorder=6,
    label="Your Customer",
    edgecolors="white",
    linewidths=1.2,
)

# Annotation
ax.annotate(
    f"  Cluster {cluster_id}",
    xy=(annual_income, spending_score),
    xytext=(annual_income + 3, spending_score + 3),
    color="white",
    fontsize=11,
    fontweight="bold",
)

ax.set_xlabel(feature_names[0], color="white", fontsize=12)
ax.set_ylabel(feature_names[1], color="white", fontsize=12)
ax.set_title("Customer Segments — KMeans (k=5)", color="white", fontsize=14, pad=14)
ax.tick_params(colors="white")
ax.spines["bottom"].set_color("#555")
ax.spines["left"].set_color("#555")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

legend = ax.legend(facecolor="#1A1A2E", edgecolor="#555", labelcolor="white", fontsize=9)

st.pyplot(fig)

# ── Cluster Info Table ────────────────────────────────────────────────────────
st.markdown("### 📊 Cluster Centers")
import pandas as pd
df_centers = pd.DataFrame(
    cluster_centers,
    columns=feature_names,
)
df_centers.index.name = "Cluster ID"
st.dataframe(df_centers.style.format("{:.1f}").highlight_max(axis=0, color="#2A9D8F"), use_container_width=True)

st.caption("Simulated dataset: 200 data points, 5 clusters. Orange star = your customer input.")
