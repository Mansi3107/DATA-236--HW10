"""
train_customer_model.py
-----------------------
Simulates a customer dataset (Annual Income & Spending Score),
trains a KMeans model with k=5, and saves the model + metadata.
"""

import numpy as np
import pickle
from sklearn.cluster import KMeans

# ── 1. Simulate Data ──────────────────────────────────────────────────────────
np.random.seed(42)
n = 200

# Simulate 5 natural cluster groups
centers = [
    (20, 70),   # low income, high spender
    (60, 60),   # mid income, mid-high spender
    (80, 20),   # high income, low spender
    (40, 40),   # mid income, mid spender
    (90, 80),   # high income, high spender
]

X = []
for (ci, cs) in centers:
    X.append(np.column_stack([
        np.random.normal(ci, 8, n // 5),
        np.random.normal(cs, 8, n // 5),
    ]))

X = np.vstack(X)
X[:, 0] = np.clip(X[:, 0], 15, 137)   # Annual Income range (k$)
X[:, 1] = np.clip(X[:, 1],  1, 100)   # Spending Score range

feature_names = ["Annual Income (k$)", "Spending Score (1-100)"]

print(f"Dataset shape: {X.shape}")
print(f"Income  — min: {X[:,0].min():.1f}, max: {X[:,0].max():.1f}")
print(f"Score   — min: {X[:,1].min():.1f}, max: {X[:,1].max():.1f}")

# ── 2. Train KMeans ───────────────────────────────────────────────────────────
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
kmeans.fit(X)

print(f"\nCluster centers:\n{kmeans.cluster_centers_}")
print(f"Inertia: {kmeans.inertia_:.2f}")

# ── 3. Save Model ─────────────────────────────────────────────────────────────
model_path = "customer_kmeans_model_student.pkl"
with open(model_path, "wb") as f:
    pickle.dump({"model": kmeans, "data": X}, f)

print(f"\nModel saved to: {model_path}")

# ── 4. Save Metadata ──────────────────────────────────────────────────────────
metadata = {
    "feature_names": feature_names,
    "cluster_centers": kmeans.cluster_centers_.tolist(),
    "n_clusters": 5,
}
meta_path = "customer_metadata.pkl"
with open(meta_path, "wb") as f:
    pickle.dump(metadata, f)

print(f"Metadata saved to: {meta_path}")
print("\nTraining complete!")
