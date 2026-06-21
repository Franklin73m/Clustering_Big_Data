from kmeans import KMeansClustering, generate_data
from hclust import HClustClustering

# Générer les données
X, _ = generate_data(n_samples=300, n_clusters=4)
print(f"Données : {X.shape[0]} points, {X.shape[1]} features\n")

# ── Test K-Means ──────────────────────────────
print("=== K-MEANS ===")
km = KMeansClustering(k=4)
km.fit(X)
print("Métriques :", km.metrics())
print("Stats par cluster :")
print(km.cluster_stats(X))

# ── Test HClust ───────────────────────────────
print("\n=== HCLUST ===")
hc = HClustClustering(k=4, method="ward")
hc.fit(X)
print("Métriques :", hc.metrics())
print("Stats par cluster :")
print(hc.cluster_stats(X))

print("\nTous les tests OK ✓")