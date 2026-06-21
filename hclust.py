# -*- coding: utf-8 -*-
"""
TP2 - Clustering Hiérarchique (HClust) sur le dataset Mall Customers
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import io


class HClustClustering:

    def __init__(self, k=5, method="ward"):
        self.k        = k
        self.method   = method   
        self.scaler   = StandardScaler()
        self.X_scaled = None
        self.Z        = None     
        self.labels   = None
        self.X_pca    = None

    def fit(self, X: pd.DataFrame):
        # 1. Normalisation des données
        self.X_scaled = self.scaler.fit_transform(X)

        # 2. Calcul du regroupement hiérarchique
        self.Z      = linkage(self.X_scaled, method=self.method)
        self.labels = fcluster(self.Z, t=self.k, criterion="maxclust") - 1

        # 3. PCA pour projection géométrique en 2 dimensions
        pca = PCA(n_components=2, random_state=42)
        self.X_pca = pca.fit_transform(self.X_scaled)

        return self

    def metrics(self):
        sil = silhouette_score(self.X_scaled, self.labels)
        db  = davies_bouldin_score(self.X_scaled, self.labels)
        return {
            "k":              self.k,
            "method":         self.method,
            "silhouette":     round(sil, 4),
            "davies_bouldin": round(db, 4),
        }

    def dendrogramme(self, max_display=50):
        """Génère le dendrogramme adapté aux échelles réelles du jeu de données."""
        fig, ax = plt.subplots(figsize=(10, 5))
        
        if len(self.Z) >= self.k:
            cut_height = self.Z[-(self.k-1), 2]
        else:
            cut_height = self.Z[-1, 2] * 0.7
            
        dendrogram(
            self.Z,
            truncate_mode="lastp",
            p=max_display,
            leaf_rotation=90,
            leaf_font_size=10,
            ax=ax,
            color_threshold=cut_height
        )
        ax.set_title(f"Dendrogramme (Méthode : {self.method})", fontsize=12)
        ax.set_xlabel("Groupes / Identifiants de clients condensés")
        ax.set_ylabel("Distance Euclidienne d'agrégation")
        ax.axhline(y=cut_height, color="red", linestyle="--", label=f"Seuil de coupure ({self.k} clusters)")
        ax.legend()
        plt.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150)
        plt.close(fig)
        buf.seek(0)
        return buf

    def get_results(self, X: pd.DataFrame):
        df = X.copy()
        df["cluster"] = self.labels
        df["pca_x"]    = self.X_pca[:, 0]
        df["pca_y"]    = self.X_pca[:, 1]
        return df

    def cluster_stats(self, X: pd.DataFrame):
        df = self.get_results(X)
        return df.groupby("cluster").agg(
            taille=("cluster", "count"),
            Age_moyen=("Age", "mean"),
            Revenu_moyen=("Annual Income (k$)", "mean"),
            Score_moyen=("Spending Score (1-100)", "mean")
        ).round(2).reset_index()