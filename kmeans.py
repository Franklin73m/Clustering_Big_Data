# -*- coding: utf-8 -*-
"""
TP2 - K-Means Clustering sur le dataset Mall Customers
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.decomposition import PCA


def load_and_prepare_data(csv_path="Mall_Customers.csv"):
    """
    Charge le dataset Mall Customers et extrait les colonnes cibles.
    """
    features = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
    
    try:
        df = pd.read_csv(csv_path)

        missing_cols = [c for c in features if c not in df.columns]
        if missing_cols:
            raise KeyError(f"Colonnes manquantes dans le CSV : {missing_cols}")
        X = df[features].copy()
        is_synthetic = False
    except Exception as e:
        
        from sklearn.datasets import make_blobs
        X_raw, _ = make_blobs(n_samples=200, n_features=3, centers=5, cluster_std=1.5, random_state=42)
        X = pd.DataFrame(X_raw, columns=features)
        X["Age"] = ((X["Age"] - X["Age"].min()) / (X["Age"].max() - X["Age"].min()) * 52 + 18).astype(int)
        X["Annual Income (k$)"] = ((X["Annual Income (k$)"] - X["Annual Income (k$)"].min()) / (X["Annual Income (k$)"].max() - X["Annual Income (k$)"].min()) * 122 + 15).astype(int)
        X["Spending Score (1-100)"] = ((X["Spending Score (1-100)"] - X["Spending Score (1-100)"].min()) / (X["Spending Score (1-100)"].max() - X["Spending Score (1-100)"].min()) * 98 + 1).astype(int)
        is_synthetic = True
        
    return X, is_synthetic


class KMeansClustering:

    def __init__(self, k=5, max_iter=300, seed=42):
        self.k        = k
        self.max_iter = max_iter
        self.seed     = seed
        self.model    = None
        self.scaler   = StandardScaler()
        self.X_scaled = None
        self.labels   = None
        self.X_pca    = None

    def fit(self, X: pd.DataFrame):
        
        self.X_scaled = self.scaler.fit_transform(X)


        self.model = KMeans(
            n_clusters=self.k,
            max_iter=self.max_iter,
            random_state=self.seed,
            n_init=10
        )
        self.labels = self.model.fit_predict(self.X_scaled)


        pca = PCA(n_components=2, random_state=self.seed)
        self.X_pca = pca.fit_transform(self.X_scaled)

        return self

    def metrics(self):
        sil = silhouette_score(self.X_scaled, self.labels)
        db  = davies_bouldin_score(self.X_scaled, self.labels)
        inertia = self.model.inertia_
        return {
            "k":           self.k,
            "inertie":     round(inertia, 2),
            "silhouette":  round(sil, 4),
            "davies_bouldin": round(db, 4),
            "iterations":  self.model.n_iter_,
        }

    def elbow(self, X: pd.DataFrame, k_max=10):
        X_scaled = self.scaler.fit_transform(X)
        inertias = []
        for k in range(1, k_max + 1):
            km = KMeans(n_clusters=k, random_state=self.seed, n_init=10)
            km.fit(X_scaled)
            inertias.append(km.inertia_)
        return list(range(1, k_max + 1)), inertias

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