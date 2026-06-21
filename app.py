# -*- coding: utf-8 -*-
"""
TP2 - Interface Streamlit Complète (Mall Customers Clustering)
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import os

from kmeans import KMeansClustering, load_and_prepare_data
from hclust import HClustClustering

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION DE L'INTERFACE INTERACTIVE
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="TP2 — Analyse de Segmentation Client",
    page_icon="🛍️",
    layout="wide"
)

st.title("🛍️ TP2 — Analyse de Segmentation Client (Mall Customers)")
st.markdown("""
Cette application permet d'implémenter, de comparer et de visualiser deux algorithmes de clustering majeurs : 
**K-Means** et le **Clustering Hiérarchique (HClust)** sur les variables comportementales de notre clientèle.
""")

# ─────────────────────────────────────────────────────────────────────────────
# CHARGEMENT ET SÉCURISATION DU DATASET
# ─────────────────────────────────────────────────────────────────────────────
csv_filename = "Mall_Customers.csv"
X, is_synthetic = load_and_prepare_data(csv_filename)

if is_synthetic:
    st.warning(f"⚠️ Le fichier '{csv_filename}' n'a pas été trouvé à la racine. Des données réalistes basées sur les mêmes échelles ont été générées automatiquement pour tester l'application.")
else:
    st.success(f"✅ Jeu de données réel '{csv_filename}' détecté et importé avec succès !")

# Affichage des dimensions des données chargées
st.subheader("📋 Aperçu des données d'analyse (Variables sélectionnées)")
col_info1, col_info2 = st.columns([1, 3])
with col_info1:
    st.metric("Taille de la population", len(X))
with col_info2:
    st.dataframe(X.head(5), use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# BARRE LATÉRALE DE CONFIGURATION (SIDEBAR)
# ─────────────────────────────────────────────────────────────────────────────
st.sidebar.header("⚙️ Paramètres de Segmentation")

algo = st.sidebar.selectbox(
    "Choisir l'algorithme",
    ["K-Means", "Clustering Hiérarchique (HClust)"]
)

n_clusters = st.sidebar.slider(
    "Nombre de Clusters (K)",
    min_value=2,
    max_value=10,
    value=5,  # 5 est le standard métier optimal pour Mall_Customers
    help="Sélectionnez le nombre de groupes marketing à créer."
)

seed = st.sidebar.number_input(
    "Graine aléatoire (Seed)",
    value=42,
    step=1
)

# ─────────────────────────────────────────────────────────────────────────────
# ARCHITECTURE ET ENTRAÎNEMENT DES MODÈLES
# ─────────────────────────────────────────────────────────────────────────────
if algo == "K-Means":
    st.header("🔵 Modélisation par K-Means")
    
    max_iter = st.sidebar.slider("Itérations maximales", 100, 1000, 300, 50)
    
    model = KMeansClustering(k=n_clusters, max_iter=max_iter, seed=seed)
    model.fit(X)
    metrics = model.metrics()
    
    # Affichage des métriques de performance
    st.subheader("📊 Indicateurs de Performance")
    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    m_col1.metric("Inertie Intra-classe", f"{metrics['inertie']}")
    m_col2.metric("Coefficient de Silhouette", f"{metrics['silhouette']}")
    m_col3.metric("Indice de Davies-Bouldin", f"{metrics['davies_bouldin']}")
    m_col4.metric("Itérations de convergence", f"{metrics['iterations']}")
    
    results = model.get_results(X)
    stats = model.cluster_stats(X)

else:
    st.header("🟣 Clustering Hiérarchique (HClust)")
    
    method = st.sidebar.selectbox(
        "Critère de liaison (Linkage)",
        ["ward", "complete", "average", "single"],
        help="La méthode de Ward est fortement conseillée pour équilibrer la distribution spatiale des clusters."
    )
    
    model = HClustClustering(k=n_clusters, method=method)
    model.fit(X)
    metrics = model.metrics()
    
    # Affichage des métriques de performance
    st.subheader("📊 Indicateurs de Performance")
    m_col1, m_col2, m_col3 = st.columns(3)
    m_col1.metric("Nombre de Clusters configurés", f"{metrics['k']}")
    m_col2.metric("Coefficient de Silhouette", f"{metrics['silhouette']}")
    m_col3.metric("Indice de Davies-Bouldin", f"{metrics['davies_bouldin']}")
    
    results = model.get_results(X)
    stats = model.cluster_stats(X)
    
    # Section Dendrogramme exclusive à HClust
    st.subheader("🌳 Structure de l'Arbre Hérarchique (Dendrogramme)")
    dendro_flux = model.dendrogramme(max_display=40)
    st.image(dendro_flux, caption="Dendrogramme élagué avec ligne d'arborescence ajustée.", use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# VISUALISATIONS GRAPHIQUES AVANCÉES
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.subheader("📍 Analyse Spatiale et Interprétation des Segments")

tab_scatter, tab_pca, tab_stats = st.tabs([
    "📈 Graphique Métier (Revenu vs Dépense)", 
    "🔮 Espace Factoriel PCA (3D projeté 2D)", 
    "📊 Profils Moyens Typologiques"
])

results["cluster_str"] = "Segment " + results["cluster"].astype(str)

with tab_scatter:
    st.markdown("**Vue Marketing : Distribution selon le Revenu Annuel et le Score de Dépense**")
    fig_scatter = px.scatter(
        results,
        x="Annual Income (k$)",
        y="Spending Score (1-100)",
        color="cluster_str",
        hover_data=["Age"],
        labels={"Annual Income (k$)": "Revenu Annuel (k$)", "Spending Score (1-100)": "Score de Dépense (1-100)", "cluster_str": "Légende"},
        category_orders={"cluster_str": [f"Segment {i}" for i in range(n_clusters)]},
        height=550
    )
    fig_scatter.update_traces(marker=dict(size=10, opacity=0.85, line=dict(width=1, color='DarkSlateGrey')))
    st.plotly_chart(fig_scatter, use_container_width=True)

with tab_pca:
    st.markdown("**Projection Globale (PCA) : Interprétation mathématique combinée prenant en compte l'Âge simultanément.**")
    fig_pca = px.scatter(
        results,
        x="pca_x",
        y="pca_y",
        color="cluster_str",
        hover_data=["Age", "Annual Income (k$)", "Spending Score (1-100)"],
        labels={"pca_x": "Composante Principale 1", "pca_y": "Composante Principale 2", "cluster_str": "Légende"},
        category_orders={"cluster_str": [f"Segment {i}" for i in range(n_clusters)]},
        height=550
    )
    fig_pca.update_traces(marker=dict(size=10, opacity=0.85))
    st.plotly_chart(fig_pca, use_container_width=True)

with tab_stats:
    st.markdown("**Indicateurs statistiques de comportement moyen par profil identifié :**")
    st.dataframe(stats.rename(columns={
        "cluster": "Segment",
        "taille": "Nombre de Clients",
        "Age_moyen": "Âge Moyen",
        "Revenu_moyen": "Revenu Annuel Moyen (k$)",
        "Score_moyen": "Score de Dépense Moyen (1-100)"
    }).set_index("Segment"), use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# MÉTHODE DU COUDE (EXCLUSIF K-MEANS)
# ─────────────────────────────────────────────────────────────────────────────
if algo == "K-Means":
    st.markdown("---")
    st.subheader("📉 Analyse Optimale de K (Méthode du Coude)")
    
    with st.spinner("Calcul des inerties intra-classe en cours..."):
        k_values, inertias = model.elbow(X, k_max=10)
        elbow_df = pd.DataFrame({"Nombre de clusters (k)": k_values, "Inertie Intra-classe": inertias})
        
        fig_elbow = px.line(
            elbow_df,
            x="Nombre de clusters (k)",
            y="Inertie Intra-classe",
            markers=True,
            title="Graphique de décélération de l'inertie (Recherche de la rupture/coude)"
        )
        fig_elbow.update_traces(line=dict(width=3, color="royalblue"), marker=dict(size=8))
        st.plotly_chart(fig_elbow, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# PIED DE PAGE
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption("TP2 Big Data — Application d'analyse comparative de clustering.")