"""
Clustering and Segmentation Module
Implements Elbow Method, Silhouette Analysis, PCA, K-Means Clustering,
and Cluster-vs-Genre / Cluster-vs-Playlist analysis.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score

VIZ_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "visualizations")

class SpotifyClusterer:
    """
    Unsupervised Clustering, Evaluation, and Segment Profiler for Spotify tracks.
    """
    def __init__(self, n_clusters: int = 5, random_state: int = 42, output_dir: str = VIZ_DIR):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.output_dir = output_dir
        self.kmeans_model = None
        self.pca_model = None
        self.cluster_personas = {}
        os.makedirs(self.output_dir, exist_ok=True)
        
    def evaluate_optimal_k(self, X: np.ndarray, k_range: range = range(2, 11), sample_size: int = 5000, filename: str = "elbow_silhouette_curve.png") -> dict:
        """
        Evaluates Elbow Method (WCSS Inertia) and Silhouette Scores across k values.
        """
        print("[Clusterer] Evaluating optimal k (Elbow & Silhouette)...")
        inertias = []
        silhouettes = []
        davies_scores = []
        
        # Subsample for faster silhouette computation if dataset is large
        if len(X) > sample_size:
            np.random.seed(self.random_state)
            idx = np.random.choice(len(X), sample_size, replace=False)
            X_sample = X[idx]
        else:
            X_sample = X
            
        k_list = list(k_range)
        for k in k_list:
            km = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=self.random_state)
            km.fit(X)
            inertias.append(km.inertia_)
            
            # Predict labels on sample
            labels_sample = km.predict(X_sample)
            sil_score = silhouette_score(X_sample, labels_sample)
            db_score = davies_bouldin_score(X_sample, labels_sample)
            silhouettes.append(sil_score)
            davies_scores.append(db_score)
            print(f"   k = {k:2d} | Inertia = {km.inertia_:10.1f} | Silhouette = {sil_score:.4f} | Davies-Bouldin = {db_score:.4f}")
            
        # Plot evaluation curves
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5), dpi=300)
        
        # 1. Elbow curve
        ax1.plot(k_list, inertias, 'bo-', linewidth=2.2, markersize=8, label="Inertia (WCSS)")
        ax1.set_title("Elbow Method for Optimal k", fontsize=13, fontweight='bold')
        ax1.set_xlabel("Number of Clusters (k)", fontsize=11)
        ax1.set_ylabel("Within-Cluster Sum of Squares (Inertia)", fontsize=11)
        ax1.grid(True, linestyle='--', alpha=0.7)
        ax1.set_xticks(k_list)
        
        # 2. Silhouette curve
        ax2.plot(k_list, silhouettes, 'go-', linewidth=2.2, markersize=8, label="Silhouette Score")
        ax2.set_title("Silhouette Score vs Number of Clusters", fontsize=13, fontweight='bold')
        ax2.set_xlabel("Number of Clusters (k)", fontsize=11)
        ax2.set_ylabel("Mean Silhouette Score", fontsize=11)
        ax2.grid(True, linestyle='--', alpha=0.7)
        ax2.set_xticks(k_list)
        
        plt.suptitle("Clustering Hyperparameter Tuning & Validation", fontsize=16, fontweight='bold', y=1.03)
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
        print(f"[Clusterer] Saved Elbow/Silhouette evaluation plot to {save_path}")
        
        return {"k": k_list, "inertia": inertias, "silhouette": silhouettes, "davies_bouldin": davies_scores}
        
    def fit_predict(self, X: np.ndarray, df: pd.DataFrame, feature_names: list) -> pd.DataFrame:
        """
        Fits KMeans clustering model and assigns cluster labels to the dataset.
        """
        print(f"[Clusterer] Fitting KMeans with k = {self.n_clusters} clusters...")
        self.kmeans_model = KMeans(
            n_clusters=self.n_clusters, 
            init='k-means++', 
            n_init=15, 
            random_state=self.random_state
        )
        cluster_labels = self.kmeans_model.fit_predict(X)
        df_result = df.copy()
        df_result['cluster'] = cluster_labels
        
        # Fit PCA for 2D and 3D visual representations
        self.pca_model = PCA(n_components=3, random_state=self.random_state)
        pca_coords = self.pca_model.fit_transform(X)
        df_result['pca_1'] = pca_coords[:, 0]
        df_result['pca_2'] = pca_coords[:, 1]
        df_result['pca_3'] = pca_coords[:, 2]
        
        exp_var = self.pca_model.explained_variance_ratio_
        print(f"[Clusterer] PCA Explained Variance: PC1={exp_var[0]:.2%}, PC2={exp_var[1]:.2%}, PC3={exp_var[2]:.2%} (Total: {sum(exp_var):.2%})")
        
        # Determine archetype names for each cluster based on centroid audio features
        cluster_means = df_result.groupby('cluster')[feature_names].mean()
        self._generate_cluster_personas(cluster_means)
        df_result['cluster_name'] = df_result['cluster'].map(self.cluster_personas)
        
        return df_result

    def _generate_cluster_personas(self, cluster_means: pd.DataFrame):
        """
        Assigns intuitive archetype descriptions to clusters based on distinguishing audio features.
        """
        for cid in cluster_means.index:
            row = cluster_means.loc[cid]
            tags = []
            if row.get('acousticness', 0) > 0.4:
                tags.append("Acoustic / Chill")
            elif row.get('energy', 0) > 0.75:
                tags.append("High Energy / Club")
            elif row.get('danceability', 0) > 0.7:
                tags.append("Groovy / Danceable")
                
            if row.get('speechiness', 0) > 0.18:
                tags.append("Lyrical / Rap Vibes")
            elif row.get('valence', 0) > 0.65:
                tags.append("Upbeat & Euphoric")
            elif row.get('valence', 0) < 0.35:
                tags.append("Moody & Melancholic")
                
            if not tags:
                tags.append("Mainstream Melodic Pop")
                
            self.cluster_personas[cid] = f"Cluster {cid}: {' - '.join(tags)}"
            print(f"[Clusterer] Defined {self.cluster_personas[cid]}")

    def plot_pca_clusters_2d(self, df: pd.DataFrame, filename: str = "cluster_pca_2d.png") -> str:
        """
        Plots 2D PCA projection of songs with distinct cluster colors and centroid markers.
        """
        plt.figure(figsize=(12, 8), dpi=300)
        palette = sns.color_palette("bright", self.n_clusters)
        
        sns.scatterplot(
            x='pca_1', y='pca_2', hue='cluster', data=df,
            palette=palette, alpha=0.65, s=25, edgecolor=None
        )
        
        # Plot cluster centroids transformed to PCA space
        if self.kmeans_model and self.pca_model:
            centers_pca = self.pca_model.transform(self.kmeans_model.cluster_centers_)
            plt.scatter(
                centers_pca[:, 0], centers_pca[:, 1],
                s=250, c='black', marker='X', edgecolors='white', linewidths=2,
                label='Centroids'
            )
            for i, (cx, cy) in enumerate(zip(centers_pca[:, 0], centers_pca[:, 1])):
                plt.annotate(
                    f"C{i}", (cx, cy), xytext=(8, 8), textcoords="offset points",
                    fontweight='bold', fontsize=12, color='black',
                    bbox=dict(boxstyle="round,pad=0.2", fc="yellow", alpha=0.7)
                )
                
        plt.title(f"Spotify Songs Clustered in 2D PCA Feature Space (k={self.n_clusters})", fontsize=15, fontweight='bold', pad=15)
        plt.xlabel(f"Principal Component 1 ({self.pca_model.explained_variance_ratio_[0]:.1%} var)", fontsize=11)
        plt.ylabel(f"Principal Component 2 ({self.pca_model.explained_variance_ratio_[1]:.1%} var)", fontsize=11)
        plt.legend(title="Cluster ID", bbox_to_anchor=(1.02, 1), loc='upper left', frameon=True)
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
        print(f"[Clusterer] Saved 2D PCA Cluster plot to {save_path}")
        return save_path

    def plot_cluster_genre_heatmap(self, df: pd.DataFrame, filename: str = "cluster_genre_heatmap.png") -> str:
        """
        Plots cross-tabulation heatmap between Cluster IDs and Ground-Truth Playlist Genres.
        """
        if 'playlist_genre' not in df.columns:
            return ""
            
        crosstab = pd.crosstab(df['cluster'], df['playlist_genre'], normalize='columns') * 100
        
        plt.figure(figsize=(10, 6), dpi=300)
        sns.heatmap(
            crosstab, annot=True, fmt=".1f", cmap="YlGnBu",
            linewidths=1.0, cbar_kws={'label': '% Composition of Genre'}
        )
        
        plt.title("Cluster Distribution across Playlist Genres (%)", fontsize=15, fontweight='bold', pad=15)
        plt.xlabel("Playlist Genre", fontsize=12, fontweight='bold')
        plt.ylabel("Assigned Cluster ID", fontsize=12, fontweight='bold')
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
        print(f"[Clusterer] Saved Cluster-Genre Heatmap to {save_path}")
        return save_path

    def plot_cluster_playlist_heatmap(self, df: pd.DataFrame, top_n_playlists: int = 15, filename: str = "cluster_playlist_heatmap.png") -> str:
        """
        Plots cross-tabulation heatmap between Cluster IDs and Top Playlist Names.
        """
        if 'playlist_name' not in df.columns:
            return ""
            
        top_playlists = df['playlist_name'].value_counts().head(top_n_playlists).index
        df_filtered = df[df['playlist_name'].isin(top_playlists)]
        crosstab = pd.crosstab(df_filtered['playlist_name'], df_filtered['cluster'], normalize='index') * 100
        
        plt.figure(figsize=(11, 8), dpi=300)
        sns.heatmap(
            crosstab, annot=True, fmt=".0f", cmap="rocket_r",
            linewidths=0.8, cbar_kws={'label': '% of Playlist Songs in Cluster'}
        )
        
        plt.title(f"Cluster Distribution across Top {top_n_playlists} Playlist Names (%)", fontsize=15, fontweight='bold', pad=15)
        plt.xlabel("Cluster ID", fontsize=12, fontweight='bold')
        plt.ylabel("Playlist Name", fontsize=12, fontweight='bold')
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
        print(f"[Clusterer] Saved Cluster-Playlist Heatmap to {save_path}")
        return save_path

    def plot_cluster_radar_profiles(self, df: pd.DataFrame, feature_names: list, filename: str = "cluster_radar_profiles.png") -> str:
        """
        Generates radar / spider plots for each cluster's average audio profile.
        """
        radar_features = [f for f in feature_names if f in df.columns]
        cluster_means = df.groupby('cluster')[radar_features].mean()
        
        # Min-max scale the means for clean 0-1 radar chart display
        cluster_means_norm = (cluster_means - cluster_means.min()) / (cluster_means.max() - cluster_means.min() + 1e-6)
        
        num_vars = len(radar_features)
        angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
        angles += angles[:1]
        
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True), dpi=300)
        palette = sns.color_palette("tab10", self.n_clusters)
        
        for cid in range(self.n_clusters):
            values = cluster_means_norm.loc[cid].tolist()
            values += values[:1]
            label = self.cluster_personas.get(cid, f"Cluster {cid}")
            ax.plot(angles, values, color=palette[cid], linewidth=2.2, label=f"C{cid}: {label.split(':')[-1].strip()}")
            ax.fill(angles, values, color=palette[cid], alpha=0.15)
            
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([f.capitalize() for f in radar_features], fontsize=11, fontweight='bold')
        ax.set_ylim(0, 1.05)
        
        plt.title("Audio Fingerprint Comparison Across Discovered Clusters", fontsize=15, fontweight='bold', pad=30)
        plt.legend(loc='upper right', bbox_to_anchor=(1.35, 1.1), fontsize=9, frameon=True)
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
        print(f"[Clusterer] Saved Cluster Radar Profiles to {save_path}")
        return save_path
