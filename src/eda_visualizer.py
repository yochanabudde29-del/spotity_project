"""
EDA and Visualization Module
Generates publication-quality visualizations, correlation heatmaps, 
genre-based audio distributions, and radar charts.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Visual style configuration
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'Helvetica', 'Arial', 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8

VIZ_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "visualizations")

class SpotifyVisualizer:
    """
    Comprehensive visualization generator for Spotify audio features and genre segmentation.
    """
    def __init__(self, output_dir: str = VIZ_DIR):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        
    def plot_correlation_matrix(self, df: pd.DataFrame, features: list = None, filename: str = "correlation_matrix.png") -> str:
        """
        Plots a high-resolution Pearson correlation matrix heatmap for numeric audio features.
        """
        if features is None:
            features = [
                'track_popularity', 'danceability', 'energy', 'key', 'loudness', 
                'mode', 'speechiness', 'acousticness', 'instrumentalness', 
                'liveness', 'valence', 'tempo', 'duration_min'
            ]
        available_features = [f for f in features if f in df.columns]
        corr = df[available_features].corr(method='pearson')
        
        plt.figure(figsize=(12, 9), dpi=300)
        mask = np.triu(np.ones_like(corr, dtype=bool))
        cmap = sns.diverging_palette(230, 20, as_cmap=True)
        
        sns.heatmap(
            corr, mask=mask, cmap=cmap, vmin=-1.0, vmax=1.0, center=0,
            annot=True, fmt=".2f", square=True, linewidths=1.0,
            cbar_kws={"shrink": 0.8, "label": "Pearson Correlation Coefficient"}
        )
        
        plt.title("Correlation Matrix of Spotify Audio Features", fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
        print(f"[Visualizer] Saved Correlation Matrix to {save_path}")
        return save_path

    def plot_feature_distributions(self, df: pd.DataFrame, features: list = None, filename: str = "audio_feature_distributions.png") -> str:
        """
        Plots histograms and KDE distributions for core audio attributes.
        """
        if features is None:
            features = [
                'danceability', 'energy', 'loudness', 'speechiness',
                'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo'
            ]
        available_features = [f for f in features if f in df.columns]
        
        n_features = len(available_features)
        n_cols = 3
        n_rows = (n_features + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, n_rows * 3.5), dpi=300)
        axes = axes.flatten()
        
        palette = sns.color_palette("mako", n_features)
        
        for i, col in enumerate(available_features):
            ax = axes[i]
            sns.histplot(df[col], kde=True, ax=ax, color=palette[i], stat="density", bins=30, alpha=0.6)
            ax.set_title(f"Distribution of {col.capitalize()}", fontsize=12, fontweight='bold')
            ax.set_xlabel(col)
            ax.set_ylabel("Density")
            
        # Hide remaining unused subplots
        for j in range(i + 1, len(axes)):
            fig.delaxes(axes[j])
            
        plt.suptitle("Probability Distributions of Spotify Audio Features", fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
        print(f"[Visualizer] Saved Feature Distributions to {save_path}")
        return save_path

    def plot_genre_audio_boxplots(self, df: pd.DataFrame, filename: str = "genre_audio_boxplots.png") -> str:
        """
        Generates comparative boxplots of audio features grouped by playlist genre.
        """
        if 'playlist_genre' not in df.columns:
            return ""
            
        features_to_plot = ['danceability', 'energy', 'speechiness', 'acousticness', 'valence', 'tempo']
        features_to_plot = [f for f in features_to_plot if f in df.columns]
        
        fig, axes = plt.subplots(2, 3, figsize=(16, 9), dpi=300)
        axes = axes.flatten()
        
        genres = df['playlist_genre'].unique()
        palette = sns.color_palette("Set2", len(genres))
        
        for i, feat in enumerate(features_to_plot):
            ax = axes[i]
            sns.boxplot(
                x='playlist_genre', y=feat, data=df, ax=ax, 
                palette=palette, showfliers=False, boxprops=dict(alpha=0.85)
            )
            ax.set_title(f"{feat.capitalize()} by Genre", fontsize=12, fontweight='bold')
            ax.set_xlabel("")
            ax.set_ylabel(feat.capitalize())
            ax.tick_params(axis='x', rotation=30)
            
        plt.suptitle("Comparison of Audio Features across Playlist Genres", fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
        print(f"[Visualizer] Saved Genre Boxplots to {save_path}")
        return save_path

    def plot_genre_radar_profiles(self, df: pd.DataFrame, filename: str = "genre_radar_profiles.png") -> str:
        """
        Plots polar radar/spider charts of normalized audio fingerprints for each playlist genre.
        """
        if 'playlist_genre' not in df.columns:
            return ""
            
        radar_features = ['danceability', 'energy', 'speechiness', 'acousticness', 'liveness', 'valence']
        radar_features = [f for f in radar_features if f in df.columns]
        
        # Normalize features between 0 and 1 for radar plotting
        genre_means = df.groupby('playlist_genre')[radar_features].mean()
        
        # Min-max scale the means per feature for proportional visual radar comparison
        genre_means_norm = (genre_means - genre_means.min()) / (genre_means.max() - genre_means.min() + 1e-6)
        
        genres = genre_means.index.tolist()
        num_vars = len(radar_features)
        
        # Compute angle of each axis in the radar chart
        angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
        angles += angles[:1] # complete the loop
        
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True), dpi=300)
        colors = sns.color_palette("tab10", len(genres))
        
        for idx, genre in enumerate(genres):
            values = genre_means_norm.loc[genre].tolist()
            values += values[:1]
            ax.plot(angles, values, color=colors[idx], linewidth=2.2, label=genre.upper())
            ax.fill(angles, values, color=colors[idx], alpha=0.15)
            
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([f.capitalize() for f in radar_features], fontsize=11, fontweight='bold')
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], color="grey", size=9)
        
        plt.title("Audio Feature Fingerprint by Playlist Genre (Radar Chart)", fontsize=16, fontweight='bold', pad=30)
        plt.legend(loc='upper right', bbox_to_anchor=(1.25, 1.1), fontsize=10, title="Genres", frameon=True)
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
        print(f"[Visualizer] Saved Genre Radar Chart to {save_path}")
        return save_path
