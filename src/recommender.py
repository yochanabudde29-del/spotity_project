"""
Music Recommendation Engine Module
Implements Cluster-Aware Content-Based Music Recommendation using Cosine Similarity.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity

VIZ_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "visualizations")

class SpotifyRecommender:
    """
    Content-based music recommendation engine leveraging cluster segmentation and cosine similarity.
    """
    def __init__(self, df: pd.DataFrame, feature_cols: list, output_dir: str = VIZ_DIR):
        self.df = df.reset_index(drop=True)
        self.feature_cols = feature_cols
        self.output_dir = output_dir
        self.feature_matrix = self.df[self.feature_cols].values
        os.makedirs(self.output_dir, exist_ok=True)
        
    def find_song(self, query: str, artist: str = None) -> pd.DataFrame:
        """
        Searches for a song by track name and optional artist substring.
        """
        q = query.lower().strip()
        mask = self.df['track_name'].astype(str).str.lower().str.contains(q, regex=False)
        if artist:
            mask = mask & self.df['track_artist'].astype(str).str.lower().str.contains(artist.lower().strip(), regex=False)
            
        results = self.df[mask]
        return results

    def recommend_by_track_id(self, track_id: str, top_n: int = 5, cluster_filter: bool = True) -> pd.DataFrame:
        """
        Recommends top_n similar tracks given a track_id.
        """
        matches = self.df[self.df['track_id'] == track_id]
        if matches.empty:
            raise ValueError(f"Track ID '{track_id}' not found in dataset.")
            
        seed_idx = matches.index[0]
        return self._recommend_from_index(seed_idx, top_n=top_n, cluster_filter=cluster_filter)

    def recommend_by_name(self, track_name: str, artist: str = None, top_n: int = 5, cluster_filter: bool = True) -> pd.DataFrame:
        """
        Recommends top_n similar tracks given song title and optional artist.
        """
        matches = self.find_song(track_name, artist)
        if matches.empty:
            # Fallback search on title alone
            matches = self.find_song(track_name)
            if matches.empty:
                raise ValueError(f"No songs matching title '{track_name}' found.")
                
        seed_idx = matches.index[0]
        return self._recommend_from_index(seed_idx, top_n=top_n, cluster_filter=cluster_filter)

    def _recommend_from_index(self, seed_idx: int, top_n: int = 5, cluster_filter: bool = True) -> pd.DataFrame:
        """
        Computes cosine similarities and returns top-N recommendations.
        """
        seed_song = self.df.iloc[seed_idx]
        seed_vec = self.feature_matrix[seed_idx].reshape(1, -1)
        seed_cluster = seed_song.get('cluster', None)
        
        # Candidate pool: filter to same cluster if enabled for tighter acoustic coherence
        if cluster_filter and seed_cluster is not None:
            candidate_mask = (self.df['cluster'] == seed_cluster) & (self.df.index != seed_idx)
            candidate_indices = self.df[candidate_mask].index
            if len(candidate_indices) < top_n:
                # If cluster has too few tracks, relax filter to all songs
                candidate_mask = (self.df.index != seed_idx)
                candidate_indices = self.df[candidate_mask].index
        else:
            candidate_mask = (self.df.index != seed_idx)
            candidate_indices = self.df[candidate_mask].index
            
        candidate_matrix = self.feature_matrix[candidate_indices]
        similarities = cosine_similarity(seed_vec, candidate_matrix)[0]
        
        # Sort top N candidates
        top_sub_indices = np.argsort(similarities)[::-1][:top_n]
        best_indices = candidate_indices[top_sub_indices]
        best_scores = similarities[top_sub_indices]
        
        recs = self.df.iloc[best_indices].copy()
        recs['similarity_score'] = np.round(best_scores * 100, 2)
        
        cols_to_show = [
            'track_name', 'track_artist', 'similarity_score', 
            'playlist_genre', 'cluster_name' if 'cluster_name' in recs.columns else 'cluster',
            'track_popularity', 'danceability', 'energy', 'speechiness', 'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo'
        ]
        cols_to_show = [c for c in cols_to_show if c in recs.columns]
        
        return seed_song, recs[cols_to_show]

    def plot_recommendation_comparison(self, seed_song: pd.Series, recs_df: pd.DataFrame, filename: str = "recommendation_sample.png") -> str:
        """
        Generates a comparative radar plot comparing the query track to the top recommended tracks.
        """
        radar_features = ['danceability', 'energy', 'speechiness', 'acousticness', 'liveness', 'valence']
        radar_features = [f for f in radar_features if f in self.df.columns]
        
        num_vars = len(radar_features)
        angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
        angles += angles[:1]
        
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True), dpi=300)
        
        # Plot seed song
        seed_vals = seed_song[radar_features].values.tolist()
        seed_vals += seed_vals[:1]
        ax.plot(angles, seed_vals, color='red', linewidth=3.0, label=f"SEED: {seed_song['track_name'][:20]} ({seed_song['track_artist'][:15]})")
        ax.fill(angles, seed_vals, color='red', alpha=0.25)
        
        # Plot top 3 recommendations
        palette = ['#1DB954', '#3498db', '#9b59b6']
        for i, (_, rec) in enumerate(recs_df.head(3).iterrows()):
            rec_vals = rec[radar_features].values.tolist()
            rec_vals += rec_vals[:1]
            c = palette[i % len(palette)]
            ax.plot(angles, rec_vals, color=c, linewidth=2.0, linestyle='--', label=f"REC #{i+1}: {rec['track_name'][:18]} ({rec['similarity_score']}%)")
            
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([f.capitalize() for f in radar_features], fontsize=11, fontweight='bold')
        ax.set_ylim(0, 1.05)
        
        plt.title(f"Audio Similarity Radar: '{seed_song['track_name']}' vs Recommendations", fontsize=14, fontweight='bold', pad=30)
        plt.legend(loc='upper right', bbox_to_anchor=(1.4, 1.1), fontsize=9, frameon=True)
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
        print(f"[Recommender] Saved recommendation radar comparison to {save_path}")
        return save_path
