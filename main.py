"""
Spotify Songs' Genre Segmentation and Recommendation Pipeline
End-to-End Orchestration Script
"""

import os
import sys
import pandas as pd
import numpy as np

# Add src to python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import load_raw_data
from src.preprocessor import SpotifyPreprocessor, CORE_NUMERIC_FEATURES
from src.eda_visualizer import SpotifyVisualizer
from src.clusterer import SpotifyClusterer
from src.recommender import SpotifyRecommender

def main():
    print("=" * 80)
    print("      SPOTIFY SONGS' GENRE SEGMENTATION & RECOMMENDATION PIPELINE      ")
    print("=" * 80)
    
    # ---------------------------------------------------------
    # STEP 1: Data Ingestion & Preprocessing
    # ---------------------------------------------------------
    print("\n>>> STEP 1: Data Ingestion & Preprocessing")
    raw_df = load_raw_data()
    
    preprocessor = SpotifyPreprocessor(audio_features=CORE_NUMERIC_FEATURES)
    cleaned_df = preprocessor.clean_data(raw_df, drop_duplicates=True)
    
    std_matrix, minmax_matrix, full_df = preprocessor.fit_transform_features(cleaned_df)
    preprocessor.save_processed_data(full_df)
    
    # ---------------------------------------------------------
    # STEP 2: Exploratory Data Analysis & Visualizations
    # ---------------------------------------------------------
    print("\n>>> STEP 2: Exploratory Data Analysis & Visualizations")
    viz = SpotifyVisualizer()
    
    print("1. Generating Correlation Matrix Heatmap...")
    viz.plot_correlation_matrix(full_df)
    
    print("2. Generating Audio Feature Distributions...")
    viz.plot_feature_distributions(full_df)
    
    print("3. Generating Genre Boxplots...")
    viz.plot_genre_audio_boxplots(full_df)
    
    print("4. Generating Genre Audio Radar Profiles...")
    viz.plot_genre_radar_profiles(full_df)
    
    # ---------------------------------------------------------
    # STEP 3: Clustering & Genre/Playlist Segmentation
    # ---------------------------------------------------------
    print("\n>>> STEP 3: Unsupervised Clustering & Segmentation")
    clusterer = SpotifyClusterer(n_clusters=5, random_state=42)
    
    # Hyperparameter tuning (Elbow & Silhouette)
    clusterer.evaluate_optimal_k(std_matrix, k_range=range(2, 10), sample_size=4000)
    
    # Fit KMeans model on standardized features
    std_feature_cols = [f"{f}_std" for f in CORE_NUMERIC_FEATURES]
    norm_feature_cols = [f"{f}_norm" for f in CORE_NUMERIC_FEATURES]
    
    clustered_df = clusterer.fit_predict(std_matrix, full_df, CORE_NUMERIC_FEATURES)
    preprocessor.save_processed_data(clustered_df)
    
    print("Generating Cluster PCA 2D Scatter Projection...")
    clusterer.plot_pca_clusters_2d(clustered_df)
    
    print("Generating Cluster vs Playlist Genre Heatmap...")
    clusterer.plot_cluster_genre_heatmap(clustered_df)
    
    print("Generating Cluster vs Playlist Names Heatmap...")
    clusterer.plot_cluster_playlist_heatmap(clustered_df, top_n_playlists=15)
    
    print("Generating Cluster Radar Profiles...")
    clusterer.plot_cluster_radar_profiles(clustered_df, CORE_NUMERIC_FEATURES)
    
    # ---------------------------------------------------------
    # STEP 4: Music Recommendation Engine Evaluation
    # ---------------------------------------------------------
    print("\n>>> STEP 4: Music Recommendation Engine Demonstration")
    recommender = SpotifyRecommender(clustered_df, feature_cols=norm_feature_cols)
    
    sample_queries = [
        ("bad guy", "Billie Eilish"),
        ("Shape of You", "Ed Sheeran"),
        ("God's Plan", "Drake"),
        ("In The End", "Linkin Park"),
        ("Titanium", "David Guetta")
    ]
    
    for title, artist in sample_queries:
        try:
            print(f"\n=======================================================")
            print(f"QUERY: '{title}' by {artist}")
            seed_song, recs = recommender.recommend_by_name(title, artist, top_n=5)
            print(f"Assigned Cluster: {seed_song.get('cluster_name', seed_song.get('cluster'))}")
            print(f"Genre: {seed_song.get('playlist_genre')} | Energy: {seed_song.get('energy'):.2f} | Danceability: {seed_song.get('danceability'):.2f} | Valence: {seed_song.get('valence'):.2f}")
            print("-" * 55)
            print(recs[['track_name', 'track_artist', 'similarity_score', 'playlist_genre', 'track_popularity']].to_string(index=False))
            
            # Generate sample radar plot for sample queries
            if title == "bad guy":
                viz_path = recommender.plot_recommendation_comparison(seed_song, recs, filename="recommendation_sample.png")
        except Exception as e:
            print(f"Could not recommend for '{title}': {e}")
            
    print("\n" + "=" * 80)
    print("Pipeline Execution Completed Successfully!")
    print(f"All visualizations saved in: {os.path.abspath(viz.output_dir)}")
    print("=" * 80)

if __name__ == "__main__":
    main()
