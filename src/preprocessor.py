"""
Data Preprocessing and Feature Engineering Module
Cleans missing records, handles duplicates, derives new features, and standardizes audio features.
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler

AUDIO_FEATURES = [
    'danceability', 'energy', 'key', 'loudness', 'mode', 
    'speechiness', 'acousticness', 'instrumentalness', 
    'liveness', 'valence', 'tempo'
]

CORE_NUMERIC_FEATURES = [
    'danceability', 'energy', 'loudness', 'speechiness',
    'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo'
]

PROCESSED_DATA_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "data", "processed", "spotify_cleaned.csv"
)

class SpotifyPreprocessor:
    """
    Data cleaning, feature transformation, and scaling pipeline for Spotify song audio data.
    """
    def __init__(self, audio_features=None):
        self.audio_features = audio_features or CORE_NUMERIC_FEATURES
        self.scaler_standard = StandardScaler()
        self.scaler_minmax = MinMaxScaler()
        self.is_fitted = False
        
    def clean_data(self, df: pd.DataFrame, drop_duplicates: bool = True) -> pd.DataFrame:
        """
        Cleans missing values, formats columns, and removes duplicate entries.
        """
        df_clean = df.copy()
        
        # 1. Inspect and drop missing values in crucial metadata
        initial_count = len(df_clean)
        missing_summary = df_clean.isnull().sum()
        print("[Preprocessor] Missing values per column before cleaning:")
        for col, count in missing_summary[missing_summary > 0].items():
            print(f"   - {col}: {count} missing")
            
        df_clean.dropna(subset=['track_name', 'track_artist', 'track_album_name'] + self.audio_features, inplace=True)
        
        # 2. Convert track_album_release_date to release_year
        if 'track_album_release_date' in df_clean.columns:
            df_clean['release_year'] = pd.to_datetime(
                df_clean['track_album_release_date'], errors='coerce'
            ).dt.year
            # Fallback for 4-digit strings if date parser yielded NaT
            mask = df_clean['release_year'].isna() & df_clean['track_album_release_date'].astype(str).str.match(r'^\d{4}')
            df_clean.loc[mask, 'release_year'] = df_clean.loc[mask, 'track_album_release_date'].astype(str).str[:4].astype(float)
            df_clean['release_year'] = df_clean['release_year'].fillna(2000).astype(int)
            
        # 3. Duration conversion
        if 'duration_ms' in df_clean.columns:
            df_clean['duration_min'] = df_clean['duration_ms'] / 60000.0
            
        # 4. Deduplication
        if drop_duplicates:
            # We preserve the first occurrence per unique track_id or (track_name, track_artist)
            df_clean.drop_duplicates(subset=['track_id'], keep='first', inplace=True)
            df_clean.drop_duplicates(subset=['track_name', 'track_artist'], keep='first', inplace=True)
            
        print(f"[Preprocessor] Cleaned dataset: {len(df_clean):,} unique songs (filtered from {initial_count:,})")
        return df_clean.reset_index(drop=True)
    
    def fit_transform_features(self, df: pd.DataFrame) -> tuple:
        """
        Scales audio features using StandardScaler (for clustering/PCA) 
        and MinMaxScaler (for radar charts and cosine similarity).
        
        Returns:
            (scaled_standard_df, scaled_minmax_df, transformed_df)
        """
        features_to_scale = [f for f in self.audio_features if f in df.columns]
        
        # Standard Scaling (mean=0, std=1)
        standard_matrix = self.scaler_standard.fit_transform(df[features_to_scale])
        scaled_standard_df = pd.DataFrame(
            standard_matrix, 
            columns=[f"{f}_std" for f in features_to_scale],
            index=df.index
        )
        
        # MinMax Scaling (0 to 1 range)
        minmax_matrix = self.scaler_minmax.fit_transform(df[features_to_scale])
        scaled_minmax_df = pd.DataFrame(
            minmax_matrix,
            columns=[f"{f}_norm" for f in features_to_scale],
            index=df.index
        )
        
        self.is_fitted = True
        
        # Combine into complete transformed dataframe
        transformed_df = pd.concat([df, scaled_standard_df, scaled_minmax_df], axis=1)
        
        return standard_matrix, minmax_matrix, transformed_df

    def save_processed_data(self, df: pd.DataFrame, out_path: str = PROCESSED_DATA_PATH) -> str:
        """
        Saves the processed dataset to disk.
        """
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        df.to_csv(out_path, index=False)
        print(f"[Preprocessor] Saved processed data to {out_path}")
        return out_path
