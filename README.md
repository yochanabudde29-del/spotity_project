# Spotify Songs' Genre Segmentation & Music Recommendation System

An end-to-end Machine Learning and Unsupervised Clustering pipeline that segments 32,000+ Spotify songs based on their acoustic features, visualizes multi-dimensional genre fingerprints, and delivers a content-based music recommendation engine.

---

## 🌟 Key Features

1. **Automated Data Pipeline & Preprocessing**:
   - Ingests the canonical **Spotify 30k Songs Dataset** (32,833 tracks).
   - Handles missing metadata, deduplicates tracks across duplicate playlist entries.
   - Dual-scaling with `StandardScaler` (for PCA / K-Means distance metrics) and `MinMaxScaler` (for radar charts and cosine similarity calculations).
   - Derives release years and duration in minutes.

2. **Exploratory Data Analysis & Visualizations**:
   - **Correlation Heatmap**: Visualizes linear dependencies across all 12 audio properties.
   - **Univariate Distributions**: Probability density curves and histograms across audio features.
   - **Genre Boxplots**: Comparative acoustic distributions across 6 parent genres (`pop`, `rap`, `rock`, `r&b`, `edm`, `latin`).
   - **Multi-Genre Radar Profiles**: High-dimensional audio fingerprints per genre.

3. **Unsupervised Clustering & Segmentation**:
   - **Hyperparameter Optimization**: Evaluates Elbow Method (Inertia/WCSS) and Silhouette Scores across \(k = 2 \dots 10\).
   - **Dimensionality Reduction**: 2D and 3D PCA projection explaining feature variance.
   - **Cluster Personas**: Assigns intuitive archetype labels based on centroid audio properties (e.g. *High Energy / Club*, *Acoustic / Chill*, *Lyrical / Rap Vibes*).
   - **Segment Validation**: Cross-tabulation heatmaps against ground-truth `playlist_genre` and top `playlist_name` categories.

4. **Content-Based Music Recommendation Engine**:
   - Computes **Cosine Similarity** over standardized feature vectors.
   - Cluster-aware candidate filtering ensuring acoustic coherence while discovering cross-genre matches.
   - Radar plot visualizer comparing query seed tracks against recommended tracks.

5. **Interactive Web Dashboard**:
   - Standalone web interface powered by Python standard library server and modern JS/CSS.
   - Live song search, genre filters, interactive Chart.js radar visualizer, and instant top-5 recommendation generation.

---

## 📁 Directory Structure

```
spotify_genre_segmentation/
├── data/
│   ├── raw/
│   │   └── spotify_songs.csv           # Raw 30k Spotify tracks
│   └── processed/
│       └── spotify_cleaned.csv         # Cleaned and scaled dataset
├── src/
│   ├── __init__.py
│   ├── data_loader.py                  # Auto-download and ingestion
│   ├── preprocessor.py                 # Cleaning, deduplication, StandardScaler & MinMax
│   ├── eda_visualizer.py               # Publication-grade matplotlib/seaborn plots
│   ├── clusterer.py                    # Elbow/Silhouette, PCA, K-Means, Heatmaps
│   └── recommender.py                  # Cluster-aware Cosine Similarity engine
├── visualizations/                     # High-resolution exported figures
│   ├── correlation_matrix.png
│   ├── audio_feature_distributions.png
│   ├── genre_audio_boxplots.png
│   ├── genre_radar_profiles.png
│   ├── elbow_silhouette_curve.png
│   ├── cluster_pca_2d.png
│   ├── cluster_genre_heatmap.png
│   ├── cluster_playlist_heatmap.png
│   ├── cluster_radar_profiles.png
│   └── recommendation_sample.png
├── main.py                             # Complete end-to-end automated runner
├── app.py                              # Interactive web application
├── requirements.txt                    # Project dependencies
└── README.md                           # Documentation
```

---

## 🚀 Quickstart Guide

### 1. Installation

Install required data science packages:

```bash
pip install -r requirements.txt
```

### 2. Run the Complete Pipeline

Run the automated pipeline to clean data, train models, generate all visual plots, and display sample recommendations:

```bash
python main.py
```

### 3. Launch Interactive Dashboard

Launch the interactive web UI:

```bash
python app.py
```
Open your browser and navigate to: **`http://localhost:8000`**

---

## 📊 Key Findings & Insights

1. **Audio Feature Correlations**:
   - **Loudness & Energy** show a strong positive correlation (\(r \approx +0.78\)). Louder tracks are universally engineered with higher acoustic compression and energetic frequencies.
   - **Acousticness & Energy** exhibit a strong negative correlation (\(r \approx -0.54\)). Acoustic and organic instrumentation inversely correlates with synthesized, club-ready energy.
   - **Valence & Danceability** share moderate positive correlation (\(r \approx +0.33\)), indicating happier/euphoric tracks encourage movement.

2. **Genre Fingerprints**:
   - **EDM**: Highest average energy and loudness, minimal acousticness.
   - **Rap / Hip-Hop**: Highest speechiness and danceability with lower acoustic presence.
   - **R&B**: Highest acousticness and lower tempo, prioritizing warm vocals and basslines.
   - **Rock**: High energy with natural instrument balance, distinct low danceability compared to pop.

3. **Segmentation vs Playlists**:
   - While playlists often group tracks by curated context, unsupervised acoustic clustering segments tracks into pure sonic profiles that transcend playlist naming, enabling superior cross-genre recommendations.
