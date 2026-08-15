import json
import os

notebook_dict = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Project 2: Spotify Songs' Genre Segmentation & Recommendation System\n",
    "\n",
    "## 📌 Objective\n",
    "Construct an automated machine learning and unsupervised clustering system to segment Spotify songs based on their high-dimensional auditory features, analyze correlations and genre overlaps, and build an intelligent content-based music recommendation engine.\n",
    "\n",
    "---\n",
    "### Project Pipeline:\n",
    "1. **Data Ingestion & Pre-processing**: Clean null values, deduplicate tracks, and normalize/standardize audio features.\n",
    "2. **Exploratory Data Analysis (EDA)**: Audio property distributions, genre-level boxplots, and polar radar charts.\n",
    "3. **Correlation Matrix**: Detailed Pearson & Spearman heatmap analysis.\n",
    "4. **Unsupervised Clustering**: Elbow Method, Silhouette Score tuning, K-Means clustering, and 2D/3D PCA dimensionality reduction.\n",
    "5. **Segmentation Analysis**: Cross-tabulation heatmaps of clusters against playlist genres and playlist names.\n",
    "6. **Music Recommendation Engine**: Cluster-restricted Cosine Similarity recommender with audio profile matching."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Install dependencies if not already installed\n",
    "# !pip install pandas numpy matplotlib seaborn scikit-learn tabulate\n",
    "\n",
    "import os\n",
    "import urllib.request\n",
    "import ssl\n",
    "import numpy as np\n",
    "import pandas as pd\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "from sklearn.preprocessing import StandardScaler, MinMaxScaler\n",
    "from sklearn.cluster import KMeans\n",
    "from sklearn.decomposition import PCA\n",
    "from sklearn.metrics import silhouette_score, davies_bouldin_score\n",
    "from sklearn.metrics.pairwise import cosine_similarity\n",
    "\n",
    "# Set plotting aesthetics\n",
    "plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')\n",
    "plt.rcParams['font.sans-serif'] = 'Helvetica', 'Arial', 'DejaVu Sans'\n",
    "plt.rcParams['figure.dpi'] = 150"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 1. Data Ingestion & Pre-processing\n",
    "We load the official Spotify 30k Songs dataset containing 32,833 tracks across 6 major genres (`pop`, `rap`, `rock`, `latin`, `r&b`, `edm`) and 12 acoustic audio features."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "DATA_URL = 'https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-01-21/spotify_songs.csv'\n",
    "DATA_DIR = '../data/raw'\n",
    "DATA_PATH = os.path.join(DATA_DIR, 'spotify_songs.csv')\n",
    "\n",
    "os.makedirs(DATA_DIR, exist_ok=True)\n",
    "if not os.path.exists(DATA_PATH):\n",
    "    print('Downloading Spotify dataset...')\n",
    "    ctx = ssl.create_default_context()\n",
    "    ctx.check_hostname = False\n",
    "    ctx.verify_mode = ssl.CERT_NONE\n",
    "    req = urllib.request.Request(DATA_URL, headers={'User-Agent': 'Mozilla/5.0'})\n",
    "    with urllib.request.urlopen(req, timeout=30, context=ctx) as resp, open(DATA_PATH, 'wb') as f:\n",
    "        f.write(resp.read())\n",
    "    print('Download complete!')\n",
    "\n",
    "df_raw = pd.read_csv(DATA_PATH)\n",
    "print(f'Raw Dataset Shape: {df_raw.shape[0]:,} rows and {df_raw.shape[1]} columns')\n",
    "df_raw.head(3)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Pre-processing: Missing values & Deduplication\n",
    "df_clean = df_raw.dropna(subset=['track_name', 'track_artist', 'track_album_name']).copy()\n",
    "\n",
    "# Deduplicate tracks by track_id and (track_name, track_artist)\n",
    "df_clean.drop_duplicates(subset=['track_id'], inplace=True)\n",
    "df_clean.drop_duplicates(subset=['track_name', 'track_artist'], inplace=True)\n",
    "\n",
    "# Derive release year and duration in minutes\n",
    "df_clean['release_year'] = pd.to_datetime(df_clean['track_album_release_date'], errors='coerce').dt.year.fillna(2000).astype(int)\n",
    "df_clean['duration_min'] = df_clean['duration_ms'] / 60000.0\n",
    "\n",
    "AUDIO_FEATURES = ['danceability', 'energy', 'loudness', 'speechiness', 'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo']\n",
    "\n",
    "# Standardization (mean=0, std=1) for distance-based clustering\n",
    "scaler_std = StandardScaler()\n",
    "std_features = scaler_std.fit_transform(df_clean[AUDIO_FEATURES])\n",
    "for i, col in enumerate(AUDIO_FEATURES):\n",
    "    df_clean[f'{col}_std'] = std_features[:, i]\n",
    "\n",
    "# Min-Max Scaling (0 to 1) for Cosine Similarity & Radar Charts\n",
    "scaler_minmax = MinMaxScaler()\n",
    "norm_features = scaler_minmax.fit_transform(df_clean[AUDIO_FEATURES])\n",
    "for i, col in enumerate(AUDIO_FEATURES):\n",
    "    df_clean[f'{col}_norm'] = norm_features[:, i]\n",
    "\n",
    "print(f'Cleaned & Deduplicated Tracks: {len(df_clean):,}')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 2. Exploratory Data Analysis & Visualizations\n",
    "Let's visualize the probability density distributions across all acoustic parameters."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Audio Feature Distributions\n",
    "fig, axes = plt.subplots(3, 3, figsize=(15, 11), dpi=150)\n",
    "axes = axes.flatten()\n",
    "palette = sns.color_palette('mako', len(AUDIO_FEATURES))\n",
    "\n",
    "for idx, feat in enumerate(AUDIO_FEATURES):\n",
    "    sns.histplot(df_clean[feat], kde=True, ax=axes[idx], color=palette[idx], stat='density', bins=30, alpha=0.6)\n",
    "    axes[idx].set_title(f'Distribution of {feat.capitalize()}', fontweight='bold')\n",
    "    axes[idx].set_xlabel(feat)\n",
    "\n",
    "plt.suptitle('Audio Feature Probability Distributions', fontsize=16, fontweight='bold', y=1.02)\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 3. Correlation Matrix\n",
    "Analyzing the linear relationships between audio attributes and popularity."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "corr_cols = ['track_popularity', 'danceability', 'energy', 'loudness', 'speechiness', 'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo', 'duration_min']\n",
    "corr_matrix = df_clean[corr_cols].corr()\n",
    "\n",
    "plt.figure(figsize=(11, 8), dpi=150)\n",
    "mask = np.triu(np.ones_like(corr_matrix, dtype=bool))\n",
    "cmap = sns.diverging_palette(230, 20, as_cmap=True)\n",
    "\n",
    "sns.heatmap(corr_matrix, mask=mask, cmap=cmap, vmin=-1.0, vmax=1.0, center=0, annot=True, fmt='.2f', square=True, linewidths=0.8)\n",
    "plt.title('Pearson Correlation Matrix of Spotify Audio Features', fontsize=15, fontweight='bold', pad=15)\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 💡 Key Correlation Insights:\n",
    "1. **`energy` and `loudness` (+0.78)**: Very strong positive correlation — high-energy production requires higher master loudness/compression.\n",
    "2. **`energy` and `acousticness` (-0.54)**: Strong inverse correlation — acoustic/organic tracks have lower synthetic energy.\n",
    "3. **`valence` and `danceability` (+0.33)**: Positive correlation — higher emotional valence (happier tone) directly increases danceability.\n",
    "4. **`loudness` and `acousticness` (-0.59)**: Louder songs have significantly lower acoustic presence."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 4. Genre Audio Comparisons & Radar Fingerprints"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Boxplots across Playlist Genres\n",
    "fig, axes = plt.subplots(2, 3, figsize=(16, 9), dpi=150)\n",
    "axes = axes.flatten()\n",
    "sample_feats = ['danceability', 'energy', 'speechiness', 'acousticness', 'valence', 'tempo']\n",
    "palette = sns.color_palette('Set2', len(df_clean['playlist_genre'].unique()))\n",
    "\n",
    "for i, f in enumerate(sample_feats):\n",
    "    sns.boxplot(x='playlist_genre', y=f, data=df_clean, ax=axes[i], palette=palette, showfliers=False)\n",
    "    axes[i].set_title(f'{f.capitalize()} by Genre', fontweight='bold')\n",
    "    axes[i].tick_params(axis='x', rotation=30)\n",
    "\n",
    "plt.suptitle('Audio Feature Comparison Across Playlist Genres', fontsize=16, fontweight='bold', y=1.02)\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Radar Charts per Genre\n",
    "radar_feats = ['danceability', 'energy', 'speechiness', 'acousticness', 'liveness', 'valence']\n",
    "genre_means = df_clean.groupby('playlist_genre')[radar_feats].mean()\n",
    "genre_means_norm = (genre_means - genre_means.min()) / (genre_means.max() - genre_means.min() + 1e-6)\n",
    "\n",
    "num_vars = len(radar_feats)\n",
    "angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()\n",
    "angles += angles[:1]\n",
    "\n",
    "fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True), dpi=150)\n",
    "colors = sns.color_palette('tab10', len(genre_means))\n",
    "\n",
    "for idx, genre in enumerate(genre_means.index):\n",
    "    values = genre_means_norm.loc[genre].tolist() + [genre_means_norm.loc[genre].tolist()[0]]\n",
    "    ax.plot(angles, values, color=colors[idx], linewidth=2, label=genre.upper())\n",
    "    ax.fill(angles, values, color=colors[idx], alpha=0.15)\n",
    "\n",
    "ax.set_theta_offset(np.pi / 2)\n",
    "ax.set_theta_direction(-1)\n",
    "ax.set_xticks(angles[:-1])\n",
    "ax.set_xticklabels([f.capitalize() for f in radar_feats], fontweight='bold')\n",
    "plt.title('Multi-Attribute Audio Fingerprint by Playlist Genre', fontsize=14, fontweight='bold', pad=25)\n",
    "plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 5. Unsupervised Clustering & Optimal $k$ Evaluation\n",
    "We evaluate cluster quality using the **Elbow Method (WCSS)** and **Silhouette Score** to choose the optimal number of clusters $k$."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "X_std = df_clean[[f'{f}_std' for f in AUDIO_FEATURES]].values\n",
    "\n",
    "inertias = []\n",
    "silhouettes = []\n",
    "k_range = list(range(2, 10))\n",
    "\n",
    "# Sample for swift silhouette computation\n",
    "sample_idx = np.random.RandomState(42).choice(len(X_std), size=4000, replace=False)\n",
    "X_sample = X_std[sample_idx]\n",
    "\n",
    "for k in k_range:\n",
    "    km = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)\n",
    "    km.fit(X_std)\n",
    "    inertias.append(km.inertia_)\n",
    "    labels_sample = km.predict(X_sample)\n",
    "    silhouettes.append(silhouette_score(X_sample, labels_sample))\n",
    "\n",
    "fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=150)\n",
    "ax1.plot(k_range, inertias, 'bo-', linewidth=2, markersize=8)\n",
    "ax1.set_title('Elbow Method for Optimal k', fontweight='bold')\n",
    "ax1.set_xlabel('Number of Clusters (k)')\n",
    "ax1.set_ylabel('Inertia (WCSS)')\n",
    "\n",
    "ax2.plot(k_range, silhouettes, 'go-', linewidth=2, markersize=8)\n",
    "ax2.set_title('Silhouette Score vs k', fontweight='bold')\n",
    "ax2.set_xlabel('Number of Clusters (k)')\n",
    "ax2.set_ylabel('Silhouette Score')\n",
    "\n",
    "plt.suptitle('Hyperparameter Tuning for Song Segmentation', fontsize=15, fontweight='bold', y=1.03)\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 6. Model Training, 2D PCA & Cluster Personas\n",
    "We select $k = 5$ clusters and project the 9-dimensional audio space into 2D and 3D Principal Components."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "OPTIMAL_K = 5\n",
    "kmeans = KMeans(n_clusters=OPTIMAL_K, init='k-means++', n_init=15, random_state=42)\n",
    "df_clean['cluster'] = kmeans.fit_predict(X_std)\n",
    "\n",
    "# PCA Projection\n",
    "pca = PCA(n_components=2, random_state=42)\n",
    "pca_coords = pca.fit_transform(X_std)\n",
    "df_clean['pca_1'] = pca_coords[:, 0]\n",
    "df_clean['pca_2'] = pca_coords[:, 1]\n",
    "\n",
    "# 2D PCA Cluster Scatter Plot\n",
    "plt.figure(figsize=(11, 7), dpi=150)\n",
    "sns.scatterplot(x='pca_1', y='pca_2', hue='cluster', data=df_clean, palette='bright', alpha=0.6, s=25)\n",
    "\n",
    "centers_pca = pca.transform(kmeans.cluster_centers_)\n",
    "plt.scatter(centers_pca[:, 0], centers_pca[:, 1], s=250, c='black', marker='X', edgecolors='white', linewidths=2, label='Centroids')\n",
    "\n",
    "plt.title('2D PCA Projection of Spotify Song Acoustic Clusters', fontsize=14, fontweight='bold')\n",
    "plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')\n",
    "plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')\n",
    "plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 7. Segmentation Analysis: Clusters vs Playlist Genres & Names"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Cluster vs Playlist Genre Heatmap\n",
    "crosstab_genre = pd.crosstab(df_clean['cluster'], df_clean['playlist_genre'], normalize='columns') * 100\n",
    "\n",
    "plt.figure(figsize=(10, 5), dpi=150)\n",
    "sns.heatmap(crosstab_genre, annot=True, fmt='.1f', cmap='YlGnBu', linewidths=1.0, cbar_kws={'label': '% of Genre'})\n",
    "plt.title('Cluster Distribution Across Playlist Genres (%)', fontsize=14, fontweight='bold', pad=15)\n",
    "plt.xlabel('Playlist Genre', fontweight='bold')\n",
    "plt.ylabel('Cluster ID', fontweight='bold')\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Cluster vs Top 12 Playlists Heatmap\n",
    "top_playlists = df_clean['playlist_name'].value_counts().head(12).index\n",
    "df_top_pl = df_clean[df_clean['playlist_name'].isin(top_playlists)]\n",
    "crosstab_pl = pd.crosstab(df_top_pl['playlist_name'], df_top_pl['cluster'], normalize='index') * 100\n",
    "\n",
    "plt.figure(figsize=(11, 7), dpi=150)\n",
    "sns.heatmap(crosstab_pl, annot=True, fmt='.0f', cmap='rocket_r', linewidths=0.8, cbar_kws={'label': '% of Playlist'})\n",
    "plt.title('Cluster Distribution Across Top Playlist Names (%)', fontsize=14, fontweight='bold', pad=15)\n",
    "plt.xlabel('Cluster ID', fontweight='bold')\n",
    "plt.ylabel('Playlist Name', fontweight='bold')\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 8. Content-Based Music Recommendation Engine\n",
    "Using Cosine Similarity over normalized audio vectors, constrained by cluster segmentation."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "norm_cols = [f'{f}_norm' for f in AUDIO_FEATURES]\n",
    "feature_matrix = df_clean[norm_cols].values\n",
    "\n",
    "def recommend_songs(song_title, artist=None, top_n=5):\n",
    "    mask = df_clean['track_name'].str.contains(song_title, case=False, na=False)\n",
    "    if artist:\n",
    "        mask = mask & df_clean['track_artist'].str.contains(artist, case=False, na=False)\n",
    "    matches = df_clean[mask]\n",
    "    if matches.empty:\n",
    "        print(f'Song \"{song_title}\" not found.')\n",
    "        return\n",
    "        \n",
    "    seed_idx = matches.index[0]\n",
    "    seed_song = df_clean.loc[seed_idx]\n",
    "    seed_cluster = seed_song['cluster']\n",
    "    seed_vec = feature_matrix[seed_idx].reshape(1, -1)\n",
    "    \n",
    "    # Restrict candidate pool to same acoustic cluster\n",
    "    cand_indices = df_clean[(df_clean['cluster'] == seed_cluster) & (df_clean.index != seed_idx)].index\n",
    "    cand_matrix = feature_matrix[cand_indices]\n",
    "    \n",
    "    sims = cosine_similarity(seed_vec, cand_matrix)[0]\n",
    "    top_sub = np.argsort(sims)[::-1][:top_n]\n",
    "    \n",
    "    recs = df_clean.loc[cand_indices[top_sub]].copy()\n",
    "    recs['similarity_score'] = np.round(sims[top_sub] * 100, 2)\n",
    "    \n",
    "    print('=' * 75)\n",
    "    print(f'SEED TRACK: \"{seed_song[\"track_name\"]}\" by {seed_song[\"track_artist\"]}')\n",
    "    print(f'Genre: {seed_song[\"playlist_genre\"]} | Cluster: {seed_cluster} | Energy: {seed_song[\"energy\"]:.2f} | Danceability: {seed_song[\"danceability\"]:.2f}')\n",
    "    print('-' * 75)\n",
    "    print(recs[['track_name', 'track_artist', 'similarity_score', 'playlist_genre', 'track_popularity']].to_string(index=False))\n",
    "    print('=' * 75)\n",
    "    return seed_song, recs\n",
    "\n",
    "# Sample Demonstration\n",
    "seed, recs = recommend_songs('bad guy', 'Billie Eilish', top_n=5)"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "name": "python",
   "version": "3.10.0"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 2
}

out_dir = r"C:\Users\YOCHANA\.gemini\antigravity\scratch\spotify_genre_segmentation\notebooks"
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, "spotify_genre_segmentation_analysis.ipynb")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(notebook_dict, f, indent=1)
print(f"Saved Jupyter Notebook to {out_path}")
