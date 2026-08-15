import os
import sys

# Prevent joblib wmic core detection warning on Windows 11
os.environ["LOKY_MAX_CPU_COUNT"] = "4"

import json
import urllib.parse
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
import pandas as pd
import numpy as np

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import load_raw_data
from src.preprocessor import SpotifyPreprocessor, CORE_NUMERIC_FEATURES, PROCESSED_DATA_PATH
from src.clusterer import SpotifyClusterer
from src.recommender import SpotifyRecommender

PORT = int(os.environ.get('PORT', 8000))
DATASET = None
RECOMMENDER = None
CLUSTERER = None

def initialize_app_data():
    global DATASET, RECOMMENDER, CLUSTERER
    print("[App] Initializing Spotify segmentation model & recommendation system...")
    
    std_cols = [f"{f}_std" for f in CORE_NUMERIC_FEATURES]
    norm_cols = [f"{f}_norm" for f in CORE_NUMERIC_FEATURES]
    
    if os.path.exists(PROCESSED_DATA_PATH):
        df = pd.read_csv(PROCESSED_DATA_PATH)
        if 'cluster' not in df.columns or f"{CORE_NUMERIC_FEATURES[0]}_std" not in df.columns:
            preprocessor = SpotifyPreprocessor(CORE_NUMERIC_FEATURES)
            cleaned_df = preprocessor.clean_data(df)
            std_mat, _, df = preprocessor.fit_transform_features(cleaned_df)
            CLUSTERER = SpotifyClusterer(n_clusters=5, random_state=42)
            df = CLUSTERER.fit_predict(std_mat, df, CORE_NUMERIC_FEATURES)
            preprocessor.save_processed_data(df)
    else:
        raw_df = load_raw_data()
        preprocessor = SpotifyPreprocessor(CORE_NUMERIC_FEATURES)
        cleaned_df = preprocessor.clean_data(raw_df)
        std_mat, _, df = preprocessor.fit_transform_features(cleaned_df)
        CLUSTERER = SpotifyClusterer(n_clusters=5, random_state=42)
        df = CLUSTERER.fit_predict(std_mat, df, CORE_NUMERIC_FEATURES)
        preprocessor.save_processed_data(df)
        
    DATASET = df
    RECOMMENDER = SpotifyRecommender(DATASET, feature_cols=norm_cols)
    print(f"[App] Successfully loaded {len(DATASET):,} tracks into recommendation engine.")

class SpotifyRequestHandler(SimpleHTTPRequestHandler):
    def do_GET(self):
        parsed_url = urllib.parse.urlparse(self.path)
        path = parsed_url.path
        query_params = urllib.parse.parse_qs(parsed_url.query)
        
        # API Routes
        if path == "/api/stats":
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            stats = {
                "total_tracks": len(DATASET),
                "genres": DATASET['playlist_genre'].value_counts().to_dict() if 'playlist_genre' in DATASET.columns else {},
                "clusters": DATASET['cluster'].value_counts().to_dict() if 'cluster' in DATASET.columns else {},
                "features": CORE_NUMERIC_FEATURES
            }
            self.wfile.write(json.dumps(stats).encode('utf-8'))
            return
            
        elif path == "/api/search":
            q = query_params.get('q', [''])[0]
            genre = query_params.get('genre', [''])[0]
            cluster = query_params.get('cluster', [''])[0]
            
            results_df = DATASET
            if q:
                mask = results_df['track_name'].astype(str).str.contains(q, case=False, na=False) | \
                       results_df['track_artist'].astype(str).str.contains(q, case=False, na=False)
                results_df = results_df[mask]
                
            if genre and genre != "all":
                results_df = results_df[results_df['playlist_genre'] == genre]
                
            if cluster and cluster != "all":
                results_df = results_df[results_df['cluster'] == int(cluster)]
                
            top_matches = results_df.head(20)[[
                'track_id', 'track_name', 'track_artist', 'playlist_genre', 
                'cluster', 'track_popularity', 'danceability', 'energy', 'valence', 'tempo'
            ]].to_dict(orient='records')
            
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(top_matches).encode('utf-8'))
            return
            
        elif path == "/api/recommend":
            track_id = query_params.get('track_id', [''])[0]
            cluster_filter = query_params.get('cluster_filter', ['true'])[0].lower() == 'true'
            top_n = int(query_params.get('top_n', [6])[0])
            
            try:
                seed_song, recs_df = RECOMMENDER.recommend_by_track_id(track_id, top_n=top_n, cluster_filter=cluster_filter)
                
                response = {
                    "seed": seed_song[[
                        'track_id', 'track_name', 'track_artist', 'playlist_genre', 'cluster',
                        'track_popularity', 'danceability', 'energy', 'speechiness', 'acousticness', 'liveness', 'valence', 'tempo'
                    ]].to_dict(),
                    "recommendations": recs_df.to_dict(orient='records')
                }
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps(response).encode('utf-8'))
            except Exception as e:
                self.send_response(400)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode('utf-8'))
            return
            
        elif path == "/" or path == "/index.html":
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.end_headers()
            html_content = get_frontend_html()
            self.wfile.write(html_content.encode('utf-8'))
            return
            
        # Serve static visualization files
        elif path.startswith("/visualizations/"):
            file_name = os.path.basename(path)
            file_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "visualizations", file_name)
            if os.path.exists(file_path):
                try:
                    with open(file_path, 'rb') as f:
                        content = f.read()
                    self.send_response(200)
                    self.send_header('Content-Type', 'image/png')
                    self.send_header('Content-Length', str(len(content)))
                    self.send_header('Cache-Control', 'no-cache, no-store, must-revalidate')
                    self.end_headers()
                    self.wfile.write(content)
                    self.wfile.flush()
                except Exception as err:
                    print(f"[App] Error serving {file_name}: {err}")
                return
            else:
                self.send_error(404, f"Visualization {file_name} not found")
                return
                
        # Default fallback
        self.send_error(404, "File Not Found")

def get_frontend_html():
    return """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Spotify Songs' Genre Segmentation & Recommender</title>
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        :root {
            --bg: #090d16;
            --surface: #121826;
            --surface-hover: #1b2337;
            --border: #232d42;
            --spotify-green: #1db954;
            --spotify-green-hover: #1ed760;
            --accent-blue: #38bdf8;
            --accent-purple: #a855f7;
            --text-primary: #f8fafc;
            --text-secondary: #94a3b8;
            --text-muted: #64748b;
        }
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            background: var(--bg);
            color: var(--text-primary);
            line-height: 1.5;
            padding-bottom: 60px;
        }
        header {
            background: linear-gradient(180deg, #182238 0%, var(--bg) 100%);
            border-bottom: 1px solid var(--border);
            padding: 36px 32px 28px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 20px;
        }
        .brand {
            display: flex;
            align-items: center;
            gap: 16px;
        }
        .brand-logo {
            width: 48px;
            height: 48px;
            background: var(--spotify-green);
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 26px;
            font-weight: 800;
            color: #000;
            box-shadow: 0 0 24px rgba(29, 185, 84, 0.4);
        }
        h1 { font-size: 24px; font-weight: 800; letter-spacing: -0.5px; }
        .subtitle { color: var(--text-secondary); font-size: 14px; margin-top: 2px; }
        
        .container {
            max-width: 1380px;
            margin: 0 auto;
            padding: 32px 24px;
        }
        .grid-stats {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
            gap: 18px;
            margin-bottom: 32px;
        }
        .stat-card {
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 20px 24px;
            transition: transform 0.2s, border-color 0.2s;
        }
        .stat-card:hover {
            transform: translateY(-2px);
            border-color: #334155;
        }
        .stat-label { color: var(--text-secondary); font-size: 13px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; }
        .stat-value { font-size: 28px; font-weight: 800; color: var(--text-primary); margin-top: 6px; }
        
        /* Tabs */
        .tabs {
            display: flex;
            gap: 10px;
            border-bottom: 1px solid var(--border);
            margin-bottom: 28px;
        }
        .tab-btn {
            background: transparent;
            border: none;
            color: var(--text-secondary);
            font-family: inherit;
            font-size: 15px;
            font-weight: 600;
            padding: 12px 20px;
            cursor: pointer;
            border-bottom: 3px solid transparent;
            transition: all 0.2s;
        }
        .tab-btn.active {
            color: var(--spotify-green);
            border-bottom-color: var(--spotify-green);
        }
        .tab-content { display: none; }
        .tab-content.active { display: block; }
        
        /* Interactive Recommender Layout */
        .recommender-layout {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 28px;
        }
        @media (max-width: 1024px) {
            .recommender-layout { grid-template-columns: 1fr; }
        }
        
        .panel {
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 26px;
        }
        .panel-title {
            font-size: 18px;
            font-weight: 700;
            margin-bottom: 18px;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        
        .search-box {
            display: flex;
            gap: 12px;
            margin-bottom: 20px;
        }
        input[type="text"], select {
            background: #0d121f;
            border: 1px solid var(--border);
            color: var(--text-primary);
            padding: 12px 16px;
            border-radius: 10px;
            font-size: 14px;
            font-family: inherit;
            outline: none;
            transition: border-color 0.2s;
        }
        input[type="text"] { flex: 1; }
        input[type="text"]:focus, select:focus { border-color: var(--spotify-green); }
        
        button.btn-primary {
            background: var(--spotify-green);
            color: #000;
            border: none;
            padding: 12px 22px;
            border-radius: 10px;
            font-weight: 700;
            font-size: 14px;
            cursor: pointer;
            transition: background 0.2s, transform 0.1s;
        }
        button.btn-primary:hover {
            background: var(--spotify-green-hover);
            transform: scale(1.02);
        }
        
        .song-list {
            max-height: 480px;
            overflow-y: auto;
            display: flex;
            flex-direction: column;
            gap: 10px;
        }
        .song-item {
            background: #0d121f;
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 14px 18px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            cursor: pointer;
            transition: all 0.2s;
        }
        .song-item:hover, .song-item.selected {
            border-color: var(--spotify-green);
            background: #151d30;
        }
        .song-item.selected {
            box-shadow: 0 0 12px rgba(29, 185, 84, 0.2);
        }
        .song-info { flex: 1; }
        .song-title { font-weight: 700; font-size: 15px; }
        .song-artist { color: var(--text-secondary); font-size: 13px; }
        .badge {
            font-size: 11px;
            font-weight: 700;
            padding: 4px 8px;
            border-radius: 6px;
            background: #1e293b;
            color: #cbd5e1;
            text-transform: uppercase;
        }
        .badge-green { background: rgba(29, 185, 84, 0.15); color: var(--spotify-green); border: 1px solid rgba(29, 185, 84, 0.3); }
        .badge-blue { background: rgba(56, 189, 248, 0.15); color: var(--accent-blue); border: 1px solid rgba(56, 189, 248, 0.3); }
        
        /* Recommendation Results Cards */
        .recs-grid {
            display: flex;
            flex-direction: column;
            gap: 12px;
            margin-top: 18px;
        }
        .rec-card {
            background: #0d121f;
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 16px 20px;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        .score-pill {
            font-size: 14px;
            font-weight: 800;
            color: var(--spotify-green);
            background: rgba(29, 185, 84, 0.15);
            padding: 6px 12px;
            border-radius: 20px;
        }
        
        /* Visual Gallery */
        .gallery-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(480px, 1fr));
            gap: 24px;
        }
        .gallery-card {
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 14px;
            overflow: hidden;
        }
        .gallery-card img {
            width: 100%;
            height: auto;
            display: block;
            background: #fff;
        }
        .gallery-caption {
            padding: 16px 20px;
        }
        .gallery-caption h4 { font-size: 15px; font-weight: 700; }
        .gallery-caption p { color: var(--text-secondary); font-size: 13px; margin-top: 4px; }
        
        .radar-container {
            position: relative;
            height: 380px;
            width: 100%;
            margin-top: 14px;
        }
    </style>
</head>
<body>

    <header>
        <div class="brand">
            <div class="brand-logo">♫</div>
            <div>
                <h1>Spotify Songs’ Genre Segmentation & Recommender</h1>
                <div class="subtitle">Unsupervised Cluster Segmentation & Audio Feature Matching</div>
            </div>
        </div>
        <div style="display: flex; gap: 10px;">
            <span class="badge badge-green">32k Tracks Dataset</span>
            <span class="badge badge-blue">K-Means + PCA</span>
        </div>
    </header>

    <div class="container">
        <!-- Quick Stats -->
        <div class="grid-stats" id="statsGrid">
            <div class="stat-card">
                <div class="stat-label">Total Songs Processed</div>
                <div class="stat-value" id="statTracks">32,833</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Playlist Genres</div>
                <div class="stat-value" id="statGenres">6 Main Genres</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Optimal Clusters (k)</div>
                <div class="stat-value" id="statClusters">5 Acoustic Segments</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Model Architecture</div>
                <div class="stat-value" style="font-size: 20px;">PCA + Cosine Similarity</div>
            </div>
        </div>

        <!-- Navigation Tabs -->
        <div class="tabs">
            <button class="tab-btn active" onclick="switchTab('recommender')">Live Recommendation Engine</button>
            <button class="tab-btn" onclick="switchTab('visualizations')">EDA & Clustering Visualizations</button>
            <button class="tab-btn" onclick="switchTab('dataset')">Song Explorer</button>
        </div>

        <!-- TAB 1: RECOMMENDER -->
        <div id="tab-recommender" class="tab-content active">
            <div class="recommender-layout">
                <!-- Left: Query & Search -->
                <div class="panel">
                    <div class="panel-title">
                        <span>1. Select or Search Seed Song</span>
                    </div>
                    <div class="search-box">
                        <input type="text" id="searchInput" placeholder="Search track or artist (e.g. Billie Eilish, Drake, Queen)..." value="bad guy">
                        <button class="btn-primary" onclick="searchSongs()">Search</button>
                    </div>
                    <div class="song-list" id="searchSongList">
                        <!-- Populated dynamically -->
                    </div>
                </div>

                <!-- Right: Recommendation Output & Audio Radar -->
                <div class="panel">
                    <div class="panel-title">
                        <span>2. Acoustic Profile & Recommendations</span>
                        <span class="badge badge-green" id="selectedClusterBadge">Select a song</span>
                    </div>
                    <div id="radarSection" style="display: none;">
                        <div class="radar-container">
                            <canvas id="radarChart"></canvas>
                        </div>
                    </div>
                    <div class="recs-grid" id="recsGrid">
                        <p style="color: var(--text-secondary); text-align: center; padding: 40px;">Select a song on the left to compute acoustic cosine recommendations.</p>
                    </div>
                </div>
            </div>
        </div>

        <!-- TAB 2: VISUALIZATIONS -->
        <div id="tab-visualizations" class="tab-content">
            <div class="gallery-grid">
                <div class="gallery-card">
                    <img src="/visualizations/correlation_matrix.png?v=2" alt="Correlation Matrix">
                    <div class="gallery-caption">
                        <h4>Audio Features Correlation Matrix</h4>
                        <p>High positive correlation between energy & loudness (+0.78); negative correlation between energy & acousticness (-0.54).</p>
                    </div>
                </div>
                <div class="gallery-card">
                    <img src="/visualizations/cluster_pca_2d.png?v=2" alt="PCA Clusters">
                    <div class="gallery-caption">
                        <h4>2D Principal Component Projection (Clusters & Centroids)</h4>
                        <p>Dimensionality reduction projecting 9 audio dimensions into 2D PCA coordinate space with cluster centroids.</p>
                    </div>
                </div>
                <div class="gallery-card">
                    <img src="/visualizations/cluster_genre_heatmap.png?v=2" alt="Cluster Genre Heatmap">
                    <div class="gallery-caption">
                        <h4>Cluster vs Playlist Genre Heatmap (%)</h4>
                        <p>Cross-tabulation showing how acoustic clusters segment across Rap, EDM, Rock, Pop, R&B, and Latin.</p>
                    </div>
                </div>
                <div class="gallery-card">
                    <img src="/visualizations/cluster_playlist_heatmap.png?v=2" alt="Cluster Playlist Heatmap">
                    <div class="gallery-caption">
                        <h4>Cluster vs Top Playlist Names Heatmap (%)</h4>
                        <p>Composition matrix of top playlists distributed across acoustic cluster personas.</p>
                    </div>
                </div>
                <div class="gallery-card">
                    <img src="/visualizations/genre_radar_profiles.png?v=2" alt="Genre Radar Profiles">
                    <div class="gallery-caption">
                        <h4>Genre Audio Fingerprints (Radar Charts)</h4>
                        <p>Multi-attribute polar profiles mapping danceability, energy, speechiness, acousticness, and valence per genre.</p>
                    </div>
                </div>
                <div class="gallery-card">
                    <img src="/visualizations/cluster_radar_profiles.png?v=2" alt="Cluster Radar Profiles">
                    <div class="gallery-caption">
                        <h4>Cluster Archetype Fingerprints</h4>
                        <p>Polar radar charts comparing average audio parameters across discovered acoustic segments.</p>
                    </div>
                </div>
                <div class="gallery-card">
                    <img src="/visualizations/elbow_silhouette_curve.png?v=2" alt="Elbow & Silhouette">
                    <div class="gallery-caption">
                        <h4>Elbow Method & Silhouette Validation Curves</h4>
                        <p>Quantitative hyperparameter tuning identifying optimal k=5 cluster boundary.</p>
                    </div>
                </div>
                <div class="gallery-card">
                    <img src="/visualizations/genre_audio_boxplots.png?v=2" alt="Genre Audio Boxplots">
                    <div class="gallery-caption">
                        <h4>Acoustic Feature Distributions Across Genres</h4>
                        <p>Comparative boxplots of danceability, energy, acousticness, valence, and tempo per genre.</p>
                    </div>
                </div>
                <div class="gallery-card">
                    <img src="/visualizations/audio_feature_distributions.png?v=2" alt="Audio Distributions">
                    <div class="gallery-caption">
                        <h4>Audio Feature Probability Densities</h4>
                        <p>Univariate probability distributions and KDE densities across Spotify track attributes.</p>
                    </div>
                </div>
                <div class="gallery-card">
                    <img src="/visualizations/recommendation_sample.png?v=2" alt="Sample Recommendation Radar">
                    <div class="gallery-caption">
                        <h4>Sample Recommendation Similarity Radar</h4>
                        <p>Multi-dimensional acoustic comparison of query seed track against top candidate matches.</p>
                    </div>
                </div>
            </div>
        </div>

        <!-- TAB 3: DATASET EXPLORER -->
        <div id="tab-dataset" class="tab-content">
            <div class="panel">
                <div class="panel-title">Explore Spotify 30k Songs Database</div>
                <div class="search-box">
                    <input type="text" id="explorerSearch" placeholder="Search track name or artist..." onkeyup="filterExplorer()">
                    <select id="genreFilter" onchange="filterExplorer()">
                        <option value="all">All Genres</option>
                        <option value="pop">Pop</option>
                        <option value="rap">Rap</option>
                        <option value="rock">Rock</option>
                        <option value="latin">Latin</option>
                        <option value="r&b">R&B</option>
                        <option value="edm">EDM</option>
                    </select>
                </div>
                <div class="song-list" id="explorerList" style="max-height: 600px;">
                    <!-- Populated dynamically -->
                </div>
            </div>
        </div>
    </div>

    <script>
        let radarChartInstance = null;

        function switchTab(tabId) {
            document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
            document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
            
            event.target.classList.add('active');
            document.getElementById('tab-' + tabId).classList.add('active');
        }

        async function searchSongs() {
            const q = document.getElementById('searchInput').value;
            const res = await fetch(`/api/search?q=${encodeURIComponent(q)}`);
            const songs = await res.json();
            
            const list = document.getElementById('searchSongList');
            list.innerHTML = '';
            
            if (songs.length === 0) {
                list.innerHTML = '<p style="color: var(--text-secondary); padding: 20px;">No songs found. Try another search query.</p>';
                return;
            }
            
            songs.forEach((s, idx) => {
                const item = document.createElement('div');
                item.className = 'song-item' + (idx === 0 ? ' selected' : '');
                item.innerHTML = `
                    <div class="song-info">
                        <div class="song-title">${escapeHtml(s.track_name)}</div>
                        <div class="song-artist">${escapeHtml(s.track_artist)}</div>
                    </div>
                    <div style="display: flex; gap: 8px; align-items: center;">
                        <span class="badge badge-blue">${s.playlist_genre}</span>
                        <span class="badge">Pop: ${s.track_popularity}</span>
                    </div>
                `;
                item.onclick = () => {
                    document.querySelectorAll('.song-item').forEach(el => el.classList.remove('selected'));
                    item.classList.add('selected');
                    getRecommendations(s.track_id);
                };
                list.appendChild(item);
            });

            // Automatically trigger recs for first match
            if (songs.length > 0) {
                getRecommendations(songs[0].track_id);
            }
        }

        async function getRecommendations(trackId) {
            const res = await fetch(`/api/recommend?track_id=${trackId}&top_n=5`);
            const data = await res.json();
            if (data.error) {
                alert(data.error);
                return;
            }

            const seed = data.seed;
            const recs = data.recommendations;

            document.getElementById('selectedClusterBadge').innerText = `Cluster ${seed.cluster} • ${seed.playlist_genre.toUpperCase()}`;
            document.getElementById('radarSection').style.display = 'block';

            // Render Radar Chart
            renderRadar(seed, recs[0]);

            // Render Rec Cards
            const grid = document.getElementById('recsGrid');
            grid.innerHTML = '<h4 style="font-size: 14px; font-weight: 700; margin-top: 10px; color: var(--text-secondary);">TOP ACOUSTIC SIMILARITY MATCHES</h4>';
            
            recs.forEach(r => {
                const card = document.createElement('div');
                card.className = 'rec-card';
                card.innerHTML = `
                    <div>
                        <div style="font-weight: 700; font-size: 15px;">${escapeHtml(r.track_name)}</div>
                        <div style="color: var(--text-secondary); font-size: 13px;">${escapeHtml(r.track_artist)} • <span style="color: var(--accent-blue);">${r.playlist_genre}</span></div>
                    </div>
                    <div style="display: flex; gap: 10px; align-items: center;">
                        <span class="score-pill">${r.similarity_score}% Match</span>
                    </div>
                `;
                grid.appendChild(card);
            });
        }

        function renderRadar(seed, topRec) {
            const labels = ['Danceability', 'Energy', 'Speechiness', 'Acousticness', 'Liveness', 'Valence'];
            const seedData = [seed.danceability, seed.energy, seed.speechiness, seed.acousticness, seed.liveness, seed.valence];
            const recData = topRec ? [topRec.danceability, topRec.energy, topRec.speechiness, topRec.acousticness, topRec.liveness, topRec.valence] : [];

            if (radarChartInstance) {
                radarChartInstance.destroy();
            }

            const ctx = document.getElementById('radarChart').getContext('2d');
            radarChartInstance = new Chart(ctx, {
                type: 'radar',
                data: {
                    labels: labels,
                    datasets: [
                        {
                            label: `Seed: ${seed.track_name.substring(0, 18)}`,
                            data: seedData,
                            borderColor: '#1db954',
                            backgroundColor: 'rgba(29, 185, 84, 0.25)',
                            borderWidth: 2.5
                        },
                        topRec ? {
                            label: `Top Match: ${topRec.track_name.substring(0, 18)}`,
                            data: recData,
                            borderColor: '#38bdf8',
                            backgroundColor: 'rgba(56, 189, 248, 0.2)',
                            borderWidth: 2,
                            borderDash: [4, 4]
                        } : null
                    ].filter(Boolean)
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    scales: {
                        r: {
                            angleLines: { color: '#232d42' },
                            grid: { color: '#232d42' },
                            pointLabels: { color: '#f8fafc', font: { size: 12, weight: 'bold' } },
                            ticks: { display: false, max: 1.0, min: 0 }
                        }
                    },
                    plugins: {
                        legend: { labels: { color: '#f8fafc', font: { family: 'Plus Jakarta Sans', weight: '600' } } }
                    }
                }
            });
        }

        async function filterExplorer() {
            const q = document.getElementById('explorerSearch').value;
            const genre = document.getElementById('genreFilter').value;
            const res = await fetch(`/api/search?q=${encodeURIComponent(q)}&genre=${genre}`);
            const songs = await res.json();
            
            const list = document.getElementById('explorerList');
            list.innerHTML = '';
            songs.forEach(s => {
                const item = document.createElement('div');
                item.className = 'song-item';
                item.innerHTML = `
                    <div class="song-info">
                        <div class="song-title">${escapeHtml(s.track_name)}</div>
                        <div class="song-artist">${escapeHtml(s.track_artist)}</div>
                    </div>
                    <div style="display: flex; gap: 8px; align-items: center;">
                        <span class="badge badge-blue">${s.playlist_genre}</span>
                        <span class="badge badge-green">Cluster ${s.cluster}</span>
                        <span class="badge">Dance: ${s.danceability.toFixed(2)}</span>
                        <span class="badge">Energy: ${s.energy.toFixed(2)}</span>
                    </div>
                `;
                list.appendChild(item);
            });
        }

        function escapeHtml(text) {
            if (!text) return '';
            return text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
        }

        // Initialize on load
        window.addEventListener('DOMContentLoaded', () => {
            searchSongs();
            filterExplorer();
        });
    </script>
</body>
</html>
"""

def run_server():
    initialize_app_data()
    server_address = ('', PORT)
    httpd = ThreadingHTTPServer(server_address, SpotifyRequestHandler)
    print(f"\n=======================================================")
    print(f" Spotify Dashboard running at: http://localhost:{PORT}")
    print(f"=======================================================\n")
    httpd.serve_forever()

if __name__ == '__main__':
    run_server()
