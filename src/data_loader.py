"""
Data Loader Module
Handles downloading, caching, and loading the Spotify 30k Songs dataset.
"""

import os
import io
import urllib.request
import pandas as pd

LOCAL_DOWNLOADS_PATH = r"C:\Users\YOCHANA\Downloads\spofifydataset.csv"
DATA_URL = "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-01-21/spotify_songs.csv"
DEFAULT_DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "raw", "spotify_songs.csv")

def download_dataset(url: str = DATA_URL, dest_path: str = DEFAULT_DATA_PATH) -> str:
    """
    Loads dataset from local Downloads if available, otherwise downloads from URL.
    """
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    
    # 1. Check if dataset is already in data/raw
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 10000:
        print(f"[DataLoader] Dataset already exists at {dest_path}")
        return dest_path
        
    # 2. Check user's Downloads folder
    if os.path.exists(LOCAL_DOWNLOADS_PATH) and os.path.getsize(LOCAL_DOWNLOADS_PATH) > 10000:
        print(f"[DataLoader] Found local dataset at {LOCAL_DOWNLOADS_PATH}. Copying to project...")
        import shutil
        shutil.copyfile(LOCAL_DOWNLOADS_PATH, dest_path)
        print(f"[DataLoader] Copied dataset to {dest_path} ({os.path.getsize(dest_path) / (1024*1024):.2f} MB)")
        return dest_path
    
    print(f"[DataLoader] Downloading Spotify dataset from {url}...")
    import ssl
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    
    try:
        req = urllib.request.Request(
            url, 
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        )
        with urllib.request.urlopen(req, timeout=30, context=ctx) as response, open(dest_path, "wb") as out_file:
            data = response.read()
            out_file.write(data)
        print(f"[DataLoader] Successfully downloaded dataset ({os.path.getsize(dest_path) / (1024*1024):.2f} MB)")
    except Exception as e:
        print(f"[DataLoader] Warning: urllib download failed: {e}. Trying curl/requests fallback...")
        try:
            import requests
            r = requests.get(url, verify=False, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
            with open(dest_path, "wb") as f:
                f.write(r.content)
            print(f"[DataLoader] Downloaded via requests ({os.path.getsize(dest_path) / (1024*1024):.2f} MB)")
        except Exception as e2:
            if not os.path.exists(dest_path):
                raise RuntimeError(f"Unable to load data: File {dest_path} does not exist and download failed: {e2}")
            
    return dest_path

def load_raw_data(data_path: str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """
    Loads raw Spotify dataset into a Pandas DataFrame.
    """
    if not os.path.exists(data_path):
        data_path = download_dataset(dest_path=data_path)
        
    print(f"[DataLoader] Loading raw data from {data_path}...")
    df = pd.read_csv(data_path)
    print(f"[DataLoader] Raw data loaded: {df.shape[0]:,} rows and {df.shape[1]} columns.")
    return df

if __name__ == "__main__":
    df = load_raw_data()
    print(df.head(3))
