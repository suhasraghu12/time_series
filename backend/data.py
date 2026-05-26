import os
import urllib.request
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset, DataLoader

def download_etth1(data_path="data/ETTh1.csv"):
    """Downloads the ETTh1 dataset if it does not already exist."""
    dir_name = os.path.dirname(data_path)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)
    if not os.path.exists(data_path):
        url = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv"
        print(f"Downloading ETTh1 dataset from {url} to {data_path}...")
        try:
            # Add User-Agent header to avoid potential rate limit blocking
            opener = urllib.request.build_opener()
            opener.addheaders = [('User-Agent', 'Mozilla/5.0')]
            urllib.request.install_opener(opener)
            urllib.request.urlretrieve(url, data_path)
            print("Download successful.")
        except Exception as e:
            print(f"Error downloading dataset: {e}")
            raise e
    else:
        print(f"Dataset already exists at {data_path}")

class TimeSeriesDataset(Dataset):
    """
    Standard PyTorch dataset for Time Series Forecasting.
    __getitem__ returns:
    x: shape (lookback, n_features) - all scaled feature columns
    y: shape (forecast_horizon,) - target column OT only
    """
    def __init__(self, data, lookback, horizon, target_idx):
        self.data = torch.tensor(data, dtype=torch.float32)
        self.lookback = lookback
        self.horizon = horizon
        self.target_idx = target_idx

    def __len__(self):
        # Subtract lookback and horizon to avoid indexing out of bounds
        return len(self.data) - self.lookback - self.horizon + 1

    def __getitem__(self, idx):
        x = self.data[idx : idx + self.lookback]
        y = self.data[idx + self.lookback : idx + self.lookback + self.horizon, self.target_idx]
        return x, y

def load_and_preprocess_data(config, lookback, horizon):
    """
    Loads ETTh1, performs chronological 60/20/20 split, 
    normalizes with StandardScaler fit ONLY on train,
    and returns (train_dataset, val_dataset, test_dataset, scaler, target_idx).
    """
    data_path = config['data']['path']
    target_col = config['data']['target_col']
    
    # Absolute or relative path handling
    # Ensure data is downloaded
    download_etth1(data_path)
    
    # Load csv
    df = pd.read_csv(data_path)
    
    # Drop date column and separate features
    feature_cols = [col for col in df.columns if col != 'date']
    if target_col not in feature_cols:
        raise ValueError(f"Target column '{target_col}' not found in dataset columns: {feature_cols}")
        
    target_idx = feature_cols.index(target_col)
    
    # Chronological splitting (60% / 20% / 20%)
    n_rows = len(df)
    train_end = int(0.6 * n_rows)
    val_end = int(0.8 * n_rows)
    
    df_features = df[feature_cols].values
    
    train_data = df_features[:train_end]
    val_data = df_features[train_end:val_end]
    test_data = df_features[val_end:]
    
    # Fit scaler strictly on training split
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_data)
    
    # Transform validation and test splits
    val_scaled = scaler.transform(val_data)
    test_scaled = scaler.transform(test_data)
    
    # Create datasets
    train_dataset = TimeSeriesDataset(train_scaled, lookback, horizon, target_idx)
    val_dataset = TimeSeriesDataset(val_scaled, lookback, horizon, target_idx)
    test_dataset = TimeSeriesDataset(test_scaled, lookback, horizon, target_idx)
    
    print(f"Data Loaded successfully:")
    print(f"  Train samples: {len(train_dataset)}")
    print(f"  Val samples:   {len(val_dataset)}")
    print(f"  Test samples:  {len(test_dataset)}")
    print(f"  Features:      {feature_cols} (target_idx: {target_idx})")
    
    return train_dataset, val_dataset, test_dataset, scaler, target_idx

def create_dataloaders(config, lookback, horizon):
    """
    Convenience method to construct PyTorch DataLoaders for train, val, and test splits.
    """
    train_dataset, val_dataset, test_dataset, scaler, target_idx = load_and_preprocess_data(
        config, lookback, horizon
    )
    
    batch_size = config['training']['batch_size']
    
    # Shuffle only the training set
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, drop_last=False)
    
    return train_loader, val_loader, test_loader, scaler, target_idx

if __name__ == "__main__":
    # Test script locally
    import yaml
    with open("config.yaml", "r") as f:
        cfg = yaml.safe_load(f)
    print("Testing data loading...")
    train_l, val_l, test_l, sc, t_idx = create_dataloaders(cfg, lookback=96, horizon=24)
    x, y = next(iter(train_l))
    print(f"Batch x shape: {x.shape} (Expected: [batch_size, lookback, n_features])")
    print(f"Batch y shape: {y.shape} (Expected: [batch_size, horizon])")
