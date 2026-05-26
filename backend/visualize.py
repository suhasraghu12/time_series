import os
import math
import yaml
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns

from data import create_dataloaders
from models import TransformerForecaster, LSTMForecaster, count_parameters, find_matching_lstm_hidden_size
from attention import PositionalEncoding

# Set standard publication-quality style for seaborn/matplotlib
sns.set_theme(style="whitegrid", context="talk")
plt.rcParams.update({
    'font.family': 'sans-serif',
    'figure.titlesize': 20,
    'axes.titlesize': 16,
    'axes.labelsize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12,
    'figure.dpi': 150
})

def plot_forecast_comparison(config, lookback=96, horizon=24):
    """
    1. forecast_comparison.png
    Compares the ground truth vs both models' predictions on 3 distinct test sequences.
    """
    print("Generating forecast_comparison.png...")
    os.makedirs("plots", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load test dataloader
    _, _, test_loader, scaler, target_idx = create_dataloaders(config, lookback=lookback, horizon=horizon)
    
    # Instantiation & Load Transformer Checkpoint
    transformer = TransformerForecaster(
        n_features=7,
        d_model=config['model']['d_model'],
        n_heads=config['model']['n_heads'],
        n_encoder_layers=config['model']['n_encoder_layers'],
        d_ff=config['model']['d_ff'],
        forecast_horizon=horizon,
        dropout=config['model']['dropout']
    ).to(device)
    
    t_checkpoint = f"checkpoints/best_transformer_lookback_{lookback}.pt"
    if not os.path.exists(t_checkpoint):
        print(f"Warning: Checkpoint {t_checkpoint} not found. Skipping plot.")
        return
    transformer.load_state_dict(torch.load(t_checkpoint, map_location=device))
    transformer.eval()
    
    # Instantiation & Load LSTM Checkpoint
    trans_params = count_parameters(transformer)
    lstm_hidden = find_matching_lstm_hidden_size(trans_params, n_features=7, forecast_horizon=horizon)
    
    lstm = LSTMForecaster(
        n_features=7,
        hidden_size=lstm_hidden,
        num_layers=2,
        forecast_horizon=horizon,
        dropout=config['model']['dropout']
    ).to(device)
    
    l_checkpoint = f"checkpoints/best_lstm_lookback_{lookback}.pt"
    if not os.path.exists(l_checkpoint):
        print(f"Warning: Checkpoint {l_checkpoint} not found. Skipping plot.")
        return
    lstm.load_state_dict(torch.load(l_checkpoint, map_location=device))
    lstm.eval()
    
    # Extract 3 sequences from the test set
    sequences = []
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            t_pred, _ = transformer(x)
            l_pred, _ = lstm(x)
            
            # Transfer back to CPU and unscale
            x_cpu = x.cpu().numpy()
            y_cpu = y.cpu().numpy()
            t_pred_cpu = t_pred.cpu().numpy()
            l_pred_cpu = l_pred.cpu().numpy()
            
            for i in range(x_cpu.shape[0]):
                sequences.append((x_cpu[i], y_cpu[i], t_pred_cpu[i], l_pred_cpu[i]))
                if len(sequences) >= 3:
                    break
            if len(sequences) >= 3:
                break
                
    # Plot forecast comparison
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
    
    # Choose 3 indices: early, middle, late
    indices = [0, len(sequences) // 2, len(sequences) - 1]
    # Ensure they are unique and within bounds
    indices = list(dict.fromkeys([min(idx, len(sequences)-1) for idx in [0, 2, 1]]))
    
    # Let's map target scaling back if needed, but since we plot scaled values we label accordingly
    for i, seq_idx in enumerate(indices):
        x_seq, y_real, t_forecast, l_forecast = sequences[seq_idx]
        
        # We only want target column (OT) for history plotting
        x_history = x_seq[:, target_idx]
        
        ax = axes[i]
        
        # Plot lookback window history
        t_hist = np.arange(len(x_history))
        ax.plot(t_hist, x_history, label="Lookback History", color="gray", alpha=0.6, linewidth=2)
        
        # Plot ground truth forecast
        t_fore = np.arange(len(x_history), len(x_history) + len(y_real))
        ax.plot(t_fore, y_real, label="Ground Truth", color="black", linewidth=2.5, linestyle="--")
        
        # Plot Transformer predictions
        ax.plot(t_fore, t_forecast, label="Transformer Forecast", color="#1f77b4", linewidth=2)
        
        # Plot LSTM predictions
        ax.plot(t_fore, l_forecast, label="LSTM Forecast", color="#ff7f0e", linewidth=2)
        
        ax.set_title(f"Sequence Sample {i+1}")
        ax.set_xlabel("Time steps (Hours)")
        if i == 0:
            ax.set_ylabel("Scaled Oil Temperature (OT)")
            ax.legend(loc="upper left")
            
    plt.suptitle("Model Forecasting Comparisons (Lookback: 96, Horizon: 24)", y=0.98)
    plt.tight_layout()
    plt.savefig("plots/forecast_comparison.png", bbox_inches='tight')
    plt.close()
    print("Saved plots/forecast_comparison.png")

def plot_metrics_vs_lookback():
    """
    2. metric_vs_lookback.png
    Plots MAE and RMSE against Lookback sizes, illustrating where the Transformer 
    surpasses the LSTM performance (crossover point).
    """
    print("Generating metric_vs_lookback.png...")
    results_path = "results/results.csv"
    if not os.path.exists(results_path):
        print(f"Warning: Results csv {results_path} not found. Skipping plot.")
        return
        
    df = pd.read_csv(results_path)
    
    # Create subplots for MAE and RMSE
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    metrics = ['MAE', 'RMSE']
    titles = ['Mean Absolute Error (MAE)', 'Root Mean Squared Error (RMSE)']
    
    for i, metric in enumerate(metrics):
        ax = axes[i]
        
        # Pivot the dataframe to get lookbacks as rows and models as columns
        pivot_df = df.pivot(index='Lookback', columns='Model', values=metric)
        
        # Plot line curves
        ax.plot(pivot_df.index, pivot_df['LSTM'], label='LSTM Baseline', marker='s', color='#ff7f0e', linewidth=2.5, markersize=8)
        ax.plot(pivot_df.index, pivot_df['Transformer'], label='Custom Transformer', marker='o', color='#1f77b4', linewidth=2.5, markersize=8)
        
        ax.set_title(titles[i])
        ax.set_xlabel("Lookback Window (Hours)")
        ax.set_ylabel(metric)
        ax.set_xticks(pivot_df.index)
        ax.legend()
        
        # Highlight crossover point mathematically
        # Find where Transformer error < LSTM error
        lstm_vals = pivot_df['LSTM'].values
        trans_vals = pivot_df['Transformer'].values
        lookbacks = pivot_df.index.values
        
        # Find crossover
        crossover_x = None
        for j in range(len(lookbacks)):
            if trans_vals[j] < lstm_vals[j]:
                # Crossover occurred at or before this lookback index
                if j == 0:
                    crossover_x = lookbacks[0]
                else:
                    # Linear interpolation of crossover x
                    # y1_l, y2_l = lstm values, y1_t, y2_t = transformer values
                    # solve for x where L(x) == T(x)
                    x1, x2 = lookbacks[j-1], lookbacks[j]
                    y1_l, y2_l = lstm_vals[j-1], lstm_vals[j]
                    y1_t, y2_t = trans_vals[j-1], trans_vals[j]
                    denom = (y2_l - y1_l) - (y2_t - y1_t)
                    if denom != 0:
                        crossover_x = x1 + (y1_t - y1_l) / denom * (x2 - x1)
                    else:
                        crossover_x = x1
                break
                
        if crossover_x is not None and lookbacks[0] <= crossover_x <= lookbacks[-1]:
            # Highlight with a vertical dashed line
            ax.axvline(x=crossover_x, color='red', linestyle=':', linewidth=2, alpha=0.8)
            ax.text(crossover_x + 3, ax.get_ylim()[0] + 0.05 * (ax.get_ylim()[1] - ax.get_ylim()[0]), 
                    f'Crossover\n(Lookback ~{int(crossover_x)})', color='red', fontsize=11, fontweight='bold')
            ax.plot(crossover_x, np.interp(crossover_x, lookbacks, trans_vals), 'r*', markersize=12)
            
    plt.suptitle("Model Evaluation Over Lookback Window Sweep", y=0.98)
    plt.tight_layout()
    plt.savefig("plots/metric_vs_lookback.png", bbox_inches='tight')
    plt.close()
    print("Saved plots/metric_vs_lookback.png")

def plot_attention_heatmap(config, lookback=96, horizon=24):
    """
    3. attention_heatmap.png
    Loads Lookback=96 Transformer, computes test prediction, extracts self-attention weights
    from the final layer, first head, and plots them as a 2D heatmap.
    """
    print("Generating attention_heatmap.png...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load test loader
    _, _, test_loader, _, _ = create_dataloaders(config, lookback=lookback, horizon=horizon)
    
    # Load Transformer
    transformer = TransformerForecaster(
        n_features=7,
        d_model=config['model']['d_model'],
        n_heads=config['model']['n_heads'],
        n_encoder_layers=config['model']['n_encoder_layers'],
        d_ff=config['model']['d_ff'],
        forecast_horizon=horizon,
        dropout=config['model']['dropout']
    ).to(device)
    
    t_checkpoint = f"checkpoints/best_transformer_lookback_{lookback}.pt"
    if not os.path.exists(t_checkpoint):
        print(f"Warning: Checkpoint {t_checkpoint} not found. Skipping plot.")
        return
    transformer.load_state_dict(torch.load(t_checkpoint, map_location=device))
    transformer.eval()
    
    # Grab one batch and run forward pass to extract weights
    with torch.no_grad():
        x, _ = next(iter(test_loader))
        x = x.to(device)
        _, attn_weights = transformer(x) # attn_weights: (B, H, L, L)
        
    # Get first sequence (idx 0), first attention head (idx 0)
    attn_matrix = attn_weights[0, 0].cpu().numpy() # (L, L)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(attn_matrix, cmap='viridis', xticklabels=10, yticklabels=10,
                cbar_kws={'label': 'Attention Score'})
    plt.title("Self-Attention Weights (Last Block, First Head) at Lookback=96")
    plt.xlabel("Key Tokens (Lookback Steps)")
    plt.ylabel("Query Tokens (Lookback Steps)")
    plt.tight_layout()
    plt.savefig("plots/attention_heatmap.png", bbox_inches='tight')
    plt.close()
    print("Saved plots/attention_heatmap.png")

def plot_loss_curves(lookback=96):
    """
    4. loss_curves.png
    Plots training vs validation losses for both models at lookback=96.
    """
    print("Generating loss_curves.png...")
    t_history_path = f"results/history_transformer_lookback_{lookback}.csv"
    l_history_path = f"results/history_lstm_lookback_{lookback}.csv"
    
    if not os.path.exists(t_history_path) or not os.path.exists(l_history_path):
        print("Warning: Model history CSVs not found. Skipping plot.")
        return
        
    t_history = pd.read_csv(t_history_path)
    l_history = pd.read_csv(l_history_path)
    
    plt.figure(figsize=(12, 6))
    
    # Plot custom Transformer losses
    plt.plot(t_history.index + 1, t_history['train_loss'], label='Transformer (Train)', color='#1f77b4', linewidth=2)
    plt.plot(t_history.index + 1, t_history['val_loss'], label='Transformer (Val)', color='#1f77b4', linewidth=2, linestyle='--')
    
    # Plot LSTM losses
    plt.plot(l_history.index + 1, l_history['train_loss'], label='LSTM (Train)', color='#ff7f0e', linewidth=2)
    plt.plot(l_history.index + 1, l_history['val_loss'], label='LSTM (Val)', color='#ff7f0e', linewidth=2, linestyle='--')
    
    plt.title("Training and Validation Loss Curves (Lookback = 96)", fontsize=16)
    plt.xlabel("Epochs")
    plt.ylabel("Mean Squared Error (MSE) Loss")
    plt.yscale('log') # Log scale is cleaner for loss drops
    plt.legend()
    plt.grid(True, which="both", ls="-", alpha=0.4)
    plt.tight_layout()
    plt.savefig("plots/loss_curves.png", bbox_inches='tight')
    plt.close()
    print("Saved plots/loss_curves.png")

def plot_positional_encoding_heatmap(config):
    """
    5. positional_encoding_heatmap.png
    Sinusoidal Positional Encoding visualization.
    """
    print("Generating positional_encoding_heatmap.png...")
    pe = PositionalEncoding(d_model=config['model']['d_model'])
    pe.plot_positional_encoding(seq_len=96, save_path="plots/positional_encoding_heatmap.png")

def main():
    # Load configuration
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
        
    # Generate all plots
    plot_forecast_comparison(config)
    plot_metrics_vs_lookback()
    plot_attention_heatmap(config)
    plot_loss_curves()
    plot_positional_encoding_heatmap(config)
    print("\nAll visualization generation completed. Visual artifacts saved in plots/ directory.")

if __name__ == "__main__":
    main()
