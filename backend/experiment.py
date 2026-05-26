import os
import time
import random
import yaml
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from data import create_dataloaders
from models import TransformerForecaster, LSTMForecaster, count_parameters, find_matching_lstm_hidden_size
from train import train_model, evaluate

def set_seed(seed: int):
    """Sets all random seeds for absolute reproducibility across CPU and GPU."""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Ensure deterministic execution algorithms for exact reproducibility
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def print_markdown_table(df):
    """Prints a pandas DataFrame as a Markdown table without third-party dependencies."""
    headers = list(df.columns)
    header_str = "| " + " | ".join(headers) + " |"
    divider_str = "| " + " | ".join(["---"] * len(headers)) + " |"
    print(header_str)
    print(divider_str)
    for _, row in df.iterrows():
        row_str = "| " + " | ".join(str(val) for val in row.values) + " |"
        print(row_str)

def run_experiment():
    # Load configuration
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
        
    seed = config['experiment']['seed']
    lookback_windows = config['experiment']['lookback_windows']
    forecast_horizon = config['experiment']['forecast_horizon']
    
    # Create required output directories
    os.makedirs("results", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    
    results = []
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running experiments on: {device}")
    
    # Sweeping through lookback windows
    for lookback in lookback_windows:
        print("\n" + "=" * 60)
        print(f"SWEEPING LOOKBACK WINDOW: {lookback} -> FORECAST HORIZON: {forecast_horizon}")
        print("=" * 60)
        
        # Load and preprocess data for this specific lookback window
        train_loader, val_loader, test_loader, scaler, target_idx = create_dataloaders(
            config, lookback=lookback, horizon=forecast_horizon
        )
        
        # We sweep both model architectures
        for model_type in ['Transformer', 'LSTM']:
            print(f"\n--- Training {model_type} (Lookback: {lookback}) ---")
            
            # Seed reset before model init and data loaders to guarantee perfect reproduction
            set_seed(seed)
            
            if model_type == 'Transformer':
                # Build custom Transformer Forecaster
                model = TransformerForecaster(
                    n_features=7,
                    d_model=config['model']['d_model'],
                    n_heads=config['model']['n_heads'],
                    n_encoder_layers=config['model']['n_encoder_layers'],
                    d_ff=config['model']['d_ff'],
                    forecast_horizon=forecast_horizon,
                    dropout=config['model']['dropout']
                ).to(device)
                param_count = count_parameters(model)
                print(f"Transformer Model initialized with {param_count:,} parameters.")
                
            else: # LSTM Baseline
                # First, instantiate a temp transformer to get exact parameter count
                temp_trans = TransformerForecaster(
                    n_features=7,
                    d_model=config['model']['d_model'],
                    n_heads=config['model']['n_heads'],
                    n_encoder_layers=config['model']['n_encoder_layers'],
                    d_ff=config['model']['d_ff'],
                    forecast_horizon=forecast_horizon,
                    dropout=config['model']['dropout']
                )
                trans_params = count_parameters(temp_trans)
                
                # Programmatically find matching LSTM hidden size
                lstm_hidden = find_matching_lstm_hidden_size(trans_params, n_features=7, forecast_horizon=forecast_horizon)
                
                # Build matching LSTM baseline model
                model = LSTMForecaster(
                    n_features=7,
                    hidden_size=lstm_hidden,
                    num_layers=2,
                    forecast_horizon=forecast_horizon,
                    dropout=config['model']['dropout']
                ).to(device)
                param_count = count_parameters(model)
                print(f"LSTM Model initialized with {param_count:,} parameters (hidden_size: {lstm_hidden}).")
                
            # Path to save best weights for this specific lookback
            checkpoint_path = f"checkpoints/best_{model_type.lower()}_lookback_{lookback}.pt"
            
            # Start timer
            start_time = time.time()
            
            # Run model training loop
            history = train_model(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                config=config,
                checkpoint_path=checkpoint_path,
                device=device
            )
            
            # Save historical loss/metrics to CSV for visual plotting
            history_df = pd.DataFrame(history)
            history_df.to_csv(f"results/history_{model_type.lower()}_lookback_{lookback}.csv", index=False)
            
            train_time = time.time() - start_time
            print(f"Training completed in {train_time:.2f} seconds.")
            
            # Evaluate model performance on chronological Test Split
            criterion = nn.MSELoss()
            test_loss, test_mae, test_rmse = evaluate(model, test_loader, criterion, device)
            
            print(f"Test Set Evaluation | MAE: {test_mae:.4f} | RMSE: {test_rmse:.4f}")
            
            # Record result
            results.append({
                'Lookback': lookback,
                'Model': model_type,
                'MAE': round(test_mae, 4),
                'RMSE': round(test_rmse, 4),
                'Train Time': round(train_time, 2),
                'Parameters': param_count
            })
            
            # Print current running results table
            df_running = pd.DataFrame(results)
            print("\n--- Current Running Benchmarks ---")
            print_markdown_table(df_running)
            
            # Progressively save results to csv
            df_running.to_csv("results/results.csv", index=False)
            
    # Final full report printout
    df_final = pd.DataFrame(results)
    print("\n" + "=" * 60)
    print("FINAL SWEEP EXPERIMENT BENCHMARKS")
    print("=" * 60)
    print_markdown_table(df_final)
    print("Results saved successfully to results/results.csv")

if __name__ == "__main__":
    run_experiment()
