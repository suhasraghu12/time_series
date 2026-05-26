import os
import math
import torch
import torch.nn as nn
from tqdm import tqdm

class EarlyStopping:
    """
    Early stopping helper that monitors validation loss.
    Saves the best model state dict when validation loss decreases,
    and stops training when no improvement is observed for a given patience.
    """
    def __init__(self, patience: int = 10, min_delta: float = 0.0, checkpoint_path: str = "checkpoint.pt"):
        self.patience = patience
        self.min_delta = min_delta
        self.checkpoint_path = checkpoint_path
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss: float, model: nn.Module):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.save_checkpoint(model)
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            print(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.save_checkpoint(model)
            self.counter = 0

    def save_checkpoint(self, model: nn.Module):
        dir_name = os.path.dirname(self.checkpoint_path)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
        torch.save(model.state_dict(), self.checkpoint_path)
        print(f"Validation loss improved. Saved model checkpoint to {self.checkpoint_path}")

def train_one_epoch(model: nn.Module, dataloader: torch.utils.data.DataLoader, 
                    optimizer: torch.optim.Optimizer, criterion: nn.Module, 
                    device: torch.device, grad_clip: float) -> tuple:
    """Trains the model for one epoch and returns (MSE_loss, MAE, RMSE)."""
    model.train()
    
    total_loss = 0.0
    total_absolute_error = 0.0
    total_squared_error = 0.0
    total_samples = 0
    
    # Iterate batches
    for x, y in dataloader:
        # x: (B, L, n_features), y: (B, horizon)
        x = x.to(device)
        y = y.to(device)
        
        optimizer.zero_grad()
        
        # Forward pass (handles both models returning output, weights)
        predictions, _ = model(x) # predictions: (B, horizon)
        
        # Compute loss
        loss = criterion(predictions, y)
        
        # Backward pass
        loss.backward()
        
        # Clip gradients to avoid exploding gradient issues
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            
        # Optimize step
        optimizer.step()
        
        # Accumulate metrics rigorously
        batch_size = y.size(0)
        horizon = y.size(1)
        
        total_samples += batch_size
        total_loss += loss.item() * batch_size
        
        # Sum of absolute differences and squared differences
        total_absolute_error += torch.sum(torch.abs(predictions - y)).item()
        total_squared_error += torch.sum((predictions - y) ** 2).item()
        
    avg_loss = total_loss / total_samples
    mae = total_absolute_error / (total_samples * horizon)
    rmse = math.sqrt(total_squared_error / (total_samples * horizon))
    
    return avg_loss, mae, rmse

def evaluate(model: nn.Module, dataloader: torch.utils.data.DataLoader, 
             criterion: nn.Module, device: torch.device) -> tuple:
    """Evaluates the model and returns (MSE_loss, MAE, RMSE)."""
    model.eval()
    
    total_loss = 0.0
    total_absolute_error = 0.0
    total_squared_error = 0.0
    total_samples = 0
    
    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device)
            y = y.to(device)
            
            predictions, _ = model(x)
            
            loss = criterion(predictions, y)
            
            batch_size = y.size(0)
            horizon = y.size(1)
            
            total_samples += batch_size
            total_loss += loss.item() * batch_size
            
            total_absolute_error += torch.sum(torch.abs(predictions - y)).item()
            total_squared_error += torch.sum((predictions - y) ** 2).item()
            
    avg_loss = total_loss / total_samples
    mae = total_absolute_error / (total_samples * horizon)
    rmse = math.sqrt(total_squared_error / (total_samples * horizon))
    
    return avg_loss, mae, rmse

def train_model(model: nn.Module, train_loader: torch.utils.data.DataLoader, 
                val_loader: torch.utils.data.DataLoader, config: dict, 
                checkpoint_path: str, device: torch.device) -> dict:
    """
    Orchestrates the entire training loop using Adam optimizer, 
    ReduceLROnPlateau scheduler, and custom EarlyStopping.
    """
    lr = config['training']['lr']
    epochs = config['training']['epochs']
    patience = config['training']['patience']
    grad_clip = config['training']['grad_clip']
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    # Decays learning rate when validation loss stops improving
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )
    
    criterion = nn.MSELoss()
    early_stopping = EarlyStopping(patience=patience, checkpoint_path=checkpoint_path)
    
    history = {
        'train_loss': [], 'val_loss': [],
        'train_mae': [], 'val_mae': [],
        'train_rmse': [], 'val_rmse': []
    }
    
    print(f"\nStarting training on device: {device}")
    
    for epoch in range(1, epochs + 1):
        # Train one epoch
        train_loss, train_mae, train_rmse = train_one_epoch(
            model, train_loader, optimizer, criterion, device, grad_clip
        )
        
        # Evaluate validation set
        val_loss, val_mae, val_rmse = evaluate(
            model, val_loader, criterion, device
        )
        
        # Log metrics in history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_mae'].append(train_mae)
        history['val_mae'].append(val_mae)
        history['train_rmse'].append(train_rmse)
        history['val_rmse'].append(val_rmse)
        
        # Update learning rate scheduler
        old_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_loss)
        new_lr = optimizer.param_groups[0]['lr']
        
        # Print progress
        lr_change_str = f" | LR decreased to {new_lr:.2e}" if new_lr < old_lr else ""
        print(f"Epoch {epoch:02d}/{epochs:02d} | "
              f"Train Loss: {train_loss:.5f} | Val Loss: {val_loss:.5f} | "
              f"Val MAE: {val_mae:.4f} | Val RMSE: {val_rmse:.4f}{lr_change_str}")
        
        # Check early stopping criterion
        early_stopping(val_loss, model)
        if early_stopping.early_stop:
            print(f"Early stopping triggered at epoch {epoch}.")
            break
            
    # Load the absolute best weights back to the model before returning
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        print(f"Loaded best model weights from {checkpoint_path} for final evaluation.")
        
    return history

if __name__ == "__main__":
    # Small test sequence to check compilation
    print("Testing train.py script imports and execution environment...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Execution device: {device}")
