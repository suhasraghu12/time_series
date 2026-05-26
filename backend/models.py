import torch
import torch.nn as nn
from attention import MultiHeadAttention, PositionalEncoding

class TransformerEncoderBlock(nn.Module):
    """
    A single Pre-LayerNormalization Transformer Encoder Block.
    
    Structure:
    x -> LayerNorm -> MultiHeadAttention -> Dropout -> Add & Norm (Residual 1)
    x -> LayerNorm -> FeedForward -> Dropout -> Add & Norm (Residual 2)
    """
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.mha = MultiHeadAttention(d_model=d_model, n_heads=n_heads, dropout=dropout)
        
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None):
        # x: (B, L, d_model)
        
        # --- Residual Connection 1 (Self-Attention) ---
        # Comment: The residual shortcut provides an additive gradient highway:
        # y = x + F(x) => dy/dx = 1 + dF/dx. 
        # The +1 term guarantees that gradients flow back to earlier layers 
        # completely unimpeded, preventing the vanishing gradient problem.
        # We use Pre-LN design (normalization before attention) which is mathematically
        # more stable at initialization and prevents optimization bottlenecks.
        norm_x = self.ln1(x) # (B, L, d_model)
        attn_out, attn_weights = self.mha(norm_x, norm_x, norm_x, mask) # attn_out: (B, L, d_model), weights: (B, H, L, L)
        x = x + attn_out # (B, L, d_model)
        
        # --- Residual Connection 2 (Feed-Forward Network) ---
        # Comment: Similarly, this second residual block acts as a bypass
        # around the non-linear feedforward projection layers, sustaining 
        # deep gradient backpropagation directly through the network depth.
        norm_x2 = self.ln2(x) # (B, L, d_model)
        ffn_out = self.ffn(norm_x2) # (B, L, d_model)
        x = x + ffn_out # (B, L, d_model)
        
        return x, attn_weights # x: (B, L, d_model), weights: (B, H, L, L)

class TransformerForecaster(nn.Module):
    """
    Transformer model for Time Series Forecasting.
    
    Structure:
    Input (n_features) -> Linear projection (d_model) -> PositionalEncoding 
                       -> N Encoder Blocks -> Global Average Pooling (time dim) -> Linear output
    """
    def __init__(self, n_features: int, d_model: int, n_heads: int, n_encoder_layers: int, 
                 d_ff: int, forecast_horizon: int, dropout: float = 0.1):
        super().__init__()
        self.input_projection = nn.Linear(n_features, d_model)
        self.pos_encoding = PositionalEncoding(d_model=d_model)
        
        self.blocks = nn.ModuleList([
            TransformerEncoderBlock(d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout)
            for _ in range(n_encoder_layers)
        ])
        
        self.output_head = nn.Linear(d_model, forecast_horizon)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None):
        # x: (B, L, n_features)
        
        # Project raw features to model dimensionality
        x = self.input_projection(x) # (B, L, d_model)
        
        # Add sinusoidal positional representations
        x = self.pos_encoding(x) # (B, L, d_model)
        
        # Pass through stacked encoder blocks
        last_attn_weights = None
        for block in self.blocks:
            x, last_attn_weights = block(x, mask) # x: (B, L, d_model), weights: (B, H, L, L)
            
        # Global Average Pooling along the temporal sequence dimension L
        x = x.mean(dim=1) # (B, d_model)
        
        # Forecast future target points
        predictions = self.output_head(x) # (B, forecast_horizon)
        
        return predictions, last_attn_weights

class LSTMForecaster(nn.Module):
    """
    LSTM Baseline Model for Time Series Forecasting.
    
    Structure:
    Input (n_features) -> 2-Layer LSTM -> Extract Final Hidden State -> Linear output
    """
    def __init__(self, n_features: int, hidden_size: int, num_layers: int, forecast_horizon: int, dropout: float = 0.1):
        super().__init__()
        # Use PyTorch standard LSTM (batch_first=True)
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.fc = nn.Linear(hidden_size, forecast_horizon)

    def forward(self, x: torch.Tensor):
        # x: (B, L, n_features)
        
        # LSTM returns: output, (hn, cn)
        # hn shape: (num_layers, B, hidden_size)
        out, (hn, cn) = self.lstm(x) # out: (B, L, hidden_size), hn: (num_layers, B, hidden_size)
        
        # Extract the last layer's hidden state (index -1)
        last_hidden = hn[-1] # (B, hidden_size)
        
        # Map to forecast horizon output
        predictions = self.fc(last_hidden) # (B, forecast_horizon)
        
        # Return predictions and None (matching the Transformer interface)
        return predictions, None

def count_parameters(model: nn.Module) -> int:
    """Returns the total number of trainable parameters in a PyTorch module."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def find_matching_lstm_hidden_size(transformer_param_count: int, n_features: int = 7, 
                                   forecast_horizon: int = 24, num_layers: int = 2) -> int:
    """
    Programmatic search utility that sweeps LSTM hidden_size values to find 
    the size yielding the closest parameter count to the Transformer model.
    """
    best_hidden_size = None
    min_difference = float('inf')
    
    # Sweep reasonable search range for hidden size
    for h in range(10, 500):
        temp_lstm = LSTMForecaster(
            n_features=n_features,
            hidden_size=h,
            num_layers=num_layers,
            forecast_horizon=forecast_horizon
        )
        lstm_params = count_parameters(temp_lstm)
        diff = abs(lstm_params - transformer_param_count)
        
        if diff < min_difference:
            min_difference = diff
            best_hidden_size = h
            
    return best_hidden_size

if __name__ == "__main__":
    # Perform a smoke test and print parameter counts
    import yaml
    
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
        
    n_feats = 7
    horizon = config['experiment']['forecast_horizon']
    
    # Initialize custom Transformer from config parameters
    transformer = TransformerForecaster(
        n_features=n_feats,
        d_model=config['model']['d_model'],
        n_heads=config['model']['n_heads'],
        n_encoder_layers=config['model']['n_encoder_layers'],
        d_ff=config['model']['d_ff'],
        forecast_horizon=horizon,
        dropout=config['model']['dropout']
    )
    
    trans_params = count_parameters(transformer)
    print("\n--- Model Parameter Count Summary ---")
    print(f"TransformerForecaster Parameter Count: {trans_params:,}")
    
    # Find matching LSTM hidden size programmatically
    lstm_hidden = find_matching_lstm_hidden_size(trans_params, n_features=n_feats, forecast_horizon=horizon)
    print(f"Optimal LSTM hidden size found: {lstm_hidden}")
    
    lstm = LSTMForecaster(
        n_features=n_feats,
        hidden_size=lstm_hidden,
        num_layers=2,
        forecast_horizon=horizon,
        dropout=config['model']['dropout']
    )
    
    lstm_params = count_parameters(lstm)
    print(f"LSTMForecaster Parameter Count:        {lstm_params:,}")
    print(f"Difference:                            {abs(trans_params - lstm_params):,} ({abs(trans_params - lstm_params)/trans_params*100:.2f}%)")
    
    # Smoke check forward pass shapes
    B, L = 32, 96
    dummy_input = torch.randn(B, L, n_feats)
    
    t_out, t_attn = transformer(dummy_input)
    l_out, _ = lstm(dummy_input)
    
    print("\n--- Smoke Check Output Shapes ---")
    print(f"Input batch shape:                {dummy_input.shape}")
    print(f"Transformer output shape:        {t_out.shape} (Expected: [32, 24])")
    print(f"Transformer last attn weights:    {t_attn.shape} (Expected: [32, 4, 96, 96])")
    print(f"LSTM output shape:               {l_out.shape} (Expected: [32, 24])")
    print("---------------------------------\n")
