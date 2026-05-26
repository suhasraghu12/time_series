import math
import torch
import torch.nn as nn
from einops import rearrange

class ScaledDotProductAttention(nn.Module):
    """
    Computes Scaled Dot-Product Attention from scratch.
    
    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V  -- [Equation 1 in paper]
    """
    def __init__(self, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, mask: torch.Tensor = None):
        # Q: (B, H, L, d_k)
        # K: (B, H, L, d_k)
        # V: (B, H, L, d_v)
        
        d_k = Q.size(-1)
        
        # Step 1: Compute raw attention scores (Q K^T) / sqrt(d_k)
        # Equation (1): Q K^T / sqrt(d_k)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k) # (B, H, L, L)
        
        # Step 2: Apply mask if provided
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9) # (B, H, L, L)
            
        # Step 3: Compute attention weights using Softmax
        # Equation (1): softmax(...)
        attn_weights = torch.softmax(scores, dim=-1) # (B, H, L, L)
        attn_weights = self.dropout(attn_weights) # (B, H, L, L)
        
        # Step 4: Multiply attention weights by V
        # Equation (1): softmax(...) V
        output = torch.matmul(attn_weights, V) # (B, H, L, d_v)
        
        return output, attn_weights # output: (B, H, L, d_v), weights: (B, H, L, L)

class MultiHeadAttention(nn.Module):
    """
    Computes Multi-Head Self-Attention from scratch.
    
    MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O  -- [Equation 2 in paper]
    where head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)    -- [Equation 3 in paper]
    """
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
            
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.d_v = d_model // n_heads
        
        # Linear projections for Q, K, and V
        # Paper Section 3.2.2: projections using W^Q, W^K, W^V
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        
        # Scaled dot product attention engine
        self.attention = ScaledDotProductAttention(dropout=dropout)
        
        # Output projection W^O
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor = None):
        # q: (B, L, d_model)
        # k: (B, L, d_model)
        # v: (B, L, d_model)
        
        # Apply projection matrices
        # Shape comment: project d_model to d_model before head splitting
        q_proj = self.q_proj(q) # (B, L, d_model)
        k_proj = self.k_proj(k) # (B, L, d_model)
        v_proj = self.v_proj(v) # (B, L, d_model)
        
        # Split features into h heads using einops
        # Shape comment: rearrange dimensions to separate heads
        Q = rearrange(q_proj, 'b l (h d) -> b h l d', h=self.n_heads) # (B, H, L, d_k)
        K = rearrange(k_proj, 'b l (h d) -> b h l d', h=self.n_heads) # (B, H, L, d_k)
        V = rearrange(v_proj, 'b l (h d) -> b h l d', h=self.n_heads) # (B, H, L, d_v)
        
        # Compute parallel attention for each head
        # Shape comment: compute batched self-attention scores and weights
        out, attn_weights = self.attention(Q, K, V, mask) # out: (B, H, L, d_v), weights: (B, H, L, L)
        
        # Concatenate heads back into a single representation using einops
        # Shape comment: combine H heads of size d_v back into d_model (H * d_v = d_model)
        out = rearrange(out, 'b h l d -> b l (h d)') # (B, L, d_model)
        
        # Apply final output linear projection W^O
        # Shape comment: apply projection to concatenated attention output
        output = self.out_proj(out) # (B, L, d_model)
        output = self.dropout(output) # (B, L, d_model)
        
        return output, attn_weights # output: (B, L, d_model), weights: (B, H, L, L)

class PositionalEncoding(nn.Module):
    """
    Computes Sinusoidal Positional Encoding from scratch.
    
    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        self.d_model = d_model
        
        # Initialize positional encoding matrix with zeros
        pe = torch.zeros(max_len, d_model) # (max_len, d_model)
        
        # Generate sequence position indices (pos)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1) # (max_len, 1)
        
        # Compute division term: 10000^(2i / d_model)
        # Utilizes log space transformation for numerical stability
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * -(math.log(10000.0) / d_model)) # (d_model/2,)
        
        # Fill in even indices (2i) using sine
        pe[:, 0::2] = torch.sin(position * div_term) # (max_len, d_model/2)
        
        # Fill in odd indices (2i+1) using cosine
        pe[:, 1::2] = torch.cos(position * div_term) # (max_len, d_model/2)
        
        # Add a batch dimension of size 1
        pe = pe.unsqueeze(0) # (1, max_len, d_model)
        
        # Register as a buffer so it is persistent and automatically transferred with model device
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, d_model)
        
        # Slice registered positional matrix to match sequence length L
        sliced_pe = self.pe[:, :x.size(1)] # (1, L, d_model)
        
        # Add positional representations to input representations
        output = x + sliced_pe # (B, L, d_model)
        
        return output

    def plot_positional_encoding(self, seq_len: int = 100, save_path: str = None):
        """Generates and saves a publication-quality heatmap of the positional encoding matrix."""
        import matplotlib.pyplot as plt
        import seaborn as sns
        import os
        
        # Retrieve PE slice for sequence length and convert to numpy
        pe_matrix = self.pe[0, :seq_len].cpu().numpy() # (seq_len, d_model)
        
        plt.figure(figsize=(10, 6), dpi=100)
        sns.heatmap(pe_matrix, cmap='RdBu', center=0, 
                    cbar_kws={'label': 'Encoding Value'})
        plt.title('Sinusoidal Positional Encoding Heatmap')
        plt.xlabel('Embedding Dimension (d_model)')
        plt.ylabel('Sequence Position (t)')
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, bbox_inches='tight')
            print(f"Saved positional encoding heatmap to {save_path}")
        plt.close()

if __name__ == "__main__":
    # Smoke check to verify correct shape computations
    print("Verifying Attention Mechanism shapes...")
    B, L, d_model, n_heads = 32, 96, 64, 4
    
    mha = MultiHeadAttention(d_model=d_model, n_heads=n_heads)
    pe = PositionalEncoding(d_model=d_model)
    
    x = torch.randn(B, L, d_model)
    pos_x = pe(x)
    print(f"Positional encoding output shape: {pos_x.shape} (Expected: [32, 96, 64])")
    
    out, weights = mha(pos_x, pos_x, pos_x)
    print(f"MHA Output shape: {out.shape} (Expected: [32, 96, 64])")
    print(f"MHA Attention weights shape: {weights.shape} (Expected: [32, 4, 96, 96])")
    
    # Save positional encoding heatmap test
    pe.plot_positional_encoding(seq_len=96, save_path="plots/positional_encoding_heatmap.png")
