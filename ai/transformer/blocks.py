import torch
import torch.nn as nn
from ai.transformer.attention import MultiHeadAttention
from ai.transformer.feedforward import PositionwiseFeedForward

class TransformerBlock(nn.Module):
    """
    A unified decoder-only transformer block for the NeuroLite Engine.
    Uses LayerNorm before sub-layers (Pre-Norm architecture) for better training stability.
    """
    def __init__(self, embed_dim: int, num_heads: int, ff_dim: int, dropout: float = 0.1):
        super().__init__()
        self.attention = MultiHeadAttention(embed_dim, num_heads, dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        
        self.feed_forward = PositionwiseFeedForward(embed_dim, ff_dim, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        # Pre-Norm Attention
        attn_out = self.attention(self.norm1(x), mask=mask)
        x = x + self.dropout(attn_out)
        
        # Pre-Norm FeedForward
        ff_out = self.feed_forward(self.norm2(x))
        x = x + self.dropout(ff_out)
        
        return x
