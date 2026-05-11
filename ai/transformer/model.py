import torch
import torch.nn as nn
from ai.transformer.blocks import TransformerBlock

class NeuroLiteModel(nn.Module):
    """
    Main causal language model for NeuroLite Engine.
    Supports KV caching via custom inference strategies.
    """
    def __init__(self, vocab_size: int, max_seq_len: int, embed_dim: int, num_heads: int, num_layers: int, ff_dim: int):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.position_embedding = nn.Embedding(max_seq_len, embed_dim)
        
        self.layers = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, ff_dim)
            for _ in range(num_layers)
        ])
        
        self.ln_f = nn.LayerNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)
        
        # Tie weights (optional precision tuning)
        self.lm_head.weight = self.token_embedding.weight

    def _generate_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        mask = torch.tril(torch.ones(seq_len, seq_len, device=device)).view(1, 1, seq_len, seq_len)
        return mask

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = input_ids.size()
        device = input_ids.device
        
        # Embeddings
        tok_emb = self.token_embedding(input_ids)
        positions = torch.arange(0, seq_len, device=device).unsqueeze(0)
        pos_emb = self.position_embedding(positions)
        
        x = tok_emb + pos_emb
        mask = self._generate_causal_mask(seq_len, device)
        
        for layer in self.layers:
            x = layer(x, mask)
            
        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits
