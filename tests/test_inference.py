import pytest
import torch
from ai.transformer.model import NeuroLiteModel

def test_model_forward_pass():
    model = NeuroLiteModel(
        vocab_size=1000, 
        max_seq_len=128, 
        embed_dim=64, 
        num_heads=2, 
        num_layers=2, 
        ff_dim=128
    )
    # Batch size 2, seq len 10
    dummy_input = torch.randint(0, 1000, (2, 10))
    output = model(dummy_input)
    
    assert output.shape == (2, 10, 1000), "Output shape should match (batch, seq, vocab)"
    assert not torch.isnan(output).any(), "Model output contains NaNs!"
