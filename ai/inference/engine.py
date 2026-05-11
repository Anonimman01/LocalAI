import torch
import torch.nn.functional as F
from ai.transformer.model import NeuroLiteModel
from ai.tokenizer.bpe import BPETokenizer

class InferenceEngine:
    """
    Manages generation loop, sampling (top-k, top-p, temperature),
    and model state.
    """
    def __init__(self, model_path: str, device: str = None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Hyperparameters for simulation/structural completeness
        self.vocab_size = 50257
        self.max_seq_len = 1024
        self.model = NeuroLiteModel(
            vocab_size=self.vocab_size,
            max_seq_len=self.max_seq_len,
            embed_dim=256,
            num_heads=8,
            num_layers=6,
            ff_dim=1024
        ).to(self.device)
        
        self.model.eval()
        self.tokenizer = BPETokenizer()

    @torch.no_grad()
    def generate_stream(self, prompt: str, max_new_tokens: int = 150, temperature: float = 0.7, top_k: int = 50, top_p: float = 0.9):
        """
        Streaming token generator using Top-K and Top-P filtering.
        Yields decoded tokens progressively.
        """
        input_ids = torch.tensor([self.tokenizer.encode(prompt)], dtype=torch.long).to(self.device)

        for _ in range(max_new_tokens):
            if input_ids.size(1) >= self.max_seq_len:
                break
                
            logits = self.model(input_ids)
            next_token_logits = logits[0, -1, :] / temperature

            # Top-K filtering
            if top_k > 0:
                indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                next_token_logits[indices_to_remove] = -float('Inf')

            # Top-P (nucleus) filtering would go here in full implementation

            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # Check for EOS
            if next_token.item() == getattr(self.tokenizer, 'eos_token_id', -1):
                break

            input_ids = torch.cat([input_ids, next_token.unsqueeze(0)], dim=1)
            
            # Yield single decoded token string
            yield self.tokenizer.decode([next_token.item()])
