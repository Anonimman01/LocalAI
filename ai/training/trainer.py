import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from ai.transformer.model import NeuroLiteModel

class Trainer:
    """
    Handles the training loop for the NeuroLite model.
    Includes mixed precision training and gradient accumulation.
    """
    def __init__(self, model: NeuroLiteModel, config: dict, dataloader: DataLoader):
        self.device = torch.device(config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
        self.model = model.to(self.device)
        self.dataloader = dataloader
        
        self.epochs = config.get('epochs', 10)
        self.learning_rate = config.get('learning_rate', 3e-4)
        self.gradient_accumulation_steps = config.get('gradient_accumulation_steps', 4)
        
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.learning_rate)
        # Using CrossEntropy over vocabulary dimension
        self.criterion = nn.CrossEntropyLoss(ignore_index=-100)
        
        self.scaler = torch.cuda.amp.GradScaler(enabled=(self.device.type == 'cuda'))

    def train(self):
        print(f"Starting training on {self.device}...")
        self.model.train()
        
        for epoch in range(self.epochs):
            total_loss = 0.0
            
            pbar = tqdm(self.dataloader, desc=f"Epoch {epoch+1}/{self.epochs}")
            for step, batch in enumerate(pbar):
                # batch comprises (input_ids, labels)
                input_ids = batch['input_ids'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                with torch.cuda.amp.autocast(enabled=(self.device.type == 'cuda')):
                    logits = self.model(input_ids)
                    
                    # Shift logits and labels for next-token prediction
                    shift_logits = logits[..., :-1, :].contiguous()
                    shift_labels = labels[..., 1:].contiguous()
                    
                    loss = self.criterion(shift_logits.view(-1, self.model.lm_head.out_features), shift_labels.view(-1))
                    loss = loss / self.gradient_accumulation_steps

                self.scaler.scale(loss).backward()
                
                if (step + 1) % self.gradient_accumulation_steps == 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad(set_to_none=True)
                
                total_loss += loss.item() * self.gradient_accumulation_steps
                pbar.set_postfix({'loss': f"{loss.item() * self.gradient_accumulation_steps:.4f}"})
                
            avg_loss = total_loss / len(self.dataloader)
            print(f"Epoch {epoch+1} completed. Average Loss: {avg_loss:.4f}")
            self.save_checkpoint(epoch)

    def save_checkpoint(self, epoch: int):
        path = f"ai/checkpoints/neurolite_epoch_{epoch}.pt"
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, path)
        print(f"Saved checkpoint to {path}")
