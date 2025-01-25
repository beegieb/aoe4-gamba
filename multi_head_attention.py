import torch
import torch.nn as nn
from torch.nn import functional as F
from dataclasses import dataclass

            
@dataclass
class ModelConfig:
    vocab_size: 100
    block_size: int = 5
    n_embed: int = 16
    n_head: int = 4
    n_layer: int = 1
    expand_factor: int = 4
    dropout: int = 0.1
    softmax_attention: bool = False
    use_mask: bool = False
    
    def __post_init__(self):
        self.head_size: int = self.n_embed // self.n_head

@dataclass
class TrainConfig:
    device: str ='cuda' if torch.cuda.is_available() else 'cpu'
    batch_size: int = 32
    max_iters: int = 100
    eval_interval: int = 300
    eval_iters = 50
    learning_rate = 4e-4
    

class Head(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.key = nn.Linear(config.n_embed, config.head_size, bias=False)
        self.query = nn.Linear(config.n_embed, config.head_size, bias=False)
        self.value = nn.Linear(config.n_embed, config.head_size, bias=False)
        self.dropout = nn.Dropout(config.dropout)
        self.softmax_attention = config.softmax_attention
        self.use_mask = config.use_mask

        if not self.softmax_attention:
            self.ln = nn.LayerNorm(config.head_size)

    def forward(self, x):
        B,T,C = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2, -1) * C ** -0.5

        if self.softmax_attention:
            if self.use_mask:
                wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
            wei = F.softmax(wei, dim=-1)
        else:
            if self.use_mask:
                wei = wei.masked_fill(self.tril[:T, :T] == 0, float(0))

        v = self.value(x)
        
        if not self.softmax_attention:
            v = self.ln(v)
        
        out = wei @ v
        return out


class FeedForward(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.n_embed, config.expand_factor * config.n_embed),
            nn.ReLU(),
            nn.Linear(config.expand_factor * config.n_embed, config.n_embed),
            nn.Dropout(config.dropout)
        )

    def forward(self, x):
        return self.net(x)
    

class MultiHeadAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.heads = nn.ModuleList([Head(config) for _ in range(config.n_head)])
        self.proj = nn.Linear(config.head_size * config.n_head, config.n_embed)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.proj(out)
        out = self.dropout(out)
        return out
    

class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        
        self.sa = MultiHeadAttention(config)
        self.ffwd = FeedForward(config)
        self.layer_norm1 = nn.LayerNorm(config.n_embed)
        self.layer_norm2 = nn.LayerNorm(config.n_embed)

    def forward(self, x):
        x = x + self.sa(self.layer_norm1(x))
        x = x + self.ffwd(self.layer_norm2(x))
        return x
        


