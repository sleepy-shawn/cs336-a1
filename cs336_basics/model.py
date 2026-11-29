import torch
from torch import nn
from cs336_basics.transformer_block import Transformer_Block
from cs336_basics.embedding import Embedding
from cs336_basics.rmsnorm import Rmsnorm
from cs336_basics.linear import Linear


class Model(nn.Module):

    def __init__(self, vocab_size, num_layers, d_model, num_heads, d_ff, context_length = None, theta= None, device=None, dtype=None):
        super().__init__()
        self.token_embeddings = Embedding(vocab_size, d_model, device, dtype)
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            layer = Transformer_Block(d_model, num_heads, d_ff, context_length, theta, device=device, dtype=dtype)
            self.layers.append(layer)
        self.ln_final = Rmsnorm(d_model, device=device, dtype=dtype)
        self.lm_head = Linear(d_model, vocab_size, device, dtype)


    def forward(self, token_ids):
        x = self.token_embeddings(token_ids)
        for layer in self.layers:
            x = layer(x)
        x = self.ln_final(x)
        logits = self.lm_head(x)
        
        return logits


