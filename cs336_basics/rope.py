import torch
from torch import nn
from einops import rearrange
import math


class Rope(nn.Module):

    def __init__(self, theta:float, d_k: int, max_seq_len:int, device=None):
        super().__init__()
        freq = torch.pow(theta, torch.arange(0, d_k // 2, device=device) * (-2) / d_k)
        pos_id = torch.arange(0, max_seq_len, device=device) 
        pos_id = rearrange(pos_id, "d -> d 1")

        table = pos_id * freq # shape(max_seq_len, d_k //2)
        self.register_buffer("cos_cache", torch.cos(table), persistent=False)
        self.register_buffer("sin_cache", torch.sin(table), persistent=False)



    def forward(self, x:torch.Tensor, token_positions:torch.Tensor) -> torch.Tensor:
        cos_cache = self.cos_cache[token_positions] # b, s, d_k //2
        sin_cache = self.sin_cache[token_positions]

        a = x[..., 0::2] # b, s, d_k // 2
        b = x[..., 1::2]

        a_rotary = a * cos_cache - b * sin_cache
        b_rotary = a * sin_cache + b * cos_cache

        result = torch.stack([a_rotary, b_rotary], dim = -1)
        result = rearrange(result, "... pair component -> ... (pair component)")
        return result
    