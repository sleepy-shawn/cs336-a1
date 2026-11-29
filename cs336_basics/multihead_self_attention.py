import torch
from torch import nn
from einops import rearrange
from cs336_basics.linear import Linear
from cs336_basics.rope import Rope
from cs336_basics.scaled_dot_product_attention import scaled_dot_product_attention

class Mhsa(nn.Module):

    def __init__(self, d_model, num_heads, theta=None, max_seq_len=None, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.device = device

        self.q_proj = Linear(d_model, self.d_k * num_heads, device, dtype)
        self.k_proj = Linear(d_model, self.d_k * num_heads, device, dtype)
        self.v_proj = Linear(d_model, self.d_k * num_heads, device, dtype)
        self.o_proj = Linear(self.d_k * num_heads, d_model, device, dtype)

        if theta is not None:
            self.rope = Rope(theta, self.d_k, max_seq_len, device)
        else:
            self.rope = None


        self.max_seq_len = max_seq_len


    def forward(self, x: torch.Tensor, token_positions=None) -> torch.Tensor:
        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)


        seq_len = x.shape[-2]
        causal_mask = torch.tril(torch.ones(seq_len, seq_len, device = self.device, dtype=torch.bool), diagonal=0)

        multi_head_Q = rearrange(Q, "... seq (num_heads head_dim) -> ... num_heads seq head_dim", num_heads = self.num_heads)
        multi_head_K = rearrange(K, "... seq (num_heads head_dim) -> ... num_heads seq head_dim", num_heads = self.num_heads)
        multi_head_V = rearrange(V, "... seq (num_heads head_dim) -> ... num_heads seq head_dim", num_heads = self.num_heads)

        # add rotary
        if token_positions is None:
            token_positions = torch.arange(0, seq_len, device=self.device)
        if self.rope is not None:
            rotary_Q = self.rope(multi_head_Q, token_positions)
            rotary_K = self.rope(multi_head_K, token_positions)
            multi_head_result = scaled_dot_product_attention(rotary_Q, rotary_K, multi_head_V, causal_mask)
        else:
            multi_head_result = scaled_dot_product_attention(multi_head_Q, multi_head_K, multi_head_V, causal_mask)
        merged_heads =  self.o_proj(rearrange(multi_head_result, "... num_heads seq head_dim -> ... seq (num_heads head_dim)", num_heads=self.num_heads, head_dim = self.d_k))
        return merged_heads
    