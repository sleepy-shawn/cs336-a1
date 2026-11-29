import torch
from torch import nn
from cs336_basics.rmsnorm import Rmsnorm
from cs336_basics.multihead_self_attention import Mhsa
from cs336_basics.ffn import Feedforward



class Transformer_Block(nn.Module):

    def __init__(self, d_model, num_heads, d_ff, max_seq_len = None, theta= None, device=None, dtype=None):
        super().__init__()
        
        self.norm1_block = Rmsnorm(d_model, device=device,dtype=dtype)
        self.norm2_block = Rmsnorm(d_model, device=device,dtype=dtype)
        self.ffn_block = Feedforward(d_model, d_ff, device, dtype)
        self.attn_block = Mhsa(d_model, num_heads, theta, max_seq_len,device=device, dtype=dtype)


    def forward(self, x: torch.Tensor):
        attn_input = self.norm1_block(x)
        attn_output = self.attn_block(attn_input)
        x_after_attn = attn_output + x

        ffn_input = self.norm2_block(x_after_attn)
        ffn_output = self.ffn_block(ffn_input)
        output = x_after_attn + ffn_output

        return output
    