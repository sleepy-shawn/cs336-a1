import torch
from einops import einsum 
import math
from cs336_basics.softmax import softmax


def scaled_dot_product_attention(q:torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask=None) -> torch.Tensor:
    dk = q.shape[-1]
    attention_score = einsum(q, k, "... qlen dk, ... klen dk -> ... qlen klen") / math.sqrt(dk)
    if mask != None:
        attention_score = attention_score.masked_fill(~mask, -math.inf)
    attention_map = softmax(attention_score, i = -1)
    return einsum(attention_map, v, "... qlen klen, ... klen dv  -> ... qlen dv")

