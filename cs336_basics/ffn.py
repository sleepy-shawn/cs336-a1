import torch
from torch import nn
from einops import einsum
import math

class Feedforward(nn.Module):

    def __init__(self, d_model, d_ff, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.device = device
        self.dtype = dtype

        self.w1_weight = nn.Parameter(torch.empty(d_ff, d_model, device=device, dtype=dtype))
        self.w2_weight = nn.Parameter(torch.empty(d_model, d_ff, device=device, dtype=dtype))
        self.w3_weight = nn.Parameter(torch.empty(d_ff, d_model, device=device, dtype=dtype))

        sigma = math.sqrt(2/(self.d_ff + self.d_model))
        torch.nn.init.trunc_normal_(self.w1_weight, 0, sigma, -3 * sigma, 3 * sigma)
        torch.nn.init.trunc_normal_(self.w2_weight, 0, sigma, -3 * sigma, 3 * sigma)
        torch.nn.init.trunc_normal_(self.w3_weight, 0, sigma, -3 * sigma, 3 * sigma)


    def forward(self, x:torch.Tensor) -> torch.Tensor:
        W1_x = einsum(self.w1_weight, x, "dout din, ... din -> ... dout")

        siLu_x = torch.sigmoid(W1_x) * W1_x

        W3_x = einsum(self.w3_weight, x, "dout din, ... din -> ... dout")

        first_linear_x = siLu_x * W3_x

        result = einsum(self.w2_weight, first_linear_x, "dout din, ... din -> ... dout")

        return result