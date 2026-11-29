import torch
from torch import nn
import math
from einops import einsum

class Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        # superclass constructor
        super().__init__()


        self.din = in_features
        self.dout = out_features
        self.device = device
        self.dtype = dtype

        # construct and store parameter
        self.weight = nn.Parameter(torch.empty(self.dout, self.din, device=self.device, dtype = self.dtype))

        # initializer
        sigma = math.sqrt(2/(self.din + self.dout))
        torch.nn.init.trunc_normal_(self.weight, 0, sigma, -3 * sigma, 3 * sigma)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return einsum(self.weight, x, "d_out d_in, ... d_in -> ... d_out")
    
