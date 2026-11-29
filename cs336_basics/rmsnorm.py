import torch
from torch import nn
from einops import reduce

# root mean square normalization

class Rmsnorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))



    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x_shape: batch_size, sequence_length, d_model

        in_dtype = x.dtype
        x = x.to(torch.float32)
        sum_square_x = reduce(x ** 2, "b s d -> b s 1", "mean")
        rms_a = torch.sqrt(self.eps + sum_square_x)
        x_norm = x / rms_a
        # auto broadcast
        result = x_norm * self.weight
        return result.to(in_dtype)