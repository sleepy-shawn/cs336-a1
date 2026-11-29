import torch
from torch import nn

class Embedding(nn.Module):

    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()

        self.num_embeddings = num_embeddings
        self.embeddig_dim = embedding_dim
        self.device = device
        self.dtype = dtype


    # initialize (vocab_size, d_model)
        self.weight = nn.Parameter(torch.empty(self.num_embeddings, self.embeddig_dim, device=self.device, dtype=self.dtype))
        torch.nn.init.trunc_normal_(self.weight, 0, 1, -3, 3)



    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # pytorch will auto map
        return self.weight[token_ids]