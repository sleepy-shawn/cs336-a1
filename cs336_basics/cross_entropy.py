import torch
from einops import reduce, rearrange

def cross_entropy(logits, targets):

    # substract the largest element for numerical stability
    maximum = torch.amax(logits, dim=-1, keepdim=True)
    log_sum_exp_shifted = torch.log(reduce(torch.exp(logits-maximum), "... vocab_size -> ... 1", "sum"))
    targets = rearrange(targets, "... -> ... 1")
    target_logit = torch.gather(logits, -1, targets)
    return reduce(maximum - target_logit + log_sum_exp_shifted, "... -> 1", "mean")


    