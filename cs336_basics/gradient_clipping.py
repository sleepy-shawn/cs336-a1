from einops import reduce
import torch
def gradient_clipping(params, max_l2_norm = 1.0):
    l2_norm_sum = 0
    update_params = []
    for p in params:
        if p.grad is None:
            continue

        l2_norm = reduce(p.grad ** 2, "... -> 1", "sum")
        l2_norm_sum += l2_norm
        update_params.append(p)

    if update_params == []:
        return 
    l2_norm_sum_sqrt = torch.sqrt(l2_norm_sum)
    if l2_norm_sum_sqrt > max_l2_norm:
        scale = max_l2_norm / (l2_norm_sum_sqrt + 1e-6)
        for p in update_params:
            p.grad.mul_(scale)

    return 
    
