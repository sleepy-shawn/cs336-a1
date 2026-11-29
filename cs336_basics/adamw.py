import torch
import math
from torch import nn
from collections.abc import Callable, Iterable
from typing import Optional

class AdamW(torch.optim.Optimizer):

    def __init__(self, params, lr, betas = (0.9, 0.999), weight_decay = 0.01, eps=1e-8):
        
        defaults = {"lr":lr, "betas":betas, "weight_decay":weight_decay, "eps":eps}
        super().__init__(params, defaults)


    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()

        with torch.no_grad():
            for group in self.param_groups:
                lr = group["lr"]
                betas = group["betas"]
                beta1 = betas[0]
                beta2 = betas[1]
                weight_decay = group["weight_decay"]
                eps = group["eps"]

                for p in group["params"]:
                    if p.grad is None:
                        continue

                    state = self.state[p]
                    if 't' not in state:
                        state['m'] = torch.zeros_like(p)
                        state['v'] = torch.zeros_like(p)
                        state['t'] = 1

                    
                    t = state['t']
                    m = state['m']
                    v = state['v']
                    grad = p.grad
                    lrt = lr * math.sqrt(1-math.pow(beta2, t)) / (1-math.pow(beta1, t))
                    p.data -= weight_decay*lr*p.data

                    m = beta1 * m + (1-beta1) * grad
                    v = beta2 * v + (1-beta2) * grad ** 2
                    p.data -= lrt * m / (eps + torch.sqrt(v))

                    state["t"] = t + 1
                    state["m"] = m
                    state["v"] = v

        return loss
    