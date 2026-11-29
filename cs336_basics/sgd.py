import torch
import math
from torch import nn
from collections.abc import Callable, Iterable
from typing import Optional

class SGD(torch.optim.Optimizer):

    def __init__(self, params, lr):
    
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr}
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        # modify parameter in place
        # p.data, p.grad
        loss = None if closure is None else closure()

        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p]
                t = state.get("t", 0)
                grad = p.grad.data
                p.data -= lr/math.sqrt(t+1) * grad
                state["t"] = t + 1

        return loss
    