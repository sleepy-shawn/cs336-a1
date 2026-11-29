import torch
from numpy.random import randint
import numpy as np



def data_loader(x, batch_size, context_length, device):
    start_array = randint(0, len(x) - context_length, size=batch_size)
    input_data = []
    target = []
    for s in start_array:
        input_data.append(x[s : s + context_length])
        target.append(x[s + 1 : s + context_length + 1])
    input_data = np.stack(input_data, axis=0)
    target = np.stack(target, axis=0)

    input_data = torch.as_tensor(input_data, dtype=torch.long, device=device)
    target = torch.as_tensor(target, dtype=torch.long, device=device)
    return (input_data, target)


