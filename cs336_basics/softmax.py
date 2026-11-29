import torch


def softmax(x:torch.Tensor, i:int) -> torch.Tensor:
    maximum = torch.amax(x, dim=i, keepdim=True)
    exp_x = torch.exp(x - maximum)
    result = exp_x / torch.sum(exp_x, dim=i, keepdim=True)
    return result



def decode_softmax(x:torch.Tensor, i:int, temperature) -> torch.Tensor:
    
    exp_x = torch.exp(x / temperature)
    result = exp_x / torch.sum(exp_x, dim=i, keepdim=True)
    return result