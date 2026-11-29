import torch


def save_checkpoint(model, optimizer, iteration, out):
    m = model.state_dict()
    opt = optimizer.state_dict()
    saved_dict = {"model":m, "optimizer":opt, "iteration" :iteration}
    torch.save(saved_dict, out)
    

def load_checkpoint(src, model, optimizer):
    saved_dict = torch.load(src)
    m = saved_dict['model']
    opt = saved_dict['optimizer']
    iteration = saved_dict['iteration']
    model.load_state_dict(m)
    optimizer.load_state_dict(opt)
    return iteration