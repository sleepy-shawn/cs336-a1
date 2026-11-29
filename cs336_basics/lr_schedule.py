import math

def lr_schedule(t, max_lr, min_lr, t_warm, t_final):
    # warm up
    if t < t_warm:
        return t/t_warm * max_lr
    
    if t > t_final:
        return min_lr
    
    return min_lr + (max_lr-min_lr) * (1 + math.cos(math.pi * (t-t_warm) / (t_final - t_warm))) * 0.5
