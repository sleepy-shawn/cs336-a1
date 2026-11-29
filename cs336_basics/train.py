import torch
import argparse
import wandb
from cs336_basics.data_loader import data_loader
import numpy as np
from cs336_basics.model import Model
from cs336_basics.adamw import AdamW
from cs336_basics.cross_entropy import cross_entropy
from cs336_basics.gradient_clipping import gradient_clipping
from cs336_basics.lr_schedule import lr_schedule
from cs336_basics.checkpointing import save_checkpoint
import time

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-data", required=True)
    parser.add_argument("--batch-size", type = int, required=True)
    parser.add_argument("--steps", type = int, required=True)
    parser.add_argument("--lr", type = float, required=True)
    parser.add_argument("--context-length", default=1024, type=int, required=True)
    parser.add_argument("--vocab-size", type = int, required=True)
    parser.add_argument("--num-layers", type=int, required=True)
    parser.add_argument("--d-model", type=int, required=True)
    parser.add_argument("--num-heads", type=int, required=True)
    parser.add_argument("--d-ff", type = int, required=True)
    parser.add_argument("--theta", type=float, required=True)
    parser.add_argument("--betas", type = float, nargs=2,required=True)
    parser.add_argument("--weight-decay", type=float, required=True)
    parser.add_argument("--eps", type=float, required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-l2-norm", type=float, required=True)
    parser.add_argument("--max-lr", type=float, required=True)
    parser.add_argument("--min-lr",type=float, required=True)
    parser.add_argument("--t-warm", type=int, required=True)
    parser.add_argument("--t_final", type=int, required=True)
    parser.add_argument("--seed", type=int, default = 42)
    parser.add_argument("--val-data", type = int, required=True)
    parser.add_argument("--val-batch-size", required=True)

    device = "cuda:0"
    dtype = torch.float32

    args = parser.parse_args()
    train_data = args.train_data
    batch_size = args.batch_size
    steps = args.steps
    lr = args.lr
    context_length = args.context_length
    vocab_size = args.vocab_size
    num_layers = args.num_layers
    d_model = args.d_model
    num_heads = args.num_heads
    d_ff = args.d_ff
    theta = args.theta
    betas = args.betas
    weight_decay = args.weight_decay
    eps = args.eps
    output_dir = args.output_dir
    max_l2_norm = args.max_l2_norm
    max_lr =args.max_lr
    min_lr = args.min_lr
    t_warm = args.t_warm
    t_final = args.t_final
    seed = args.seed
    val_data = args.val_data
    val_batch_size = args.val_batch_size

    torch.manual_seed(seed)
    np.random.seed(seed)

    model = Model(vocab_size, num_layers, d_model, num_heads, d_ff, context_length, theta, device, dtype)
    params = model.parameters()
    optimizer = AdamW(params, lr, betas, weight_decay, eps)
    data = np.load(train_data, mmap_mode="r")
    val_data = np.load(val_data, mmap_mode='r')
    config = {
        "batch_size" : batch_size,
        "context_length" :context_length,
        "seed" : seed
    }
    run = wandb.init(project="cs336-assignment1", config=config)
    start_time = time.perf_counter()
    for t in range(steps):
        input_data, target = data_loader(data, batch_size, context_length, device=device)
        optimizer.zero_grad()
        logits = model(input_data)
        loss = cross_entropy(logits, target)
        loss.backward()

        params = model.parameters()
        gradient_clipping(params, max_l2_norm)
        lr = lr_schedule(t, max_lr, min_lr, t_warm, t_final)
        optimizer.param_groups[0]['lr'] = lr
        optimizer.step()

        elapsed_time = time.perf_counter()- start_time
        if ((t + 1) % 100 == 0):
            print(f"step = {t + 1}")
            print(f"train_loss = {loss.item()}")
            print(f"lr = {lr}")
            print(f"elapsed time = {elapsed_time}")
            train_log = {
                "step" : t + 1,
                "elapsed_time" : elapsed_time,
                "lr" : lr,
                "train_loss" : loss.item()
            }
            run.log(train_log)
        
        if ((t + 1) % 1000 == 0):
            path = output_dir + f"/step {t + 1}"
            save_checkpoint(model, optimizer, t + 1, path)
            model.eval()
            with torch.no_grad():
                val_inputs, target = data_loader(val_data, val_batch_size, context_length, device=device)
                val_logits = model(val_inputs)
                val_loss = cross_entropy(val_logits, target)
                print(f"val_loss : {val_loss.item()}")
                val_log = {
                    "step" : t + 1,
                    "elapsed_time" : elapsed_time,
                    "lr" : lr,
                    "val_loss" : val_loss.item()
                }
                run.log(val_log)
            model.train()
    run.finish()