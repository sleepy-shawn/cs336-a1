from cs336_basics.softmax import decode_softmax
import torch
from einops import rearrange
def decoding(token_ids,model, temperature, top_p, end_id, max_new_tokens):
    finished = torch.zeros(token_ids.shape[0], dtype = torch.bool, device =token_ids.device)
    prompt_len = token_ids.shape[1]
    
    for _ in range(max_new_tokens):
        logits = model(token_ids)[:, -1, :] 
        prob = decode_softmax(logits, -1, temperature)

        # top-p sampling
        sorted_prob, indices = torch.sort(prob, -1, descending=True)
        accumulated_prob = torch.cumsum(sorted_prob, dim = -1) - sorted_prob
        mask = accumulated_prob >= top_p
        sorted_prob[mask] = 0
        sampled_token = torch.multinomial(sorted_prob,num_samples=1)
        output_ids = torch.gather(indices, dim=-1, index=sampled_token)  
        output_ids = torch.masked_fill(output_ids, finished.unsqueeze(-1), end_id)
        is_eos = output_ids.squeeze(-1) == end_id
        finished = finished | is_eos # each element or 
        token_ids = torch.cat([token_ids, output_ids], dim = -1)
        if finished.all():
            break
        
    
    suffix = token_ids[:, prompt_len:]
    if_end = suffix == end_id
    end_start = torch.cunsum(if_end, dim = -1)
    result_mask = end_start == 0


    return suffix, result_mask