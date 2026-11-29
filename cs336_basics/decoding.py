from cs336_basics.softmax import decode_softmax
import torch
def decoding(token_ids,model, temperature, top_p, end_id, max_new_tokens):
    # batch = 1 case
    for _ in range(max_new_tokens):
        logits = model(token_ids)[:, -1, :] 
        prob = decode_softmax(logits, -1, temperature)

        # top-p sampling
        sorted_prob, indices = torch.sort(prob, -1, descending=True)
        accumulated_prob = torch.cumsum(sorted_prob, dim = -1) - sorted_prob
        mask = accumulated_prob >= top_p
        sorted_prob[mask] = 0
        sampled_token = torch.multinomial(sorted_prob,num_samples=1)
        output_id = torch.gather(indices, dim=-1, index=sampled_token)    
        if output_id.item() == end_id:
            return token_ids
        token_ids = torch.cat(token_ids, output_id, dim = -1)
        
    return token_ids