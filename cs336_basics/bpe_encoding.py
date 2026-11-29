import numpy as np
def save_ids(input_path, output_path, tokenizer):
    with open(input_path, encoding="utf-8", newline="") as f:
        ids = np.fromiter(tokenizer.encode_iterable(f), dtype=np.uint16)
        np.save(output_path, ids)

