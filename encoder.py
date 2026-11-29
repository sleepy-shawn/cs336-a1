from cs336_basics.bpe_encoding import save_ids
from cs336_basics.tokenizer import Tokenizer


if __name__ == "__main__":
    ts_input_path_train = "../data/TinyStoriesV2-GPT4-train.txt"
    ts_input_path_val = "../data/TinyStoriesV2-GPT4-valid.txt"
    owt_input_path_train = "../data/owt_train.txt"
    owt_input_path_val = "../data/owt_valid.txt"

    ts_output_path_train = "../data/TinyStoriesV2-GPT4-train_output.npy"
    ts_output_path_val = "../data/TinyStoriesV2-GPT4-valid_output.npy"
    owt_output_path_train = "../data/owt_train_output.npy"
    owt_output_path_val = "../data/owt_valid_output.npy"

    tinystories_tokenizer = Tokenizer.from_files("tinystories_vocabs.pkl", "tinystories_merges.pkl", special_tokens=["<|endoftext|>"])
    owt_tokenizer = Tokenizer.from_files("owt_vocabs.pkl", "owt_merges.pkl", special_tokens=["<|endoftext|>"])

    save_ids(ts_input_path_train, ts_output_path_train, tinystories_tokenizer)
    save_ids(ts_input_path_val, ts_output_path_val, tinystories_tokenizer)
    save_ids(owt_input_path_train, owt_output_path_train, owt_tokenizer)
    save_ids(owt_input_path_val, owt_output_path_val, owt_tokenizer)