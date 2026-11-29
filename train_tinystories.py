import pickle
from cs336_basics.train_bpe import train_bpe

if __name__ == "__main__":
    vocabs, merges = train_bpe(
        "../data/TinyStoriesV2-GPT4-train.txt",
        10000,
        ["<|endoftext|>"],
    )

    with open("tinystories_vocabs.pkl", "wb") as f:
        pickle.dump(vocabs, f)
    with open("tinystories_merges.pkl", "wb") as f:
        pickle.dump(merges, f)