import pickle


from cs336_basics.train_bpe import train_bpe

if __name__ == "__main__":
    vocabs, merges = train_bpe(
        "../data/owt_train.txt",
        10000,
        ["<|endoftext|>"],
    )

    with open("owt_vovabs.pkl", "wb") as f:
        pickle.dump(vocabs, f)
    with open("owt_merges.pkl", "wb") as f:
        pickle.dump(merges, f)