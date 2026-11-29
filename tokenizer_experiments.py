from cs336_basics.tokenizer import Tokenizer
from itertools import islice
from time import perf_counter

def measure(docs, tokenizer):
    total_bytes = sum(len(doc.encode("utf-8")) for doc in docs)

    start = perf_counter()

    total_tokens = sum(len(tokenizer.encode(doc)) for doc in docs)

    elapsed = perf_counter() - start
    return total_bytes/ total_tokens, total_bytes / elapsed

def read_documents(path):
    parts = []
    with open(path, encoding = "utf-8") as f:
        for line in f:
            segments = line.split("<|endoftext|>")

            for segment in segments[:-1]:
                parts.append(segment)
                doc = "".join(parts)
                parts =[]
                if doc.strip():
                    yield doc
            parts.append(segments[-1])
    
    doc = "".join(parts)
    if doc.strip():
        yield doc

if __name__ == "__main__":
    tinystories_tokenizer = Tokenizer.from_files("tinystories_vocabs.pkl", "tinystories_merges.pkl")
    owt_tokenizer = Tokenizer.from_files("owt_vocabs.pkl", "owt_merges.pkl")

    ts_path = "../data/TinyStoriesV2-GPT4-train.txt"
    owt_path = "../data/owt_train.txt"
    ts_docs = list(islice(read_documents(ts_path), 10))
    owt_docs = list(islice(read_documents(owt_path), 10))
        
    ts_ratio, ts_speed = measure(ts_docs, tinystories_tokenizer)
    owt_ratio, owt_speed = measure(owt_docs, owt_tokenizer)
    cross_ratio, _ = measure(ts_docs, owt_tokenizer)

    print(f"TinyStories / TinyStories: {ts_ratio:.2f} bytes/token")
    print(f"OpenWebText / OpenWebText: {owt_ratio:.2f} bytes/token")
    print(f"owt / tiny : {cross_ratio:.2f} bytes/token")
    print(f"TinyStories throughput: {ts_speed:,.0f} bytes/s")
    print(f"OpenWebText throughput: {owt_speed:,.0f} bytes/s")
    print(f"Pile estimate with OpenWebText tokenizer: {825e9 / owt_speed / 3600:.1f} h")