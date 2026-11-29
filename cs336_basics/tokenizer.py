import pickle
import regex
from collections.abc import Iterable, Iterator
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

class Tokenizer():
    def __init__(self, vocab, merges, special_tokens=None):
        self.vocab = vocab
        self.merges = merges
        if special_tokens == None:
            self.special_tokens = []
        else: 
            self.special_tokens = special_tokens

        for st in self.special_tokens:
            if st.encode("utf-8") not in vocab.values():
                vocab[len(vocab)] = st.encode("utf-8")

        self.mp = {}
        for key, value in self.vocab.items():
            self.mp[value] = key
        

        self.merge_ranks = {}
        for i in range(len(self.merges)):
            self.merge_ranks[self.merges[i]] = i


    @classmethod    
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
        with open(vocab_filepath, "rb") as f:
            vocab = pickle.load(f)
        with open(merges_filepath, "rb") as f:
            merges = pickle.load(f)
        return cls(vocab, merges, special_tokens)


    def encode(self, text:str) -> list[int]:
        result = []
        # step 1: pre-tokenize
        escaped_tokens = []
        for st in sorted(self.special_tokens, key=len, reverse=True):
            st = regex.escape(st)
            escaped_tokens.append(st)
        pattern = "("+ "|".join(escaped_tokens) + ")"

        segments = []
        if self.special_tokens:
            segments = regex.split(pattern, text)
        else: 
            segments = [text]


        for segment in segments:
            if segment in self.special_tokens:
                result.append(self.mp[segment.encode("utf-8")])
                continue
            for match in regex.finditer(PAT, segment):
                tmp = []
                for g in match.group().encode("utf-8"):
                    tmp.append(bytes([g]))
                piece = tuple(tmp)

            # step 2: apply the merges
                while len(piece) != 1:
                    best_pair = None

                    for i in range (len(piece) - 1):
                        current_pair = (piece[i], piece[i + 1])
                        if self.merge_ranks.get(current_pair) == None:
                            continue
                        if not best_pair or self.merge_ranks[current_pair] < self.merge_ranks[best_pair]:
                            best_pair = current_pair

                    if not best_pair:
                        break
                    a, b = best_pair
                    i = 0 
                    new_piece = []
                    while i < len(piece):
                        if i + 1 < len(piece) and piece[i] == a and piece[i + 1] == b:
                            new_piece.append(a+b)
                            i += 2
                        else:
                            new_piece.append(piece[i])
                            i += 1
                    piece = tuple(new_piece)

                for b in piece:
                    result.append(self.mp[b])
        return result

    
    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for str in iterable:
            encode_result = self.encode(str)
            for id in encode_result:
                yield(id)
        return
        
    def decode(self, ids: list[int]) -> str:
        raw_bytes = b"".join (self.vocab[id] for id in ids)
        return raw_bytes.decode("utf-8", errors="replace")
    

  