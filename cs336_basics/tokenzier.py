import pickle
import regex
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

class Tokenizer():
    def __init__(self, vocab, merges, special_tokens=None):
        self.vocab = vocab
        self.merges = merges
        if special_tokens == None:
            special_tokens = []
        for st in special_tokens:
            if st.encode("utf-8") not in vocab.values():
                vocab[len(vocab)] = st.encode("utf-8")
        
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
        for st in self.special_tokens:
            st = regex.escape(st)
            escaped_tokens.append(st)
        pattern = "|".join(escaped_tokens)

        segments = []
        if pattern:
            segments = regex.split(pattern, text)
        else: 
            segments = [text]

        pieces = []
        for segment in segments:
            for match in regex.finditer(PAT, segment):
                tmp = []
                for g in match.group().encode("utf-8"):
                    tmp.append(bytes([g]))
                piece = tuple(tmp)
                pieces.append(piece)

        # step 2: apply the merges
        for piece in pieces:
            while len(piece) != 1:
                flag = False
                for pair in self.merges:
                    a, b = pair
                    new_piece = []
                    i = 0
                    while i < len(piece):
                        if i + 1 < len(piece) and piece[i] == a and piece[i+1] == b:
                            new_piece.append(a + b)
                            i += 2
                            flag = True
                        else:
                            new_piece.append(piece[i])
                            i += 1
                    piece = new_piece
                if flag == False:
                    break                        
            for bytes in piece:
                result.append(self.vocabs[bytes])
        return result




    
    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:


    def decode(self, ids: list[int]) -> str:

