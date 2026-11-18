import regex
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
import os
from typing import BinaryIO
from multiprocessing import Pool
from collections import Counter
from collections import defaultdict
from time import perf_counter

def count_chunks(args):
    input_path, start, end, special_pattern = args
    with open(input_path, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")
        segments = []
        if special_pattern:
            segments = regex.split(special_pattern, chunk)
        else: 
            segments = [chunk]

        counts = Counter()
        for segment in segments:
            for match in regex.finditer(PAT, segment):
                tmp = []
                for g in match.group().encode("utf-8"):
                    tmp.append(bytes([g]))
                piece = tuple(tmp)
                counts[piece] = counts[piece] + 1
    return counts



def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))



def train_bpe(
    input_path: str,
    vocab_size: int,
    special_tokens: list[str]
)-> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    
    # Initialize the vocab
    vocab ={}
    for i in range(256):
        vocab[i] = bytes([i])
        
    start = 256
    for token in special_tokens:
        vocab[start] = token.encode("utf-8")
        start += 1

    
    # Pre-tokenization  
    escaped_tokens = []
    for st in special_tokens:
        st = regex.escape(st)
        escaped_tokens.append(st)
    pattern = "|".join(escaped_tokens)
    num_processes = 8

    with open(input_path, "rb") as f:
        boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")
    tasks = [(input_path, start, end, pattern) for start, end in zip(boundaries[:-1], boundaries[1:])]
    pieces = Counter()
    with Pool(num_processes) as pool:
        for chunk_counts in pool.map(count_chunks, tasks):
            pieces.update(chunk_counts)

 

    # Merge Loop
    merges = []
    piece_items = list(pieces.items())
    counts = Counter()
    pair_to_pieces = defaultdict(set)

    for piece_id, (piece, freq) in enumerate(piece_items):
        for i in range(len(piece) - 1):
            pair = (piece[i], piece[i+1])       
            counts[pair] = counts[pair] + freq
            pair_to_pieces[pair].add(piece_id)

    while len(vocab)< vocab_size and counts:
        a, b = max(counts, key= lambda p: (counts[p], p))
        merged_token = a + b
        affected_ids = tuple(pair_to_pieces[(a, b)])
        
        for piece_id in affected_ids:
            piece, freq = piece_items[piece_id]
            new_piece = []
            i = 0
            while i < len(piece):
                if i + 1 < len(piece) and piece[i] == a and piece[i+1] == b:
                    new_piece.append(merged_token)
                    i += 2
                else:
                    new_piece.append(piece[i])
                    i += 1

            new_piece = tuple(new_piece)
            old_pairs = Counter(zip(piece, piece[1:]))
            new_pairs = Counter(zip(new_piece, new_piece[1:]))

            for pair in old_pairs.keys() | new_pairs.keys():
                before = old_pairs[pair]
                after = new_pairs[pair]
                if before == after:
                    continue
                counts[pair] += (after - before) * freq

                if before == 0:
                    pair_to_pieces[pair].add(piece_id)
                elif after == 0:
                    pair_to_pieces[pair].remove(piece_id)
                
                if counts[pair] == 0:
                    del counts[pair]
                    del pair_to_pieces[pair]

            piece_items[piece_id] = (new_piece,freq)

        vocab[len(vocab)] = merged_token
        merges.append((a, b))



    return vocab, merges
