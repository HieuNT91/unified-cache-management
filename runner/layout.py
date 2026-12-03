"""Plain prompt layout: the prompt's own token IDs, unchanged; chunk boundaries are metadata.

The fresh suffix starts at the first 64-aligned position at or before the first question token and holds at least
256 tokens; the context before it is cut every `chunk_size` tokens from position 0 (the last chunk may be shorter).
The context end does not depend on the chunk size, so prompts prepared at two chunk sizes have identical token IDs,
question positions and fresh suffix; only the boundaries differ. Chunk 0 is the exact prefix (never reused).
"""
BLOCK = 64


def context_end(length, first_question):
    end = min(first_question, length - 256) // BLOCK * BLOCK
    if end <= 0:
        raise ValueError('No reusable context before the question')
    return end


def boundaries(length, first_question, chunk_size):
    if chunk_size % BLOCK or chunk_size <= 0:
        raise ValueError('chunk size must be a positive multiple of 64')
    end = context_end(length, first_question)
    bounds = list(range(0, end, chunk_size)) + [end, length]
    if len(bounds) < 4:
        raise ValueError('Prompt is too short for two context chunks at this chunk size')
    return bounds
