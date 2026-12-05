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


def document_boundaries(length, first_question, starts):
    """Document layout: one reusable chunk per retrieved document. `starts` are the token positions where documents
    begin (the first one ends chunk 0, the exact prefix holding the instruction). Engine KV blocks are 64 tokens, so
    every start is rounded down to a multiple of 64 (a chunk may begin with up to 63 tokens of the previous document);
    starts that round onto the same block merge. The context ends as in the plain layout."""
    end = context_end(length, first_question)
    cuts = sorted({s // BLOCK * BLOCK for s in starts if 0 < s // BLOCK * BLOCK < end})
    bounds = [0] + cuts + [end, length]
    if len(bounds) < 4:
        raise ValueError('Prompt is too short for two context chunks')
    return bounds
