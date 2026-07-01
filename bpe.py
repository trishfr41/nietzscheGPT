from collections import Counter

vocab_size = 3000

def encode(text, vocab: set):
    """
    Optimized greedy left-to-right longest match encoder.
    """
    # Pre-sort vocab by length (longest first)
    sorted_vocab = sorted(vocab, key=len, reverse=True)
    out = []
    k = 0
    n = len(text)
    
    while k < n:
        matched = False
        for token in sorted_vocab:
            if text.startswith(token, k):
                out.append(token)
                k += len(token)
                matched = True
                break
        
        # Fallback if no matching token was found (shouldn't happen if all single chars are in vocab)
        if not matched:
            out.append(text[k])
            k += 1
            
    return out

def decode(tokens):
    """
    Decodes a list of string tokens back into a single string.
    """
    return "".join(tokens)

def bpe_train(text, vocab_size):
    """
    Optimized BPE training that uses consecutive pair merging on a token list.
    """
    # Start with a vocabulary of purely the distinct characters in the text
    vocab = set(text)
    
    # Text represents our current sequences of tokens
    tokens = list(text)
    
    while len(vocab) < vocab_size:
        if len(tokens) < 2:
            break
            
        # Fast consecutive pair counting
        pair_counts = Counter(zip(tokens, tokens[1:]))
        
        if not pair_counts:
            break
            
        # Most common pair
        best_pair = max(pair_counts, key=pair_counts.get)
        new_token = best_pair[0] + best_pair[1]
        
        vocab.add(new_token)
        
        # Merge best_pair in the tokens list
        new_tokens = []
        i = 0
        while i < len(tokens):
            if i < len(tokens) - 1 and tokens[i] == best_pair[0] and tokens[i+1] == best_pair[1]:
                new_tokens.append(new_token)
                i += 2
            else:
                new_tokens.append(tokens[i])
                i += 1
        
        tokens = new_tokens

    return vocab



