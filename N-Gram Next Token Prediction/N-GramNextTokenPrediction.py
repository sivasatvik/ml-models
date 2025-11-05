import torch
import sys
sys.append('../Utils')
import utils1 as utils
import matplotlib.pyplot as plt

def cross_entropy(X, Y, k, lrate=.01, num_iter=1000):
    '''
    Arguments:
        X (n x d FloatTensor): the feature matrix (no bias term)
        Y (n x 1 LongTensor/FloatTensor): integer class labels in {0, ..., k-1}
        k (int): the number of classes (vocabulary size)

    Implementation guidance:
        - Keep shapes consistent: X @ W -> (n x k), W -> (d x k), Y -> (n x 1).
        - Compute p = softmax(X @ W, dim=1).
        - Build one-hot targets T via F.one_hot(Y.view(-1), num_classes=k).float() or
          torch.zeros(n, k, device=X.device).scatter_(1, Y, 1.0).
        - Gradient on logits is (p - T) / n (average over batch, do not sum).
        - Gradient on weights: grad_W = X.t() @ grad_logits.
        - Update W with the given learning rate; keep everything vectorized and in float32.

    Returns:
        d x k FloatTensor: the parameters W
    '''
    n, d = X.shape
    W = torch.zeros(d, k)  # (d x k)
    for _ in range(num_iter):
        logits = X @ W  # (n x k)
        p = torch.softmax(logits, dim=1)  # (n x k)
        T = torch.nn.functional.one_hot(Y.view(-1), num_classes=k).float()  # (n x k)
        gradient = (X.t() @ (p - T)) / n  # (d x k)
        W -= lrate * gradient
    return W

def get_ntp_weights(n, embedding_dim=10):
    '''
    Arguments:
        n (int): the context size (number of previous tokens)
        embedding_dim (int): the size of each word embedding

    Implementation guidance:
        - Use utils.load_ntp_data() to get (tokenized_data, sorted_words, word_to_idx).
        - Build N-grams: for each sentence with length >= n+1, create training samples from every
          sequence of n+1 consecutive words: first n = context, last = target.
        - Use utils.load_random_embeddings(vocab_size, embedding_dim) to get embeddings.
        - Each row of X is the concatenation of embeddings for the n context tokens;
          thus d = n * embedding_dim. Y holds the target word index.
        - Let k = vocab_size = len(sorted_words). Fit W via cross_entropy(X, Y, k) using default hyperparameters.

    Returns:
        d x k FloatTensor: the parameters W (no bias)
    '''
    # Load vocabulary and embeddings
    tokenized_data, sorted_words, word_to_idx = utils.load_ntp_data()
    vocab_size = len(sorted_words)
    embedding_matrix = utils.load_random_embeddings(vocab_size, embedding_dim)  # (vocab_size x embedding_dim)
    X_list = []
    Y_list = []
    # Build N-grams
    for sentence in tokenized_data:
        idxs = [word_to_idx[word] for word in sentence if word in word_to_idx]
        if len(idxs) < n + 1:
            continue
        for i in range(len(idxs) - n):
            context_idxs = idxs[i:i + n]
            target_idx = idxs[i + n]
            context_embeddings = embedding_matrix[context_idxs].reshape(-1)  # d = (n * embedding_dim)
            X_list.append(context_embeddings)
            Y_list.append(target_idx)
    X = torch.stack(X_list)  # (num_samples x d)
    Y = torch.tensor(Y_list)  # (num_samples x 1)
    W = cross_entropy(X, Y, vocab_size)  # (d x k)
    return W

def generate_text(w, n, num_tokens, embedding_dim=10, context = "once upon a time"):
    '''
    Arguments:
        w (d x k FloatTensor): the parameters W (no bias)
        n (int): the context size (expected >= 1)
        num_tokens (int): the number of additional tokens to generate
        embedding_dim (int): the size of each word embedding
        context (str): the initial string provided to the model (at least n tokens)

    Implementation guidance:
        - Use utils.load_ntp_data() and utils.load_random_embeddings() to obtain the vocabulary and embeddings.
        - Tokenize context via the same mapping; if context has more than n tokens, use the last n.
        - At each step: build current feature by concatenating embeddings of the last n token indices (shape d = n*embedding_dim);
          compute logits = w.t() @ feature (shape k); pick next_id = logits.argmax(); append and repeat.

    Returns:
        String: the initial context plus generated words, space-separated
    '''
    # Load vocabulary and embeddings
    _, sorted_words, word_to_idx = utils.load_ntp_data()
    vocab_size = len(sorted_words)
    embedding_matrix = utils.load_random_embeddings(vocab_size, embedding_dim)  # (vocab_size x embedding_dim)

    # Tokenize and index the context
    context_tokens = context.strip().split()
    context_idxs = [word_to_idx[word] for word in context_tokens if word in word_to_idx]
    if len(context_idxs) < n:
        # Pad with the index for the first word in the vocabulary if context is too short
        pad_idx = word_to_idx[sorted_words[0]]
        context_idxs = [pad_idx] * (n - len(context_idxs)) + context_idxs
    else:
        # Use only the last n tokens
        context_idxs = context_idxs[-n:]

    generated_idxs = context_idxs.copy()
    for _ in range(num_tokens):
        feature = torch.cat([embedding_matrix[j] for j in generated_idxs[-n:]])  # (d,)
        logits = feature @ w  # (k,)
        next_id = logits.argmax().item()
        generated_idxs.append(next_id)

    generated_words = [sorted_words[idx] for idx in generated_idxs]
    print("Generated text:", " ".join(generated_words))
    return " ".join(generated_words)

# generate_text(get_ntp_weights(4), 4, 20, context="This dog is a")
# generate_text(get_ntp_weights(4), 4, 20, context="There once lived a")
# generate_text(get_ntp_weights(4), 4, 20, context="I am a disco dancer")
# generate_text(get_ntp_weights(4), 4, 20, context="The meaning of life is")
# generate_text(get_ntp_weights(4), 4, 20, context="In a galaxy far far away")