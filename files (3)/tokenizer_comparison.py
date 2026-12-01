"""Task 2: BPE vs WordPiece vs SentencePiece (Unigram) on the same corpus.
Pure-Python implementations so the algorithmic differences are visible."""
import math, re
from collections import Counter

CORPUS = """
Tokenization splits text into smaller units called tokens. Language models read tokens, not raw text.
Modern language models learn subword tokenization from large corpora. Subword units handle rare words well.
The tokenizer learns frequent pieces of words, so common words stay whole while rare words are split.
Training a tokenizer is cheap, but training a language model is expensive. Learning rates matter in training.
Transformers process sequences of tokens in parallel. Attention lets transformers relate tokens to each other.
Unhappiness is a rare word, but happy and happiness are common. Unhappy people learn and relearn.
Tokenizers differ in how they merge pieces: some merge by frequency and others merge by likelihood.
A good tokenizer compresses text, keeps the vocabulary small, and handles new languages and new words.
""".lower()
WORDS = re.findall(r"[a-z]+", CORPUS)
NUM_MERGES = 45

# ---------------- BPE ----------------
def train_bpe(words, n):
    vocab = Counter(tuple(w) + ("</w>",) for w in words)
    merges = []
    for _ in range(n):
        pairs = Counter()
        for sym, f in vocab.items():
            for a, b in zip(sym, sym[1:]):
                pairs[(a, b)] += f
        if not pairs: break
        best = max(pairs, key=pairs.get)          # most FREQUENT pair
        merges.append(best)
        new = Counter()
        for sym, f in vocab.items():
            out, i = [], 0
            while i < len(sym):
                if i < len(sym) - 1 and (sym[i], sym[i + 1]) == best:
                    out.append(sym[i] + sym[i + 1]); i += 2
                else:
                    out.append(sym[i]); i += 1
            new[tuple(out)] += f
        vocab = new
    return merges

def bpe_tokenize(word, merges):
    sym = list(word) + ["</w>"]
    for a, b in merges:                            # apply merges in learned order
        i = 0
        while i < len(sym) - 1:
            if sym[i] == a and sym[i + 1] == b: sym[i:i + 2] = [a + b]
            else: i += 1
    return sym

# ---------------- WordPiece ----------------
def train_wordpiece(words, n):
    wc = Counter(words)
    splits = {w: [w[0]] + ["##" + c for c in w[1:]] for w in wc}
    vocab = {t for s in splits.values() for t in s}
    for _ in range(n):
        tf, pf = Counter(), Counter()
        for w, f in wc.items():
            s = splits[w]
            for t in s: tf[t] += f
            for a, b in zip(s, s[1:]): pf[(a, b)] += f
        if not pf: break
        # score = freq(pair) / (freq(a) * freq(b))  -> likelihood-driven, not raw frequency
        best = max(pf, key=lambda p: pf[p] / (tf[p[0]] * tf[p[1]]))
        merged = best[0] + best[1][2:]
        vocab.add(merged)
        for w in splits:
            s, i = splits[w], 0
            while i < len(s) - 1:
                if (s[i], s[i + 1]) == best: s[i:i + 2] = [merged]
                else: i += 1
    return vocab

def wp_tokenize(word, vocab):                      # greedy longest-match-first
    out, start = [], 0
    while start < len(word):
        end, cur = len(word), None
        while start < end:
            sub = ("##" if start else "") + word[start:end]
            if sub in vocab: cur = sub; break
            end -= 1
        if cur is None: return ["[UNK]"]
        out.append(cur); start = end
    return out

# ---------------- SentencePiece (Unigram LM) ----------------
def viterbi(text, logp, max_len=8):
    n = len(text); best = [-1e18] * (n + 1); best[0] = 0; back = [0] * (n + 1)
    for i in range(1, n + 1):
        for j in range(max(0, i - max_len), i):
            t = text[j:i]
            lp = logp.get(t, -20 if len(t) == 1 else None)
            if lp is not None and best[j] + lp > best[i]:
                best[i], back[i] = best[j] + lp, j
    out, i = [], n
    while i > 0: out.append(text[back[i]:i]); i = back[i]
    return out[::-1]

def train_unigram(words, target):
    wc = Counter(words); sub = Counter()
    for w, f in wc.items():
        t = "▁" + w
        for i in range(len(t)):
            for j in range(i + 1, min(len(t), i + 8) + 1): sub[t[i:j]] += f
    seed = dict(sub.most_common(400))
    for t in sub:
        if len(t) == 1: seed[t] = sub[t]
    tot = sum(seed.values())
    logp = {t: math.log(c / tot) for t, c in seed.items()}
    while len(logp) > target:
        cnt = Counter()
        for w, f in wc.items():
            for t in viterbi("▁" + w, logp): cnt[t] += f
        multi = sorted([t for t in logp if len(t) > 1], key=lambda t: cnt.get(t, 0))
        drop = min(max(1, int(len(multi) * 0.2)), len(logp) - target)
        for t in multi[:drop]: del logp[t]               # prune least useful pieces
        s = sum(cnt.get(t, 0) + 0.01 for t in logp)
        logp = {t: math.log((cnt.get(t, 0) + 0.01) / s) for t in logp}
    return logp

# ---------------- Run ----------------
merges = train_bpe(WORDS, NUM_MERGES)
bpe_vocab = {s for w in set(WORDS) for s in bpe_tokenize(w, merges)}
wp_vocab = train_wordpiece(WORDS, NUM_MERGES)
uni = train_unigram(WORDS, len(bpe_vocab))

print(f"Corpus: {len(WORDS)} words, {len(set(WORDS))} unique")
print(f"Vocab sizes -> BPE: {len(bpe_vocab)} | WordPiece: {len(wp_vocab)} | Unigram: {len(uni)}\n")

tests = ["tokenization", "unhappiness", "transformers", "learning", "relearning", "quantum", "tokenizers"]
tot = {"BPE": 0, "WordPiece": 0, "SentencePiece": 0}
for w in tests:
    b = bpe_tokenize(w, merges)
    p = wp_tokenize(w, wp_vocab)
    s = viterbi("▁" + w, uni)
    tot["BPE"] += len(b); tot["WordPiece"] += len(p); tot["SentencePiece"] += len(s)
    print(f"{w}")
    print(f"  BPE           ({len(b)}): {b}")
    print(f"  WordPiece     ({len(p)}): {p}")
    print(f"  SentencePiece ({len(s)}): {s}\n")
print("Total tokens on test words:", tot)
