"""Task 2 (extended): BPE vs WordPiece vs SentencePiece-Unigram on a larger corpus,
evaluated on HELD-OUT text. Corpus = English license texts shipped with the OS."""
import glob, os, re, time
from collections import Counter
from tok_lib import *

files = [f for f in glob.glob("/usr/share/common-licenses/*") if os.path.isfile(f)]
text = "\n".join(open(f, errors="ignore").read() for f in sorted(files)).lower()
words = re.findall(r"[a-z]+", text)
cut = int(len(words) * 0.8)
train, test = words[:cut], words[cut:]
print(f"Files: {len(files)} | words: {len(words):,} | train: {len(train):,} ({len(set(train)):,} unique) | test: {len(test):,} ({len(set(test)):,} unique)")
unseen = [w for w in set(test) if w not in set(train)]
print(f"Test words never seen in training: {len(unseen):,}\n")

N = 400
t = time.time(); merges = train_bpe(train, N)
bpe_vocab = {s for w in set(train) for s in bpe_tokenize(w, merges)}
print(f"BPE trained ({time.time()-t:.1f}s), vocab {len(bpe_vocab)}")
target = len(bpe_vocab)
base = len(train_wordpiece(train, 0))
t = time.time(); wp = train_wordpiece(train, target - base)
print(f"WordPiece trained ({time.time()-t:.1f}s), vocab {len(wp)}")
t = time.time(); uni = train_unigram(train, target)
print(f"Unigram trained ({time.time()-t:.1f}s), vocab {len(uni)}\n")

def evaluate(name, fn):
    cache, total, unk = {}, 0, 0
    for w in test:
        if w not in cache: cache[w] = fn(w)
        total += len(cache[w]); unk += cache[w] == ["[UNK]"]
    return name, total / len(test), unk

rows = [evaluate("BPE", lambda w: bpe_tokenize(w, merges)),
        evaluate("WordPiece", lambda w: wp_tokenize(w, wp)),
        evaluate("SentencePiece (Unigram)", lambda w: viterbi("▁" + w, uni))]
print(f"{'Tokenizer':<26}{'tokens/word':>12}{'[UNK] words':>13}")
for n, tpw, u in rows: print(f"{n:<26}{tpw:>12.3f}{u:>13}")

print("\nSample splits of unseen words:")
for w in sorted(unseen, key=len, reverse=True)[:4] + ["tokenization", "unhappiness"]:
    print(f"  {w}\n    BPE: {bpe_tokenize(w, merges)}\n    WP : {wp_tokenize(w, wp)}\n    UNI: {viterbi('▁'+w, uni)}")
