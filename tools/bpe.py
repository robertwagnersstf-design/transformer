"""Byte-Pair-Encoding auf Wortebene (Wortende-Marker </w>, Fortsetzung im Text als '@@')."""
import heapq
from collections import Counter, defaultdict

END = "</w>"


def word_symbols(word):
    return list(word[:-1]) + [word[-1] + END]


def merge_symbols(symbols, a, b):
    out, i = [], 0
    while i < len(symbols):
        if i + 1 < len(symbols) and symbols[i] == a and symbols[i + 1] == b:
            out.append(a + b)
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return out


def learn(word_counts, num_merges, log_every=1000):
    words = [(word_symbols(w), c) for w, c in word_counts.items()]
    pair_counts = Counter()
    where = defaultdict(set)
    for idx, (syms, c) in enumerate(words):
        for p in zip(syms, syms[1:]):
            pair_counts[p] += c
            where[p].add(idx)

    heap = [(-c, p) for p, c in pair_counts.items()]
    heapq.heapify(heap)
    merges = []
    while len(merges) < num_merges and heap:
        neg, pair = heapq.heappop(heap)
        if pair_counts.get(pair, 0) != -neg:
            continue                       # veralteter Heap-Eintrag
        if -neg < 2:
            break
        merges.append(pair)
        a, b = pair
        changed = Counter()
        for idx in list(where.pop(pair, ())):
            syms, c = words[idx]
            if not any(x == a and y == b for x, y in zip(syms, syms[1:])):
                continue
            for p in zip(syms, syms[1:]):
                pair_counts[p] -= c
                changed[p] += 1
            new = merge_symbols(syms, a, b)
            words[idx] = (new, c)
            for p in zip(new, new[1:]):
                pair_counts[p] += c
                where[p].add(idx)
                changed[p] += 1
        for p in changed:
            if pair_counts[p] > 0:
                heapq.heappush(heap, (-pair_counts[p], p))
            else:
                pair_counts.pop(p, None)
        if log_every and len(merges) % log_every == 0:
            print(f"  {len(merges)} Merges, zuletzt '{a}' + '{b}'")
    return merges


class Encoder:
    def __init__(self, merges, protected=lambda t: False):
        self.ranks = {p: i for i, p in enumerate(merges)}
        self.protected = protected
        self.cache = {}

    def word(self, w):
        if w in self.cache:
            return self.cache[w]
        if self.protected(w):
            pieces = [w]
        else:
            syms = word_symbols(w)
            while len(syms) > 1:
                best = min(zip(syms, syms[1:]), key=lambda p: self.ranks.get(p, float("inf")))
                if best not in self.ranks:
                    break
                syms = merge_symbols(syms, *best)
            pieces = [s[:-len(END)] if s.endswith(END) else s + "@@" for s in syms]
        self.cache[w] = pieces
        return pieces

    def tokens(self, tokens):
        return [p for t in tokens for p in self.word(t)]


def decode(pieces):
    return " ".join(pieces).replace("@@ ", "")


def save(merges, path):
    with open(path, "w", encoding="utf-8") as f:
        for a, b in merges:
            f.write(f"{a} {b}\n")
