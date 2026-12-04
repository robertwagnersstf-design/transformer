#!/usr/bin/env python3
# Feintuning-Text: Faust I+II (Trainingsanteile) plus zusammenhaengende Bloecke aus dem uebrigen Korpus,
# zerlegt mit vorhandenen BPE-Merges. Validierung: Faust-Validierungsanteile.
# Aufruf: python3 tools/prepare_finetune.py text/dracor_all text/faust_ft \
#             --merges text/gerdracor_merges.txt --replay 80000 \
#             --extra text/mephisto_eigen.txt --extra-weight 2 --qa 40000
#   -> text/faust_ft_train.txt, text/faust_ft_val.txt
# --extra: eigene Dialoge (Zeilen "<rolle> text", Gespraeche durch Leerzeilen getrennt), nur Training
# --qa:    Woerter aus Frage-Antwort-Paaren des Korpus, als <faust>-Frage und <mephisto>-Antwort
import argparse
import random
from pathlib import Path

import bpe
import prepare_dracor as pd

BLOCK = 40   # Redebeitraege pro Block


def load_merges(path):
    with open(path, encoding="utf-8") as f:
        return [tuple(line.rstrip("\n").split(" ")) for line in f if " " in line]


def blocks(turns):
    return [turns[i:i + BLOCK] for i in range(0, len(turns), BLOCK)]


def read_extra(path):
    dialogs, cur = [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            if cur:
                dialogs.append(cur)
            cur = []
            continue
        role, _, text = line.partition(" ")
        cur.append([role] + pd.normalize(text))
    if cur:
        dialogs.append(cur)
    return dialogs


def qa_pairs(plays):
    pairs = []
    for turns in plays:
        for a, b in zip(turns, turns[1:]):
            if a[-1] == "?" and len(a) <= 40 and 3 <= len(b) <= 60 and b[-1] != "?":
                pairs.append([["<faust>"] + a[1:], ["<mephisto>"] + b[1:]])
    return pairs


def words(chunks):
    return sum(len(t) for b in chunks for t in b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst_prefix")
    ap.add_argument("--merges", required=True)
    ap.add_argument("--replay", type=int, default=80000, help="Woerter aus dem uebrigen Korpus")
    ap.add_argument("--extra", default="", help="eigene Dialoge")
    ap.add_argument("--extra-weight", type=int, default=2, help="wie oft die eigenen Dialoge eingehen")
    ap.add_argument("--qa", type=int, default=0, help="Woerter aus Frage-Antwort-Paaren")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    rnd = random.Random(args.seed)

    faust_train, faust_val, other = [], [], []
    for path in sorted(Path(args.src).glob("*.xml")):
        if path.name in pd.SKIP_FILES:
            continue
        try:
            turns = pd.read_play(path)
        except Exception as e:
            print("übersprungen:", path.name, e)
            continue
        cut = int(len(turns) * (1 - pd.VAL_SHARE))
        if path.name in pd.ROLE_FILES:
            faust_train += blocks(turns[:cut])
            faust_val += turns[cut:]
        elif cut >= BLOCK:
            other.append(turns[:cut])

    replay = []
    while words(replay) < args.replay:
        play = rnd.choice(other)
        start = rnd.randrange(0, len(play) - BLOCK + 1)
        replay.append(play[start:start + BLOCK])

    extra = read_extra(args.extra) * args.extra_weight if args.extra else []

    qa = []
    if args.qa:
        pool = qa_pairs(other)
        rnd.shuffle(pool)
        while pool and words(qa) < args.qa:
            qa.append(pool.pop())
        print(f"Frage-Antwort-Paare: {len(qa)} gewählt")

    chunks = faust_train + replay + extra + qa
    rnd.shuffle(chunks)
    train = [t for b in chunks for t in b]

    enc = bpe.Encoder(load_merges(args.merges), protected=pd.is_special)
    train_p = [enc.tokens(t) for t in train]
    val_p = [enc.tokens(t) for t in faust_val]

    vocab_file = Path(args.merges.replace("_merges.txt", "_train.txt"))
    if vocab_file.exists():
        vocab = set(vocab_file.read_text(encoding="utf-8").split())
        unknown = [p for t in train_p + val_p for p in t if p not in vocab]
        print(f"Stücke außerhalb des Modell-Vokabulars: {len(unknown)}"
              + (f" (z.B. {', '.join(sorted(set(unknown))[:5])})" if unknown else ""))

    meph = sum(1 for t in train if t[0] == "<mephisto>")
    print(f"Faust: {words(faust_train)} Wörter, Beimischung: {words(replay)} Wörter aus {len(replay)} Blöcken")
    print(f"Eigene Dialoge: {words(extra)} Wörter ({args.extra_weight}x), Frage-Antwort: {words(qa)} Wörter")
    print(f"Training: {len(train)} Redebeiträge ({meph} Mephisto), {sum(map(len, train_p))} Stücke")
    print(f"Validierung: {len(faust_val)} Redebeiträge, {sum(map(len, val_p))} Stücke")

    pd.write(f"{args.dst_prefix}_train.txt", train_p)
    pd.write(f"{args.dst_prefix}_val.txt", val_p)


if __name__ == "__main__":
    main()
