#!/usr/bin/env python3
# Erzeugt Trainings- und Validierungstext mit Rollen-Tokens aus GerDraCor-TEI-Dateien,
# optional in BPE-Stuecke zerlegt.
# Aufruf: python3 tools/prepare_dracor.py text/dracor_all text/gerdracor [--bpe 8000]
#   -> text/gerdracor_train.txt, text/gerdracor_val.txt (und mit --bpe: text/gerdracor_merges.txt)
import argparse
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import bpe

ROLES = {"mephistopheles": "<mephisto>", "faust": "<faust>"}
ROLE_FILES = {"goethe-faust-eine-tragoedie.xml", "goethe-faust-der-tragoedie-zweiter-teil.xml"}
SKIP_FILES = {"goethe-faust-in-urspruenglicher-gestalt.xml"}   # ueberschneidet sich mit Faust I
OTHER = "<andere>"
VAL_SHARE = 0.1      # Anteil vom Ende jedes Stuecks
MIN_COUNT = 3        # nur ohne BPE: seltenere Woerter werden zu '*'

TEI = "{http://www.tei-c.org/ns/1.0}"
PUNCT = '.,!?;:-()"'
SKIP = {TEI + "stage", TEI + "speaker", TEI + "note"}


def text_without_stage(elem):
    parts = [elem.text or ""]
    for child in elem:
        if child.tag not in SKIP:
            parts.append(text_without_stage(child))
        parts.append(child.tail or "")
    return "".join(parts)


def normalize(text):
    text = text.lower()
    for a, b in (("–", "-"), ("—", "-"), ("„", '"'), ("“", '"'), ("”", '"'),
                 ("»", '"'), ("«", '"'), ("‚", "'"), ("‘", "'"), ("’", "'"),
                 ("<", " "), (">", " "), ("@", " "), ("*", " "), ("^", " "), ("#", " ")):
        text = text.replace(a, b)
    text = "".join(f" {c} " if c in PUNCT else c for c in text)
    return text.split()


def read_play(path):
    body = ET.parse(path).getroot().find(f".//{TEI}body")
    if body is None:
        return []
    named_roles = path.name in ROLE_FILES
    turns = []
    for sp in body.iter(TEI + "sp"):
        who = sp.get("who", "").split()
        role = ROLES.get(who[0].lstrip("#"), OTHER) if who and named_roles else OTHER
        tokens = []
        for el in sp:
            if el.tag not in SKIP:
                tokens += normalize(text_without_stage(el))
        if tokens:
            turns.append([role] + tokens)
    return turns


def is_special(t):
    return t.startswith("<") or (len(t) == 1 and t in PUNCT)


def write(path, turns):
    Path(path).write_text("\n".join(" ".join(t) for t in turns) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst_prefix")
    ap.add_argument("--bpe", type=int, default=0, help="Anzahl Merges, 0 = Wortebene")
    args = ap.parse_args()

    train, val, plays, failed = [], [], 0, []
    for path in sorted(Path(args.src).glob("*.xml")):
        if path.name in SKIP_FILES:
            continue
        try:
            turns = read_play(path)
        except ET.ParseError as e:
            failed.append(f"{path.name}: {e}")
            continue
        cut = int(len(turns) * (1 - VAL_SHARE))
        train += turns[:cut]
        val += turns[cut:]
        plays += 1
    for f in failed:
        print("übersprungen:", f)

    words_train = sum(map(len, train))
    roles = Counter(t[0] for t in train)
    print(f"{plays} Stücke, Training {words_train} Wörter, Validierung {sum(map(len, val))} Wörter")
    print("Redebeiträge:", dict(roles))

    if args.bpe:
        counts = Counter(t for turn in train for t in turn[1:] if not is_special(t))
        print(f"{len(counts)} verschiedene Wörter, lerne {args.bpe} Merges ...")
        merges = bpe.learn(counts, args.bpe)
        bpe.save(merges, f"{args.dst_prefix}_merges.txt")
        enc = bpe.Encoder(merges, protected=is_special)
        val_words = val
        train = [enc.tokens(t) for t in train]
        val = [enc.tokens(t) for t in val]
        broken = sum(bpe.decode(p) != " ".join(w) for p, w in zip(val, val_words))
        print(f"Rundweg-Test Validierung: {len(val) - broken} von {len(val)} Redebeiträgen exakt")

        pieces = sum(map(len, train))
        vocab = len(set(p for t in train for p in t))
        print(f"Training: {pieces} Stücke, {pieces / words_train:.2f} pro Wort, Vokabular {vocab}")
        for w in ("glauben", "geglaubt", "teufelspack", "mephistopheles", "smartphone"):
            print(f"  {w:15} -> {' '.join(enc.word(w))}")
    else:
        counts = Counter(t for turn in train for t in turn)
        keep = lambda t: counts[t] >= MIN_COUNT
        train = [[t if keep(t) else "*" for t in turn] for turn in train]
        val = [[t if keep(t) else "*" for t in turn] for turn in val]
        print(f"Vokabular {sum(1 for t in counts if keep(t))} (von {len(counts)})")

    write(f"{args.dst_prefix}_train.txt", train)
    write(f"{args.dst_prefix}_val.txt", val)
    print(f"Validierung: {sum(map(len, val))} Tokens")


if __name__ == "__main__":
    main()
