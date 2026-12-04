#!/usr/bin/env python3
# Erzeugt aus faust.txt eine Dialogfassung mit Rollen-Tokens.
# Aufruf: python3 tools/prepare_dialog.py text/faust.txt text/faust_dialog.txt
import sys

ROLES = {"MEPHISTOPHELES": "<mephisto>", "FAUST": "<faust>"}
OTHER = "<andere>"


def speaker(line):
    caps = len(line) - len(line.lstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZÄÖÜ"))
    if caps < 3 or len(line) >= 60 or not line.endswith("."):
        return None
    for name, token in ROLES.items():
        if line.startswith(name):
            return token
    return OTHER


def main(src, dst):
    out, counts = [], {}
    with open(src, encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\r\n").strip()
            role = speaker(line)
            if role:
                counts[role] = counts.get(role, 0) + 1
                out.append(role)
            else:
                out.append(line.replace("#", "").rstrip())
    with open(dst, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print(dst, counts)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
