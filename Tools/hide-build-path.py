#!/usr/bin/env python3
"""Replaces the folder a binary was built in (compilers store it in error texts) by a neutral path of the same length, so
the app does not carry the name of the person who built it. Run before signing: hide-build-path.py <folder> <file>..."""
import sys
folder = sys.argv[1].rstrip("/").encode()
neutral = b"/build".ljust(len(folder), b"/")
assert len(folder) > 6
for p in sys.argv[2:]:
    d = open(p, "rb").read()
    n = d.count(folder)
    if n:
        open(p, "wb").write(d.replace(folder, neutral))
    print(f"{p}: {n} paths replaced")
