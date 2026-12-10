"""Rewrites the spmd functions of TP2 so GNU Octave can run them without the Parallel Computing Toolbox:
each worker becomes one iteration of a loop with its own copy of X, and X then becomes a cell array
(what a Composite looks like after the spmd block).

Usage: python3 tests/emulate_spmd.py <TP2 folder> <output folder>; adds <name>Emu.m to the output folder."""
import pathlib
import re
import sys

src_dir, out = map(pathlib.Path, sys.argv[1:3])
out.mkdir(parents=True, exist_ok=True)
OPEN = re.compile(r"^\s*(for|if|while|function|switch|parfor)\b")
for name in ["AffineSymmetricParallel", "AffineAsymmetricParallel"]:
    lines = (src_dir / f"{name}.m").read_text().splitlines()
    res, depth, spmd_depth = [], 0, None
    for line in lines:
        s = line.strip()
        if re.match(r"^spmd\s*\(", s):
            depth += 1
            spmd_depth = depth
            res += ["Xc = cell(1, q); X0 = X;", "for labindex = 1:q", "X = X0;"]
            continue
        if OPEN.match(line):
            depth += 1
        elif re.match(r"^end\b", s):
            if depth == spmd_depth:
                res += ["Xc{labindex} = X;", "end", "X = Xc;"]
                spmd_depth = None
                depth -= 1
                continue
            depth -= 1
        res.append(line)
    text = "\n".join(res).replace(f"function U = {name}(", f"function U = {name}Emu(", 1)
    (out / f"{name}Emu.m").write_text(text + "\n")
    print(f"--- {name}Emu.m\n{text}\n")
