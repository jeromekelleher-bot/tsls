"""Compare the first four diploid solves against a saved 4a9a8d3 run."""

import json
import sys
from pathlib import Path

import numpy as np

from score import PAIRS, write


def compare(n, previous, typed, hap):
    old = np.load(previous / f"tsls{n}.npz")
    path = previous / f"tsls{n}.log"
    if not path.exists():
        path = previous / "tsls.log"
    times = {
        int(i): float(t)
        for size, i, t in map(str.split, path.read_text().splitlines())
        if int(size) == n
    }
    rows = []
    for i, line in enumerate(Path(f"diploid{n}.log").read_text().splitlines()):
        record = json.loads(line)
        assert i == record["target"] and i < PAIRS
        with np.load(f"predictions/{n}-diploid-{i}.npz") as r:
            p = r["genotype_probabilities"]
            d = p[:, 1] + 2 * p[:, 2]
            het = typed & (hap[2 * i] + hap[2 * i + 1] == 1)
            a = old["phase"][i, het]
            b = r["haplotypes"][0, het]
            different = np.diff(a != b)
            distance = abs(r["same_phase"][different] - 0.5)
            rows.append(
                dict(
                    n=n,
                    target=i,
                    previous_s=times[i],
                    current_s=record["wall"],
                    max_dosage_diff=np.max(abs(d[~typed] - old["dosage"][i, ~typed])),
                    changed_links=np.sum(different),
                    max_distance_from_tie=distance.max(initial=0),
                )
            )
    assert len(rows) == PAIRS
    return rows


previous = Path(sys.argv[1])
a = np.load("test.npz")
assert np.array_equal(a["truth"], np.load(previous / "test.npz")["truth"])
rows = []
for n in map(int, sys.argv[2:]):
    rows.extend(compare(n, previous, a["typed"], a["truth"].T))
write("revision_comparison", rows)
