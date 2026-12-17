"""One tsls process per panel. Record progress after each target."""

import sys
import time
import numpy as np
import tskit
import tsls

n = int(sys.argv[1])
a = np.load("test.npz")
ts = tskit.load(f"{n}.trees")
assert np.array_equal(a["pos"], ts.sites_position)
cm = a["cm"]
rho = -np.expm1(-np.diff(cm, prepend=cm[0]) * 400 / n)
alg = tsls.Diploid(tsls.Index(ts), model="conserving")
truth = a["truth"].T
dosage = []
phase = []
calls = truth[::2] + truth[1::2]
limit = 4 if n == 100000 else len(calls)
for i, g in enumerate(calls[:limit]):
    start = time.perf_counter()
    res = alg.run(np.where(a["typed"], g, -1), rho, 0.0005, rank=4)
    print(n, i, time.perf_counter() - start, flush=True)
    dosage.append(res.dosage)
    phase.append(res.haplotypes[0])
np.savez(f"tsls{n}", dosage=dosage, phase=phase)
