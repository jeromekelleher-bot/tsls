"""One process per experiment for independent peak RSS measurements."""

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
from prepare import ARM
from smooth import Sparse, smooth


def metrics(truth, dose):
    return dict(
        rmse=float(np.sqrt(np.mean((truth - dose) ** 2))),
        r2=float(np.corrcoef(truth, dose)[0, 1] ** 2),
    )


def run(args):
    folder = args.folder
    name = args.dataset
    i = args.target
    n = args.n
    cap = args.cap or None
    data = np.load(folder / f"{name}.npz")
    scored = ~data["typed"]
    typed = np.zeros_like(scored)
    typed[np.flatnonzero(~scored)[:: args.stride]] = True
    x = data["x"]
    truth = data["truth"][i]
    calls = truth[typed]
    phase = data["phase"][i, :: args.stride]
    error = 0.08 if name == "rice" else 0.01
    if n == 37870:
        assert name == "rice"
        assert cap is not None
        markers = np.load(folder / "markers.npy", mmap_mode="r")[:: args.stride]
        path = args.rice / "rice-arg-prototype/work/weights" / ARM
        idx = np.load(path / "index.npz")
        hidden = Sparse(
            idx["offsets"],
            np.memmap(path / "ids.bin", mode="r", dtype="i4"),
            idx["flip"],
        )
    else:
        panel = np.load(folder / f"{name}.npy", mmap_mode="r")
        assert n <= panel.shape[1]
        panel = np.ascontiguousarray(panel[:, :n], dtype=np.int8)
        markers = panel[typed]
        hidden = panel if cap is None else Sparse.from_panel(panel)
    start = time.monotonic()
    res = smooth(markers, x, typed, calls, error, cap, hidden, merge=args.merge)
    elapsed = time.monotonic() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    gp = res.gp[scored]
    y = truth[scored]
    dose = gp[:, 1] + 2 * gp[:, 2]
    same = np.diff(phase[calls == 1]) == 0
    switch = int(np.sum((res.same >= 0.5) != same))
    brier = np.mean(np.sum((gp - np.eye(3)[y]) ** 2, axis=1))
    row = dict(
        merge=args.merge,
        stride=args.stride,
        dataset=name,
        target=i,
        n=n,
        cap=args.cap,
        markers=len(calls),
        hidden=len(y),
        seconds=elapsed,
        rss_mib=peak,
        log_z=res.log_likelihood,
        brier=brier,
        links=len(same),
        switch=switch,
        phase_brier=np.mean((res.same - same) ** 2),
        **metrics(y, dose),
    )
    label = f"{name}-{i}-{n}-{args.cap}"
    if args.merge:
        label += "-merge"
    if args.stride > 1:
        label += f"-s{args.stride}"
    np.savez(folder / f"{label}.npz", dose=dose, same=res.same, gp=gp)
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("dataset")
    parser.add_argument("target", type=int)
    parser.add_argument("n", type=int)
    parser.add_argument("cap", type=int)
    parser.add_argument("--rice", type=Path)
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--stride", type=int, default=1)
    run(parser.parse_args())
