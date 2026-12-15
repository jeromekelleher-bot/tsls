"""Recode the binary benchmark with synthetic allele labels and sample IDs."""

import argparse
import gzip
import json
import subprocess
from pathlib import Path

import numpy as np
from baseline import index_panel
from run import metrics

import tsls


def write(path, pos, calls, phased):
    with open(path, "wb") as f:
        f.write(
            b'##fileformat=VCFv4.2\n##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        )
        f.write(b"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT")
        for i in range(calls.shape[1] // 2):
            f.write(f"\t{path.stem}{i}".encode())
        f.write(b"\n")
        row = np.empty(calls.shape[1] * 2, dtype="u1")
        row[::4] = 9
        row[2::4] = 124 if phased else 47
        for p, a in zip(pos, calls):
            f.write(f"22\t{p}\t.\tA\tG\t.\tPASS\t.\tGT".encode())
            row[1::2] = 48 + a
            f.write(row.tobytes())
            f.write(b"\n")


def run(folder, jar):
    data = dict(np.load(folder / "human.npz"))
    pos = data["pos"]
    typed = data["typed"]
    panel = np.load(folder / "human.npy", mmap_mode="r")
    write(folder / "ref.vcf", pos, panel, True)
    obs = data["truth"][:, typed].T
    target = np.stack((obs == 2, obs >= 1), axis=2).reshape(len(obs), -1)
    write(folder / "gt.vcf", pos[typed], target, False)
    cmd = [
        "java",
        "-Xmx2500m",
        "-jar",
        str(jar.resolve()),
        "gt=gt.vcf",
        "ref=ref.vcf",
        "out=joint",
        "nthreads=2",
        "seed=73",
    ]
    subprocess.run(cmd, cwd=folder, check=True, stdout=subprocess.DEVNULL)
    phase = np.zeros((8, len(pos)), dtype="i1")
    dose = np.zeros((8, len(pos)))
    with gzip.open(folder / "joint.vcf.gz", "rt") as f:
        for line in f:
            if line.startswith("#CHROM"):
                assert line.split()[9:] == [f"gt{i}" for i in range(8)]
                break
        for j, line in enumerate(f):
            row = line.split()
            assert int(row[1]) == pos[j]
            assert row[8] == "GT:DS"
            for i, call in enumerate(row[9:]):
                phase[i, j] = int(call[0])
                dose[i, j] = float(call.split(":")[1])
    assert j + 1 == len(pos)
    np.save(folder / "prephase.npy", phase[:, typed])
    engine = tsls.AlleleProbabilities(index_panel(panel[:, :64]))
    r = -np.expm1(-np.diff(data["x"], prepend=0))
    mu = np.where(typed, 0.01, 0.0)
    for i, truth in enumerate(data["truth"]):
        het = truth[typed] == 1
        switch = (np.diff(phase[i, typed][het]) == 0) != (
            np.diff(data["phase"][i, het]) == 0
        )
        h = np.where(typed, phase[i], -1).astype("i1")
        k = h.copy()
        k[typed] = truth[typed].astype("i1") - h[typed]
        assert np.isin(k[typed], [0, 1]).all()
        a, _ = engine.run(h, r, mu)
        b, _ = engine.run(k, r, mu)
        for label, pred in (("beagle", dose[i]), ("prephased", a[:, 1] + b[:, 1])):
            print(
                json.dumps(
                    dict(
                        dataset="human",
                        method=label,
                        target=i,
                        seconds=None,
                        switch=int(switch.sum()),
                        links=len(switch),
                        **metrics(truth[~typed], pred[~typed]),
                    )
                )
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("jar", type=Path)
    args = parser.parse_args()
    run(args.folder, args.jar)
