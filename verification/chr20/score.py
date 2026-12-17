"""Validate predicted calls before scoring against the excluded diploids."""

import csv
import gzip
import sys
from pathlib import Path
import numpy as np


def read_beagle(n, truth, typed, pos):
    phase = np.zeros_like(truth)
    dosage = np.empty_like(truth, dtype=float)
    with gzip.open(f"beagle{n}.vcf.gz", "rt") as f, open(f"ref{n}.vcf") as ref:
        for line in f:
            if line.startswith("#CHROM"):
                assert line.split()[9:] == [f"Q{i}" for i in range(len(truth))]
                break
        for line in ref:
            if line.startswith("#CHROM"):
                break
        for j, (line, r, p) in enumerate(zip(f, ref, pos, strict=True)):
            fields = line.split()
            assert fields[:5] == r.split("\t", 5)[:5]
            assert int(fields[1]) == p + 1 and fields[8] == "GT:DS"
            assert ("IMP" in fields[7].split(";")) == (not typed[j])
            for i, call in enumerate(fields[9:]):
                gt, ds = call.split(":")
                left, right = map(int, gt.split("|"))
                if typed[j]:
                    assert left + right == truth[i, j]
                phase[i, j] = left
                dosage[i, j] = float(ds)
    return phase, dosage


def timing(label):
    wall, rss, user, system = map(float, Path(f"{label}.time").read_text().split())
    return dict(wall_s=wall, peak_mib=rss / 1024, cpu_s=user + system)


def summarize(rows, weights):
    def total(k):
        return weights @ np.array([r[k] for r in rows])

    return np.column_stack(
        (
            100 * total("switches") / total("links"),
            np.sqrt(total("sse") / total("hidden")),
            total("xy") ** 2 / (total("xx") * total("yy")),
        )
    )


def write(name, rows):
    with open(name + ".csv", "w") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def score(sizes, predictions, matched):
    a = np.load("test.npz")
    typed = a["typed"]
    hap = a["truth"].T
    truth = hap[::2] + hap[1::2]
    count = 4 if matched else 8
    h = truth[:count, ~typed].astype(float)
    y = h - h.mean(0)
    rng = np.random.default_rng(2026)
    weights = rng.multinomial(count, [1 / count] * count, 10000)
    weights = np.vstack([np.ones(count), weights])
    targets = []
    summary = []
    paired = []
    for n in sizes:
        estimates = {}
        for method in ["tsls", "beagle"]:
            label = f"{method}{n}"
            if label not in predictions:
                continue
            export = dict(wall_s=0, peak_mib=0)
            if method == "beagle":
                export = timing(f"export{n}")
            phase, dosage = predictions[label]
            processed = len(dosage)
            assert phase.shape == dosage.shape == truth[:processed].shape
            assert np.allclose(dosage[:, typed], truth[:processed, typed])
            if processed < count:
                continue
            dosage = dosage[:count]
            assert dosage.min() >= -1e-10 and dosage.max() <= 2 + 1e-10
            d = dosage[:, ~typed]
            x = d - d.mean(0)
            for i in range(count):
                het = typed & (truth[i] == 1)
                flipped = phase[i, het] != hap[2 * i, het]
                targets.append(
                    dict(
                        n=n,
                        method=method,
                        target=i,
                        links=len(flipped) - 1,
                        switches=np.count_nonzero(np.diff(flipped)),
                        hidden=h.shape[1],
                        sse=np.sum((d[i] - h[i]) ** 2),
                        xy=x[i] @ y[i],
                        xx=x[i] @ x[i],
                        yy=y[i] @ y[i],
                    )
                )
            rows = targets[-count:]
            estimates[method] = summarize(rows, weights)
            t = timing(label)
            summary.append(
                dict(
                    n=n,
                    method=method,
                    scored=count,
                    processed=processed,
                    inference_per_target_s=t["wall_s"] / processed,
                    total_per_target_s=(t["wall_s"] + export["wall_s"]) / processed,
                    links=sum(r["links"] for r in rows),
                    switches=sum(r["switches"] for r in rows),
                    hidden=h.size,
                    **metrics(estimates[method]),
                    **t,
                    export_s=export["wall_s"],
                    total_s=t["wall_s"] + export["wall_s"],
                    total_mib=max(t["peak_mib"], export["peak_mib"]),
                )
            )
            print(label, estimates[method][0])
        if len(estimates) == 2:
            paired.append(dict(n=n, **metrics(estimates["tsls"] - estimates["beagle"])))
    suffix = "" if matched else "_eight"
    write("targets" + suffix, targets)
    write("summary" + suffix, summary)
    if paired:
        write("paired" + suffix, paired)


def main():
    a = np.load("test.npz")
    hap = a["truth"].T
    truth = hap[::2] + hap[1::2]
    predictions = {}
    sizes = list(map(int, sys.argv[1:]))
    for n in sizes:
        if Path(f"tsls{n}.npz").exists():
            result = np.load(f"tsls{n}.npz")
            predictions[f"tsls{n}"] = result["phase"], result["dosage"]
        predictions[f"beagle{n}"] = read_beagle(n, truth, a["typed"], a["pos"])
    score(sizes, predictions, matched=False)
    score(sizes, predictions, matched=True)


def metrics(est):
    out = {}
    for k, values in zip(["ser_pct", "rmse", "centered_r2"], est.T):
        out[k] = values[0]
        out[k + "_low"], out[k + "_high"] = np.percentile(values[1:], [2.5, 97.5])
    return out


if __name__ == "__main__":
    main()
