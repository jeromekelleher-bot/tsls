"""Reduce predictions to per-target and pooled benchmark summaries."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def write(path, rows):
    with open(path, "w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def collect(folder):
    loaded = None
    for path in sorted((folder / "log").iterdir()):
        row = json.loads(path.read_text())
        name = row["dataset"]
        i = row["target"]
        stride = row.get("stride", 1)
        row["stride"] = stride
        cap = row.pop("cap")
        merge = row.pop("merge", False)
        row["method"] = ("merge" if merge else "beam") + str(cap) if cap else "dense"
        if loaded != name:
            data = dict(np.load(folder / f"{name}.npz"))
            loaded = name
        observed = data["truth"][i, data["typed"]][::stride]
        phase = data["phase"][i, ::stride][observed == 1]
        pred = np.load(folder / (path.name + ".npz"))
        seq = np.logical_xor.accumulate(np.r_[False, pred["same"] < 0.5])
        wrong = np.mean(seq != phase)
        row["hap_error"] = min(wrong, 1 - wrong)
        gp = pred["gp"]
        y = data["truth"][i, ~data["typed"]]
        row["het_expected"] = gp[:, 1].mean()
        row["het_actual"] = np.mean(y == 1)
        confidence = gp.max(axis=1)
        correct = gp.argmax(axis=1) == y
        bins = np.minimum(9, (confidence * 10).astype(int))
        row["ece"] = abs(np.bincount(bins, weights=confidence - correct)).sum() / len(y)
        row.update(dose_delta="", gp_tv="", phase_mae="")
        if row["n"] == 64:
            suffix = "" if stride == 1 else f"-s{stride}"
            ref = np.load(folder / f"{name}-{i}-64-0{suffix}.npz")
            row["dose_delta"] = np.sqrt(np.mean((pred["dose"] - ref["dose"]) ** 2))
            row["gp_tv"] = abs(gp - ref["gp"]).sum(axis=1).mean() / 2
            row["phase_mae"] = abs(pred["same"] - ref["same"]).mean()
        yield row


def aggregate(rows):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in ("dataset", "n", "stride", "method"))
        groups.setdefault(key, []).append(row)
    for (name, n, stride, method), group in sorted(groups.items()):

        def values(k, group=group):
            return np.array([r[k] for r in group])

        result = dict(
            dataset=name,
            n=n,
            stride=stride,
            method=method,
            targets=len(group),
            rmse=np.sqrt(np.mean(values("rmse") ** 2)),
            switch_rate=values("switch").sum() / values("links").sum(),
        )
        for k in (
            "r2",
            "brier",
            "phase_brier",
            "hap_error",
            "ece",
            "gp_tv",
            "dose_delta",
            "phase_mae",
            "seconds",
            "rss_mib",
        ):
            result[k] = ""
            if group[0].get(k) not in (None, ""):
                result[k] = np.mean(values(k))
        yield result


def diagnostics(folder):
    groups = {}
    with open(folder / "diag.csv") as f:
        for r in csv.DictReader(f):
            for subset, keep in (
                ("regular", int(r["marker"]) % 50 == 0),
                ("het", r["g"] == "1"),
            ):
                if keep:
                    key = (r["dataset"], r["target"], r["stride"], subset)
                    groups.setdefault(key, []).append(r)
    for (name, i, stride, subset), group in groups.items():
        row = dict(
            dataset=name, target=i, stride=stride, subset=subset, count=len(group)
        )
        for k in (
            "groups",
            "clades",
            "pairs99",
            "rank99",
            "rank6",
            "tv1",
            "tv4",
            "tv16",
            "tvmerge4",
        ):
            for q in (50, 95):
                row[f"{k}_p{q}"] = ""
                if group[0][k] != "":
                    row[f"{k}_p{q}"] = np.percentile([float(r[k]) for r in group], q)
        yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    dest = Path("results")
    dest.mkdir(exist_ok=True)
    write(dest / "compression.csv", list(diagnostics(folder)))
    rows = list(collect(folder))
    write(dest / "targets.csv", rows)
    baselines = []
    for f in sorted(folder.glob("*.jsonl")):
        for line in f.read_text().splitlines():
            row = json.loads(line)
            row["stride"] = 1
            row["n"] = 64
            if row["method"] == "beagle":
                row["n"] = 4992 if row["dataset"] == "human" else 37870
            baselines.append(row)
    write(dest / "baselines.csv", baselines)
    write(dest / "summary.csv", list(aggregate(rows + baselines)))
