"""Combine Linux perf reports and user-mode counters for a single target."""

import csv
import subprocess
import sys
from pathlib import Path

import tskit
import tsls


def report(n, sort):
    command = [
        "sudo",
        "-n",
        "perf",
        "report",
        "--stdio",
        "--no-children",
        "-g",
        "none",
        "-t,",
        "--sort",
        sort,
        "-i",
        f"perf/{n}.data",
    ]
    for row in csv.reader(subprocess.check_output(command, text=True).splitlines()):
        if row and row[0].strip().endswith("%"):
            yield [
                float(row[0].strip().rstrip("%")),
                *[x.strip().removeprefix("[.] ") for x in row[1:-1]],
            ]


def profile(n):
    stats = {}
    with open(f"perf/{n}.stat") as f:
        for row in csv.reader(f):
            if len(row) > 4:
                assert float(row[4]) >= 99
                stats[row[2]] = int(row[0])
    repeats = {10: 24, 100: 5}.get(n, 1)
    if n == 100000:
        seconds = float(Path("tsls100000.log").read_text().splitlines()[3].split()[2])
        ts = tskit.load("100000.trees")
        nodes, edges = ts.num_nodes, ts.num_edges
        active = tsls.Index(ts).num_tree_nodes.mean()
    else:
        info, timing = Path(f"perf/{n}.log").read_text().splitlines()
        seconds = float(timing.split()[1]) / repeats
        _, nodes, edges, active, _ = info.split()
    cycles = stats["cycles:u"] / repeats
    ins = stats["instructions:u"] / repeats
    misses = stats["cache-misses:u"] / repeats
    shares = {name: p for p, name in report(n, "symbol")}
    parts = ["posterior", "observe", "decode", "transition", "materialise", "snapshot"]
    return dict(
        n=n,
        repeats=repeats,
        seconds=seconds,
        nodes=int(nodes),
        edges=int(edges),
        mean_active=float(active),
        active_vectors_mib=float(active) * 128 / 2**20,
        cycles=cycles,
        instructions=ins,
        cache_misses=misses,
        ipc=ins / cycles,
        mpki=1000 * misses / ins,
        **{p + "_pct": shares.get("tsls_diploid_" + p, 0) for p in parts},
    )


rows = [profile(n) for n in map(int, sys.argv[1:])]
with open("profile.csv", "w") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
with open("hotspots.csv", "w") as f:
    lines = csv.writer(f, lineterminator="\n")
    lines.writerow(["panel_or_window", "event_pct", "symbol", "line"])
    for label in [*sys.argv[1:], "live", "misses"]:
        if not Path(f"perf/{label}.data").exists():
            continue
        for pct, symbol, line in report(label, "symbol,srcline"):
            if pct >= 1:
                lines.writerow([label, pct, symbol, line])
