"""
Impute the untyped alleles of the targets of a dataset (see prepare.py)
with the forward and backward matrices of tsls.

The recombination probability at a site is 1 - exp(-scale * d), where d is
the genetic distance from the site before it, in Morgans. tsls divides a
recombination between all the nodes of the tree sequence, so the scale is
the rate per Morgan of choosing a node again at random, not of switching
to a different haplotype of the panel.
"""

import json
import pathlib
import time

import click
import numpy as np
import pandas as pd
import tsls

import evaluate
import posterior
import prepare


def recombination(genetic_map, position, scale):
    """
    Return the recombination probability at each of the sites with the
    specified positions, for the HapMap genetic map at the specified path.
    """
    genetic_position = tsls.read_genetic_map(genetic_map, position)
    probability = np.zeros(len(position))
    probability[1:] = 1 - np.exp(-scale * np.diff(genetic_position))
    return probability


def typed_haplotypes(truth, typed):
    """
    Return the haplotypes with the alleles of the untyped sites missing.
    """
    H = truth.astype(np.int8)
    H[:, ~typed] = tsls.MISSING_DATA
    return H


def individual_rows(num_haplotypes, num_individuals):
    """
    Return the rows of both haplotypes of the specified number of
    individuals, spread evenly over the haplotypes, which are in pairs.
    """
    individuals = np.linspace(
        0, num_haplotypes // 2, num_individuals, endpoint=False
    ).astype(int)
    return np.sort(np.concatenate([2 * individuals, 2 * individuals + 1]))


def floats(text):
    return [float(value) for value in text.split(",")]


dataset_argument = click.argument(
    "dataset", type=click.Path(exists=True, path_type=pathlib.Path)
)
genetic_map_argument = click.argument(
    "genetic_map", type=click.Path(exists=True, path_type=pathlib.Path)
)
threads_option = click.option("--threads", default=0, show_default=True)
window_option = click.option("--window-size", default=6000, show_default=True)
margin_option = click.option("--margin", default=2000, show_default=True)


@click.group()
def cli():
    pass


@cli.command()
@dataset_argument
@genetic_map_argument
@click.argument("output", type=click.Path(path_type=pathlib.Path))
@click.option("--scales", default="1,100,10000", show_default=True)
@click.option("--mismatches", default="1e-4,1e-3,1e-2", show_default=True)
@click.option(
    "--num-individuals",
    default=10,
    show_default=True,
    help="The number of target individuals, spread evenly over the targets",
)
@click.option("--first-site", default=20_000, show_default=True)
@click.option("--num-sites", default=14_000, show_default=True)
@click.option(
    "--ancestors-only",
    is_flag=True,
    help="Take the sample nodes out of the panel, leaving tsinfer's ancestors",
)
@threads_option
@window_option
@margin_option
def grid(
    dataset,
    genetic_map,
    output,
    scales,
    mismatches,
    num_individuals,
    first_site,
    num_sites,
    ancestors_only,
    threads,
    window_size,
    margin,
):
    """
    Impute some of the targets over some of the sites with each
    recombination scale and mismatch probability, and write a row for each
    to the OUTPUT csv file: the mean log likelihood and leave-one-out score
    per haplotype (see posterior.impute), which need no truth, and the
    scores against the truth.
    """
    panel, _, truth, _, typed, panel_count = prepare.load_dataset(dataset)
    end = first_site + num_sites
    rows = individual_rows(len(truth), num_individuals)
    ts = posterior.cut_sites(panel, first_site, end)
    if ancestors_only:
        ts = prepare.make_panel(ts, ts.samples())
    truth = truth[rows, first_site:end]
    typed = typed[first_site:end]
    panel_count = panel_count[first_site:end]
    H = typed_haplotypes(truth, typed)
    print(
        f"{len(rows)} haplotypes, {num_sites} sites, {np.sum(typed)} typed", flush=True
    )
    results = []
    for scale in floats(scales):
        r = recombination(genetic_map, ts.sites_position, scale)
        for mismatch in floats(mismatches):
            before = time.perf_counter()
            P, log_likelihood, log_leave_one_out, stats = posterior.impute(
                ts,
                H,
                r,
                mismatch,
                window_size=window_size,
                margin=margin,
                num_threads=threads,
            )
            elapsed = time.perf_counter() - before
            scores = evaluate.score_classes(
                truth, P[:, :, 1], typed, panel_count, panel.num_samples
            ).set_index("minor allele count")
            results.append(
                {
                    "scale": scale,
                    "mismatch": mismatch,
                    "log likelihood": np.mean(log_likelihood),
                    "leave one out": np.mean(log_leave_one_out),
                    "r2": scores.r2["all"],
                    "r2 2-5": scores.r2["2-5"],
                    "r2 6-20": scores.r2["6-20"],
                    "r2 21 to 1%": scores.r2["21 to 1%"],
                    "r2 1-5%": scores.r2["1-5%"],
                    "r2 5-50%": scores.r2["5-50%"],
                    "wrong": scores.wrong["all"],
                    "forward values": stats["forward_values"] / stats["sites"],
                    "backward values": stats["backward_values"] / stats["sites"],
                    "seconds": elapsed,
                }
            )
            print(results[-1], flush=True)
            pd.DataFrame(results).to_csv(output, index=False)
    print(pd.DataFrame(results).to_markdown(index=False, floatfmt=".4g"))


@cli.command()
@dataset_argument
@genetic_map_argument
@click.option("--scale", required=True, type=float)
@click.option("--mismatch", required=True, type=float)
@click.option("--margins", default="0,500,1000,2000,4000", show_default=True)
@click.option("--num-individuals", default=2, show_default=True)
@click.option("--first-site", default=20_000, show_default=True)
@click.option("--num-sites", default=18_000, show_default=True)
@threads_option
@window_option
def margins(
    dataset,
    genetic_map,
    scale,
    mismatch,
    margins,
    num_individuals,
    first_site,
    num_sites,
    threads,
    window_size,
):
    """
    Compare the probabilities from windows with each margin with those
    from a single run over all of the sites, for some of the haplotypes.
    """
    panel, _, truth, _, typed, _ = prepare.load_dataset(dataset)
    end = first_site + num_sites
    rows = individual_rows(len(truth), num_individuals)
    ts = posterior.cut_sites(panel, first_site, end)
    H = typed_haplotypes(truth[rows, first_site:end], typed[first_site:end])
    r = recombination(genetic_map, ts.sites_position, scale)
    whole, whole_ll, _, _ = posterior.impute(
        ts, H, r, mismatch, window_size=num_sites, num_threads=1
    )
    results = []
    for margin in [int(value) for value in margins.split(",")]:
        P, log_likelihood, _, _ = posterior.impute(
            ts,
            H,
            r,
            mismatch,
            window_size=window_size,
            margin=margin,
            num_threads=threads,
        )
        difference = np.abs(P - whole)
        results.append(
            {
                "margin": margin,
                "largest difference": np.max(difference),
                "mean difference": np.mean(difference),
                "fraction over 0.01": np.mean(difference > 0.01),
                "log likelihood difference": np.max(np.abs(log_likelihood - whole_ll)),
            }
        )
        print(results[-1], flush=True)
    print(pd.DataFrame(results).to_markdown(index=False, floatfmt=".3g"))


@cli.command()
@dataset_argument
@genetic_map_argument
@click.argument("output", type=click.Path(path_type=pathlib.Path))
@click.option("--scale", required=True, type=float)
@click.option("--mismatch", required=True, type=float)
@threads_option
@window_option
@margin_option
def run(dataset, genetic_map, output, scale, mismatch, threads, window_size, margin):
    """
    Impute all the target haplotypes, and write the probability of the
    derived allele of each at each site to the OUTPUT npz file, with the
    statistics of the run in a json file beside it.
    """
    panel, _, truth, _, typed, _ = prepare.load_dataset(dataset)
    H = typed_haplotypes(truth, typed)
    r = recombination(genetic_map, panel.sites_position, scale)
    before = time.perf_counter()
    P, log_likelihood, log_leave_one_out, stats = posterior.impute(
        panel,
        H,
        r,
        mismatch,
        window_size=window_size,
        margin=margin,
        num_threads=threads,
    )
    stats["elapsed_time"] = time.perf_counter() - before
    # The typed alleles are observed, so they should be the more probable
    observed = truth[:, typed] == 1
    stats["typed_agreement"] = float(np.mean((P[:, typed, 1] > 0.5) == observed))
    stats.update(
        scale=scale,
        mismatch=mismatch,
        threads=threads,
        window_size=window_size,
        margin=margin,
        haplotypes=len(H),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        probability=P[:, :, 1],
        log_likelihood=log_likelihood,
        log_leave_one_out=log_leave_one_out,
    )
    with open(output.with_suffix(".json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    cli()
