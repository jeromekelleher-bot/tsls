"""
Score imputed allele probabilities against the true alleles of the targets.

Each method's result is an .npz file with a `probability` array: the
probability of the derived allele for each target haplotype (rows) at each
site of the panel (columns). Only the untyped sites are scored. The panel's
allele frequency, used as the probability for every haplotype, is scored
alongside as what can be done without the typed sites.
"""

import pathlib

import click
import numpy as np
import pandas as pd

import prepare

# The classes of sites, by the number of panel haplotypes with the minor
# allele: (label, least count, least frequency), either of which is None.
# A class ends where the next one starts.
CLASSES = [
    ("0", 0, None),
    ("1", 1, None),
    ("2-5", 2, None),
    ("6-20", 6, None),
    ("21 to 1%", 21, None),
    ("1-5%", None, 0.01),
    ("5-50%", None, 0.05),
]


def site_classes(panel_count, num_panel):
    """
    Return the index into CLASSES of each site, given the number of the
    num_panel panel haplotypes with the derived allele at each site.
    """
    minor = np.minimum(panel_count, num_panel - panel_count)
    edges = [
        count if count is not None else int(np.ceil(frequency * num_panel))
        for _, count, frequency in CLASSES
    ]
    return np.searchsorted(edges, minor, side="right") - 1


def r_squared(x, y):
    """
    Return the squared correlation of the two arrays, or nan if either is
    constant.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if len(x) == 0 or np.all(x == x[0]) or np.all(y == y[0]):
        return np.nan
    return float(np.corrcoef(x, y)[0, 1] ** 2)


def score(truth, probability, minor_is_derived):
    """
    Return the dictionary of scores for the true alleles and the
    probabilities of the derived allele, which have a row for each
    haplotype (two for each individual, together) and a column for each
    site. minor_is_derived says which allele is the minor one at each site.

    - r2: the squared correlation of the true and imputed number of minor
      alleles of each individual, over all individuals and sites. With the
      minor allele, sites of a similar frequency have a similar mean, so
      the score is for telling the individuals apart at a site, not the
      sites.
    - wrong: the fraction of alleles that are not the more probable one.
    - minor: the number of minor alleles among the true alleles.
    - found: the fraction of them that are the more probable allele.
    - right: the fraction of the alleles imputed as minor that are minor.
    """
    num_sites = truth.shape[1]
    num_individuals = truth.shape[0] // 2
    is_minor = (truth == 1) == minor_is_derived
    minor_probability = np.where(minor_is_derived, probability, 1 - probability)
    dosage = minor_probability.reshape(num_individuals, 2, num_sites).sum(axis=1)
    true_dosage = is_minor.reshape(num_individuals, 2, num_sites).sum(axis=1)
    guess_minor = minor_probability > 0.5
    num_minor = int(np.sum(is_minor))
    num_guessed = int(np.sum(guess_minor))
    both = int(np.sum(is_minor & guess_minor))
    return {
        "r2": r_squared(true_dosage, dosage),
        "wrong": float(np.mean(guess_minor != is_minor)) if truth.size > 0 else np.nan,
        "minor": num_minor,
        "found": both / num_minor if num_minor > 0 else np.nan,
        "right": both / num_guessed if num_guessed > 0 else np.nan,
    }


def score_classes(truth, probability, typed, panel_count, num_panel, rows=None):
    """
    Return a DataFrame of the scores of the untyped sites of each class,
    and of all of them, for the haplotypes in the specified rows (all of
    them by default).
    """
    if rows is None:
        rows = np.arange(truth.shape[0])
    classes = site_classes(panel_count, num_panel)
    minor_is_derived = 2 * panel_count <= num_panel
    results = []
    for index, (label, _, _) in enumerate([*CLASSES, ("all", None, None)]):
        sites = ~typed if label == "all" else ~typed & (classes == index)
        results.append(
            {
                "minor allele count": label,
                "sites": int(np.sum(sites)),
                **score(
                    truth[rows][:, sites],
                    probability[rows][:, sites],
                    minor_is_derived[sites],
                ),
            }
        )
    return pd.DataFrame(results)


CALIBRATION_EDGES = [0, 0.001, 0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 0.999, 1]


def calibration(truth, probability, typed):
    """
    Return a DataFrame with a row for each range of the probability of the
    derived allele: the number of untyped alleles imputed with a
    probability in the range, their mean probability, and the fraction of
    them that are derived.
    """
    p = probability[:, ~typed].ravel()
    derived = truth[:, ~typed].ravel() == 1
    bins = np.clip(
        np.searchsorted(CALIBRATION_EDGES, p, side="right") - 1,
        0,
        len(CALIBRATION_EDGES) - 2,
    )
    results = []
    for index in range(len(CALIBRATION_EDGES) - 1):
        in_bin = bins == index
        count = int(np.sum(in_bin))
        results.append(
            {
                "probability": (
                    f"{CALIBRATION_EDGES[index]}-{CALIBRATION_EDGES[index + 1]}"
                ),
                "alleles": count,
                "mean probability": float(np.mean(p[in_bin])) if count > 0 else np.nan,
                "derived": float(np.mean(derived[in_bin])) if count > 0 else np.nan,
            }
        )
    return pd.DataFrame(results)


def check_pairs(targets):
    """
    Check that the target haplotypes are in pairs, one pair per individual.
    """
    sample_id = targets.sample_id.to_numpy()
    if len(sample_id) % 2 != 0 or not np.array_equal(sample_id[::2], sample_id[1::2]):
        raise ValueError("Target haplotypes are not in pairs")


@click.command()
@click.argument("dataset", type=click.Path(exists=True, path_type=pathlib.Path))
@click.argument("results", nargs=-1)
def main(dataset, results):
    """
    Score each of the RESULTS, given as NAME=FILE, on the DATASET, and
    print the tables in markdown.
    """
    panel, targets, truth, _, typed, panel_count = prepare.load_dataset(dataset)
    check_pairs(targets)
    num_panel = panel.num_samples
    frequency = panel_count / num_panel
    methods = {"panel frequency": np.broadcast_to(frequency, truth.shape)}
    for result in results:
        name, _, path = result.partition("=")
        methods[name] = np.load(path)["probability"]

    scores = {
        name: score_classes(truth, probability, typed, panel_count, num_panel)
        for name, probability in methods.items()
    }
    first = next(iter(scores.values()))
    for column, title in [
        ("r2", "r² of the imputed dosage"),
        ("wrong", "Fraction of alleles imputed wrongly"),
        ("found", "Fraction of minor alleles found"),
        ("right", "Fraction of alleles imputed as minor that are minor"),
    ]:
        table = first[["minor allele count", "sites", "minor"]].copy()
        table = table.rename(columns={"minor": "minor alleles"})
        for name, result in scores.items():
            table[name] = result[column]
        print(f"**{title}**\n")
        print(table.to_markdown(index=False, floatfmt=".4f"))
        print()

    print("**r² of the imputed dosage by superpopulation, all untyped sites**\n")
    rows = []
    for superpopulation, group in targets.groupby("superpopulation"):
        row = {"superpopulation": superpopulation, "haplotypes": len(group)}
        for name, probability in methods.items():
            result = score_classes(
                truth,
                probability,
                typed,
                panel_count,
                num_panel,
                rows=group.index.to_numpy(),
            )
            row[name] = result.r2.iloc[-1]
        rows.append(row)
    print(pd.DataFrame(rows).to_markdown(index=False, floatfmt=".4f"))
    print()

    for name, probability in methods.items():
        if name == "panel frequency":
            continue
        print(f"**Calibration of {name}**\n")
        print(
            calibration(truth, probability, typed).to_markdown(
                index=False, floatfmt=".4f"
            )
        )
        print()


if __name__ == "__main__":
    main()
