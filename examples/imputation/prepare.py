"""
Make an imputation dataset from tsinfer's tree sequence of 1000 Genomes
chr20p (see ../../benchmarking/README.md for the data).

The targets are individuals with no relatives in the cohort. The panel is
the tree sequence over a region of sites, without the sample nodes of the
targets. The targets keep their alleles at the typed sites, which stand in
for a genotyping array, and the rest are to be imputed.

The dataset directory holds:

- panel.trees: the panel.
- targets.csv: a row for each target haplotype, in the order of the rows
  of the arrays below.
- haplotypes.npz: truth (the alleles of the target haplotypes at every
  site of the panel: 0 ancestral, 1 derived), missing (true where the
  allele was missing in the genotypes that tsinfer was given, so that
  truth is tsinfer's own imputation), typed (true for the typed sites)
  and panel_count (the number of panel haplotypes with the derived
  allele at each site).
"""

import pathlib

import click
import numpy as np
import pandas as pd
import tskit
import zarr

SAMPLES_TS = "tgp_chr20p_inferred_samples_raw.trees"
SAMPLES_ZARR = "tgp_chr20p_samples_masked.zarr"


def unrelated(pedigree):
    """
    Return the rows of the pedigree for the individuals with no parent,
    child or other family member in it.
    """
    parents = set(pedigree.FatherID) | set(pedigree.MotherID)
    family_size = pedigree.groupby("FamilyID").SampleID.transform("size")
    return pedigree[
        (pedigree.FatherID == "0")
        & (pedigree.MotherID == "0")
        & ~pedigree.SampleID.isin(parents)
        & (family_size == 1)
    ]


def choose_targets(pedigree, num_per_superpopulation, rng):
    """
    Return the rows of the pedigree for the targets: the specified number
    of unrelated individuals of each superpopulation, chosen at random.
    """
    chosen = []
    for _, group in unrelated(pedigree).groupby("Superpopulation"):
        rows = rng.choice(len(group), size=num_per_superpopulation, replace=False)
        chosen.append(group.iloc[np.sort(rows)])
    return pd.concat(chosen)


def cut_region(ts, first_site, num_sites):
    """
    Return the tree sequence cut down to the specified sites, with the same
    nodes.
    """
    position = ts.sites_position
    end = first_site + num_sites
    right = ts.sequence_length if end >= ts.num_sites else position[end]
    cut = ts.keep_intervals(
        [[position[first_site], right]], simplify=False, record_provenance=False
    )
    assert np.array_equal(cut.sites_position, position[first_site:end])
    return cut


def make_panel(ts, target_nodes):
    """
    Return the tree sequence without the target nodes as samples: they
    stay in the node table, so that node IDs are unchanged, but have no
    edges. The edges below node 0 are removed too. tsinfer puts it above
    the root of the ancestors, and it is not a haplotype.
    """
    tables = ts.dump_tables()
    if np.any(np.isin(tables.edges.parent, target_nodes)):
        raise ValueError("A target node has children")
    if np.any(np.isin(tables.mutations.node, target_nodes)):
        raise ValueError("A target node has mutations")
    tables.edges.keep_rows(
        ~np.isin(tables.edges.child, target_nodes) & (tables.edges.parent != 0)
    )
    flags = tables.nodes.flags
    flags[target_nodes] &= ~np.uint32(tskit.NODE_IS_SAMPLE)
    tables.nodes.flags = flags
    tables.build_index()
    return tables.tree_sequence()


def derived_counts(ts):
    """
    Return the number of samples with the derived allele at each site.
    """
    count = np.zeros(ts.num_sites, dtype=np.int64)
    for variant in ts.variants(isolated_as_missing=False):
        count[variant.site.id] = np.sum(variant.genotypes != 0)
    return count


def choose_typed(position, frequency, min_frequency, spacing):
    """
    Return a boolean array that is true for the typed sites: going along
    the sequence, each site with a minor allele frequency of at least
    min_frequency that is at least spacing from the last one chosen.
    """
    minor = np.minimum(frequency, 1 - frequency)
    typed = np.zeros(len(position), dtype=bool)
    last = -np.inf
    for site in np.flatnonzero(minor >= min_frequency):
        if position[site] - last >= spacing:
            typed[site] = True
            last = position[site]
    return typed


def input_genotypes(store, position, sample_ids, ploidy_index):
    """
    Return the (derived, missing) tuple for the haplotypes of the specified
    samples in the VCF Zarr store that tsinfer was given, at the sites with
    the specified positions: whether each allele is derived, and whether
    it is missing. Each has a row for each haplotype.
    """
    store_position = store["variant_position"][:]
    # The sites that tsinfer was given (see full_inference.toml). Positions
    # are duplicated in the store, but not among these.
    include = (
        (store["variant_match_eval_inference_site_mask"][:] == 0)
        & (store["variant_match_eval_derived_ac"][:] != 1)
        & np.isin(store_position, position)
    )
    variants = np.flatnonzero(include)
    if not np.array_equal(store_position[variants], position):
        raise ValueError("The sites are not those of the store")
    alleles = store["variant_allele"].get_orthogonal_selection((variants,))
    ancestral = store["variant_ancestral_allele"].get_orthogonal_selection((variants,))
    ancestral_index = np.full(len(variants), -1, dtype=np.int8)
    for j in range(alleles.shape[1]):
        ancestral_index[alleles[:, j] == ancestral] = j
    if np.any(ancestral_index < 0):
        raise ValueError("Ancestral allele not found")
    store_ids = list(store["sample_id"][:])
    individuals = np.array([store_ids.index(sample_id) for sample_id in sample_ids])
    unique, inverse = np.unique(individuals, return_inverse=True)
    selection = (variants, unique, slice(None))
    G = store["call_genotype"].get_orthogonal_selection(selection)
    mask = store["call_genotype_mask"].get_orthogonal_selection(selection)
    G = G[:, inverse, ploidy_index]
    missing = (G < 0) | mask[:, inverse, ploidy_index]
    derived = G != ancestral_index[:, np.newaxis]
    return derived.T, missing.T


def load_dataset(path):
    """
    Return the (panel, targets, truth, missing, typed, panel_count) tuple
    of the dataset in the specified directory.
    """
    path = pathlib.Path(path)
    panel = tskit.load(path / "panel.trees")
    targets = pd.read_csv(path / "targets.csv")
    arrays = np.load(path / "haplotypes.npz")
    return (
        panel,
        targets,
        arrays["truth"],
        arrays["missing"],
        arrays["typed"],
        arrays["panel_count"],
    )


@click.command()
@click.argument("data_dir", type=click.Path(exists=True, path_type=pathlib.Path))
@click.argument("pedigree", type=click.Path(exists=True, path_type=pathlib.Path))
@click.argument("out_dir", type=click.Path(path_type=pathlib.Path))
@click.option("--first-site", default=260_000, show_default=True)
@click.option("--num-sites", default=60_000, show_default=True)
@click.option(
    "--num-targets",
    default=20,
    show_default=True,
    help="The number of target individuals of each superpopulation",
)
@click.option(
    "--min-frequency",
    default=0.05,
    show_default=True,
    help="The lowest minor allele frequency of a typed site",
)
@click.option(
    "--spacing",
    default=3000.0,
    show_default=True,
    help="The least distance between typed sites, in bp",
)
@click.option("--seed", default=42, show_default=True)
def main(
    data_dir,
    pedigree,
    out_dir,
    first_site,
    num_sites,
    num_targets,
    min_frequency,
    spacing,
    seed,
):
    """
    Make the dataset in OUT_DIR from the chr20p data in DATA_DIR and the
    1000 Genomes PEDIGREE file (20130606_g1k_3202_samples_ped_population.txt).
    """
    rng = np.random.default_rng(seed)
    raw = tskit.load(data_dir / SAMPLES_TS)
    pedigree = pd.read_csv(pedigree, sep=" ", dtype=str)
    chosen = choose_targets(pedigree, num_targets, rng).set_index("SampleID")

    rows = []
    for individual in raw.individuals():
        sample_id = individual.metadata["sample_id"]
        if sample_id in chosen.index:
            for node in individual.nodes:
                metadata = raw.node(node).metadata
                assert metadata["sample_id"] == sample_id
                rows.append(
                    {
                        "sample_id": sample_id,
                        "ploidy_index": metadata["ploidy_index"],
                        "node": node,
                        "population": chosen.Population[sample_id],
                        "superpopulation": chosen.Superpopulation[sample_id],
                    }
                )
    targets = pd.DataFrame(rows)
    assert len(targets) == 2 * len(chosen)
    target_nodes = targets.node.to_numpy()

    region = cut_region(raw, first_site, num_sites)
    position = region.sites_position
    truth = region.genotype_matrix(samples=target_nodes).T.astype(np.int8)
    store = zarr.open_group(data_dir / SAMPLES_ZARR, mode="r")
    derived, missing = input_genotypes(
        store, position, targets.sample_id, targets.ploidy_index.to_numpy()
    )
    if not np.array_equal(truth[~missing] == 1, derived[~missing]):
        raise ValueError("The tree sequence does not have the input genotypes")

    panel = make_panel(region, target_nodes)
    panel_count = derived_counts(panel)
    typed = choose_typed(
        position, panel_count / panel.num_samples, min_frequency, spacing
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    panel.dump(out_dir / "panel.trees")
    targets.to_csv(out_dir / "targets.csv", index=False)
    np.savez_compressed(
        out_dir / "haplotypes.npz",
        truth=truth,
        missing=missing,
        typed=typed,
        panel_count=panel_count,
    )
    length = position[-1] - position[0]
    print(f"Sites: {panel.num_sites} over {length / 1e6:.2f} Mb")
    print(f"Panel: {panel.num_samples} haplotypes, {panel.num_nodes} nodes")
    print(f"Targets: {len(targets)} haplotypes")
    print(f"Typed sites: {np.sum(typed)} (one per {length / np.sum(typed):.0f} bp)")
    print(f"Missing input genotypes of the targets: {np.sum(missing)}")
    print(f"Sites with no derived allele in the panel: {np.sum(panel_count == 0)}")


if __name__ == "__main__":
    main()
