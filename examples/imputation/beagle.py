"""
Impute the untyped alleles of the targets of a dataset (see prepare.py)
with Beagle 5, as a baseline: the panel is the haplotypes of the samples of
the panel tree sequence, and the targets are phased at the typed sites.
"""

import gzip
import pathlib
import subprocess
import time

import click
import numpy as np

import prepare

CHROMOSOME = "chr20"
GENOTYPES = np.array([b"0|0", b"0|1", b"1|0", b"1|1"])


def write_vcf(path, position, ancestral, derived, sample_ids, rows):
    """
    Write a phased VCF with the ancestral state as REF and the derived
    state as ALT. rows is an iterable of an array for each site, with the
    alleles (0 or 1) of the two haplotypes of each sample in turn.
    """
    with gzip.open(path, "wb", compresslevel=3) as f:
        f.write(b"##fileformat=VCFv4.2\n")
        f.write(f"##contig=<ID={CHROMOSOME}>\n".encode())
        f.write(b'##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n')
        header = [
            "#CHROM",
            "POS",
            "ID",
            "REF",
            "ALT",
            "QUAL",
            "FILTER",
            "INFO",
            "FORMAT",
        ]
        f.write("\t".join(header + list(sample_ids)).encode() + b"\n")
        for j, alleles in enumerate(rows):
            fields = [
                CHROMOSOME,
                str(int(position[j])),
                ".",
                ancestral[j],
                derived[j],
                ".",
                "PASS",
                ".",
                "GT",
            ]
            calls = GENOTYPES[2 * alleles[0::2] + alleles[1::2]]
            f.write("\t".join(fields).encode() + b"\t" + b"\t".join(calls) + b"\n")


def write_plink_map(genetic_map, path):
    """
    Write the HapMap genetic map as a PLINK map: chromosome, marker ID,
    position in cM and position in bp.
    """
    position, cm = np.loadtxt(genetic_map, skiprows=1, usecols=(1, 3), unpack=True)
    with open(path, "w") as f:
        f.writelines(
            f"{CHROMOSOME} . {value:.10f} {int(bp)}\n" for bp, value in zip(position, cm)
        )


def panel_samples(panel):
    """
    Return the (nodes, sample_ids) tuple of the sample nodes of the panel,
    with the two nodes of each individual together, and the ID of each
    individual.
    """
    nodes = panel.samples()
    individual = panel.nodes_individual[nodes]
    if len(nodes) % 2 != 0 or not np.array_equal(individual[::2], individual[1::2]):
        raise ValueError("Panel haplotypes are not in pairs")
    sample_ids = [panel.individual(j).metadata["sample_id"] for j in individual[::2]]
    return nodes, sample_ids


def read_probabilities(path, position, num_haplotypes):
    """
    Return the probability of the ALT allele of each haplotype (rows) at
    each of the sites with the specified positions (columns), from the AP1
    and AP2 fields of Beagle's output. Sites that are not in the output
    are nan.
    """
    probability = np.full((num_haplotypes, len(position)), np.nan, dtype=np.float32)
    column = {int(p): j for j, p in enumerate(position)}
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            keys = fields[8].split(":")
            ap1 = keys.index("AP1")
            ap2 = keys.index("AP2")
            values = [call.split(":") for call in fields[9:]]
            j = column[int(fields[1])]
            probability[0::2, j] = [float(value[ap1]) for value in values]
            probability[1::2, j] = [float(value[ap2]) for value in values]
    return probability


@click.command()
@click.argument("dataset", type=click.Path(exists=True, path_type=pathlib.Path))
@click.argument("genetic_map", type=click.Path(exists=True, path_type=pathlib.Path))
@click.argument("jar", type=click.Path(exists=True, path_type=pathlib.Path))
@click.argument("work_dir", type=click.Path(path_type=pathlib.Path))
@click.argument("output", type=click.Path(path_type=pathlib.Path))
@click.option("--threads", default=1, show_default=True)
@click.option("--memory", default="8g", show_default=True, help="The Java heap size")
def main(dataset, genetic_map, jar, work_dir, output, threads, memory):
    """
    Run the Beagle JAR on the DATASET with the HapMap GENETIC_MAP, keeping
    its files in WORK_DIR, and write the probability of the derived allele
    of each target haplotype at each site to the OUTPUT npz file.
    """
    panel, targets, truth, _, typed, _ = prepare.load_dataset(dataset)
    position = panel.sites_position
    ancestral = [site.ancestral_state for site in panel.sites()]
    derived = [site.mutations[0].derived_state for site in panel.sites()]
    nodes, sample_ids = panel_samples(panel)
    target_ids = list(targets.sample_id[::2])
    if list(targets.sample_id[1::2]) != target_ids:
        raise ValueError("Target haplotypes are not in pairs")
    if len(set(sample_ids) & set(target_ids)) > 0:
        raise ValueError("A target is in the panel")

    work_dir.mkdir(parents=True, exist_ok=True)
    panel_vcf = work_dir / "panel.vcf.gz"
    targets_vcf = work_dir / "targets.vcf.gz"
    plink_map = work_dir / "plink.map"
    variants = panel.variants(samples=nodes, isolated_as_missing=False)
    write_vcf(
        panel_vcf,
        position,
        ancestral,
        derived,
        sample_ids,
        (variant.genotypes for variant in variants),
    )
    sites = np.flatnonzero(typed)
    write_vcf(
        targets_vcf,
        position[sites],
        [ancestral[j] for j in sites],
        [derived[j] for j in sites],
        target_ids,
        (truth[:, j] for j in sites),
    )
    write_plink_map(genetic_map, plink_map)

    prefix = work_dir / "imputed"
    command = [
        "java",
        f"-Xmx{memory}",
        "-jar",
        str(jar.resolve()),
        f"ref={panel_vcf.resolve()}",
        f"gt={targets_vcf.resolve()}",
        f"map={plink_map.resolve()}",
        f"out={prefix.resolve()}",
        "ap=true",
        f"nthreads={threads}",
    ]
    before = time.perf_counter()
    subprocess.run(command, check=True, cwd=work_dir)
    elapsed = time.perf_counter() - before

    probability = read_probabilities(f"{prefix}.vcf.gz", position, len(truth))
    num_missing = int(np.sum(np.all(np.isnan(probability), axis=0)))
    np.savez_compressed(output, probability=probability)
    print(f"Beagle: {elapsed:.0f} s with {threads} threads")
    print(f"Sites with no probability: {num_missing}")
    if not np.array_equal(probability[:, typed] > 0.5, truth[:, typed] == 1):
        raise ValueError("Beagle's alleles at the typed sites are not the input")


if __name__ == "__main__":
    main()
