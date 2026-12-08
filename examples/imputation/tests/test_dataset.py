"""
Tests for making a dataset, scoring results and Beagle's files.
"""

import gzip

import msprime
import numpy as np
import pandas as pd
import pytest
import tskit

import beagle
import evaluate
import impute
import prepare


def pedigree(rows):
    columns = ["FamilyID", "SampleID", "FatherID", "MotherID", "Superpopulation"]
    return pd.DataFrame(rows, columns=columns)


class TestTargets:
    def test_unrelated(self):
        df = pedigree(
            [
                ("a", "a", "0", "0", "EUR"),
                # A trio
                ("f", "child", "father", "mother", "EUR"),
                ("f", "father", "0", "0", "EUR"),
                ("f", "mother", "0", "0", "EUR"),
                # A parent in a family of its own
                ("p", "p", "0", "0", "AFR"),
                ("c", "c", "p", "0", "AFR"),
                # Two of a family with no parents listed
                ("s", "s1", "0", "0", "AFR"),
                ("s", "s2", "0", "0", "AFR"),
                ("b", "b", "0", "0", "AFR"),
            ]
        )
        assert list(prepare.unrelated(df).SampleID) == ["a", "b"]

    def test_choose_targets(self):
        rows = [(f"e{j}", f"e{j}", "0", "0", "EUR") for j in range(10)]
        rows += [(f"a{j}", f"a{j}", "0", "0", "AFR") for j in range(5)]
        chosen = prepare.choose_targets(pedigree(rows), 3, np.random.default_rng(1))
        assert list(chosen.Superpopulation) == ["AFR"] * 3 + ["EUR"] * 3
        assert len(set(chosen.SampleID)) == 6


def simulate(seed=1):
    ts = msprime.sim_ancestry(
        10,
        population_size=1e3,
        sequence_length=1e5,
        recombination_rate=1e-7,
        random_seed=seed,
    )
    return msprime.sim_mutations(
        ts, rate=1e-6, model=msprime.BinaryMutationModel(), random_seed=seed
    )


class TestPanel:
    def test_cut_region(self):
        ts = simulate()
        cut = prepare.cut_region(ts, 10, 30)
        assert cut.num_nodes == ts.num_nodes
        np.testing.assert_array_equal(cut.sites_position, ts.sites_position[10:40])
        np.testing.assert_array_equal(cut.genotype_matrix(), ts.genotype_matrix()[10:40])

    def test_cut_region_to_the_end(self):
        ts = simulate()
        cut = prepare.cut_region(ts, ts.num_sites - 5, 10)
        np.testing.assert_array_equal(cut.sites_position, ts.sites_position[-5:])

    def panel_with_root(self):
        """
        A tree sequence with node 0 above the root of every tree and no
        mutations above the samples, as tsinfer makes them.
        """
        ts = simulate()
        ts = ts.delete_sites(np.unique(ts.mutations_site[ts.mutations_node < 20]))
        tables = ts.dump_tables()
        top = tables.nodes.add_row(time=ts.max_root_time + 1)
        for tree in ts.trees():
            tables.edges.add_row(tree.interval.left, tree.interval.right, top, tree.root)
        tables.sort()
        # Number the top node 0, as tsinfer does
        order = np.concatenate([[top], np.arange(top)]).astype(np.int32)
        tables.subset(order)
        tables.sort()
        return tables.tree_sequence()

    def test_make_panel(self):
        ts = self.panel_with_root()
        assert all(tree.root == 0 for tree in ts.trees())
        targets = ts.samples()[[2, 3]]
        panel = prepare.make_panel(ts, targets)
        assert panel.num_nodes == ts.num_nodes
        others = np.setdiff1d(ts.samples(), targets)
        np.testing.assert_array_equal(panel.samples(), others)
        np.testing.assert_array_equal(
            panel.genotype_matrix(), ts.genotype_matrix(samples=others)
        )
        for tree in panel.trees():
            assert tree.parent(targets[0]) == tskit.NULL
            assert tree.num_children(0) == 0

    def test_target_with_a_mutation(self):
        ts = simulate()
        node = ts.mutations_node[ts.mutations_node < 20][0]
        with pytest.raises(ValueError, match="mutations"):
            prepare.make_panel(ts, np.array([node]))

    def test_target_with_children(self):
        ts = simulate()
        with pytest.raises(ValueError, match="children"):
            prepare.make_panel(ts, np.array([ts.edges_parent[0]]))

    def test_derived_counts(self):
        ts = simulate()
        expected = np.sum(ts.genotype_matrix() != 0, axis=1)
        np.testing.assert_array_equal(prepare.derived_counts(ts), expected)

    def test_choose_typed(self):
        position = np.array([0, 10, 20, 30, 40, 50, 60])
        frequency = np.array([0.5, 0.5, 0.01, 0.96, 0.9, 0.1, 0.3])
        typed = prepare.choose_typed(position, frequency, 0.05, 25)
        np.testing.assert_array_equal(np.flatnonzero(typed), [0, 4])


class TestRecombination:
    def test_probabilities(self, tmp_path):
        path = tmp_path / "map.txt"
        path.write_text(
            "Chromosome Position(bp) Rate(cM/Mb) Map(cM)\nc 0 1 0\nc 1000 1 10\n"
        )
        r = impute.recombination(path, np.array([0, 100, 500]), 2)
        # 1 cM and 4 cM, in Morgans
        np.testing.assert_allclose(r, [0, 1 - np.exp(-0.02), 1 - np.exp(-0.08)])

    def test_individual_rows(self):
        np.testing.assert_array_equal(impute.individual_rows(20, 2), [0, 1, 10, 11])
        np.testing.assert_array_equal(impute.individual_rows(6, 3), np.arange(6))

    def test_typed_haplotypes(self):
        truth = np.array([[0, 1, 1], [1, 0, 0]])
        H = impute.typed_haplotypes(truth, np.array([True, False, True]))
        assert H.dtype == np.int8
        np.testing.assert_array_equal(H, [[0, -1, 1], [1, -1, 0]])


class TestScores:
    def test_site_classes(self):
        counts = np.array([0, 1, 2, 5, 6, 20, 21, 99, 100, 499, 500, 5000, 9999, 10000])
        classes = evaluate.site_classes(counts, 10_000)
        labels = [evaluate.CLASSES[j][0] for j in classes]
        assert labels == [
            "0",
            "1",
            "2-5",
            "2-5",
            "6-20",
            "6-20",
            "21 to 1%",
            "21 to 1%",
            "1-5%",
            "1-5%",
            "5-50%",
            "5-50%",
            "1",
            "0",
        ]

    def test_r_squared(self):
        assert evaluate.r_squared([0, 1, 2], [1, 3, 5]) == pytest.approx(1)
        assert evaluate.r_squared([0, 1, 0, 1], [0, 0, 1, 1]) == pytest.approx(0)
        assert np.isnan(evaluate.r_squared([0, 0], [0, 1]))
        assert np.isnan(evaluate.r_squared([], []))

    def test_perfect(self):
        truth = np.array([[0, 1], [1, 1], [0, 0], [0, 1]])
        result = evaluate.score(truth, truth.astype(float), np.array([True, False]))
        assert result["r2"] == pytest.approx(1)
        assert result["wrong"] == 0
        # One derived allele at the first site, one ancestral at the second
        assert result["minor"] == 2
        assert result["found"] == 1
        assert result["right"] == 1

    def test_score(self):
        truth = np.array([[1, 0, 0], [0, 0, 0], [1, 1, 0], [0, 0, 0]])
        probability = np.array(
            [[0.9, 0.6, 0.1], [0.2, 0.1, 0.1], [0.4, 0.8, 0.1], [0.1, 0.1, 0.1]]
        )
        result = evaluate.score(truth, probability, np.array([True, True, True]))
        # Wrong: the first haplotype at the second site, the third at the first
        assert result["wrong"] == pytest.approx(2 / 12)
        assert result["minor"] == 3
        assert result["found"] == pytest.approx(2 / 3)
        assert result["right"] == pytest.approx(2 / 3)
        dosage = np.array([[1.1, 0.7, 0.2], [0.5, 0.9, 0.2]])
        true_dosage = np.array([[1, 0, 0], [1, 1, 0]])
        assert result["r2"] == pytest.approx(
            np.corrcoef(dosage.ravel(), true_dosage.ravel())[0, 1] ** 2
        )

    def test_score_is_of_the_minor_allele(self):
        # Two sites that differ only in which allele is derived
        one_truth = np.array([[1], [0], [0], [0], [0], [0]])
        one_probability = np.array([[0.7], [0.2], [0.4], [0.3], [0.1], [0.1]])
        truth = np.hstack([one_truth, 1 - one_truth])
        probability = np.hstack([one_probability, 1 - one_probability])
        both = evaluate.score(truth, probability, np.array([True, False]))
        one = evaluate.score(one_truth, one_probability, np.array([True]))
        assert one["r2"] < 1
        assert both["r2"] == pytest.approx(one["r2"])
        assert both["minor"] == 2
        assert both["found"] == 1
        assert both["wrong"] == 0
        # Read as the derived allele, the score is for telling the sites apart
        derived = evaluate.score(truth, probability, np.array([True, True]))
        assert derived["r2"] > both["r2"]

    def test_score_classes(self):
        rng = np.random.default_rng(1)
        truth = rng.integers(0, 2, size=(4, 50))
        probability = rng.random((4, 50))
        typed = np.arange(50) % 10 == 0
        panel_count = rng.integers(0, 1000, size=50)
        df = evaluate.score_classes(truth, probability, typed, panel_count, 1000)
        assert list(df["minor allele count"]) == [c[0] for c in evaluate.CLASSES] + [
            "all"
        ]
        assert df.sites.iloc[-1] == 45
        assert np.sum(df.sites.iloc[:-1]) == 45
        assert np.sum(df.minor.iloc[:-1]) == df.minor.iloc[-1]
        rows = np.array([0, 1])
        some = evaluate.score_classes(
            truth, probability, typed, panel_count, 1000, rows=rows
        )
        expected = evaluate.score_classes(
            truth[rows], probability[rows], typed, panel_count, 1000
        )
        pd.testing.assert_frame_equal(some, expected)

    def test_calibration(self):
        truth = np.array([[1, 0, 1, 1], [0, 0, 1, 0]])
        probability = np.array([[0.95, 0.95, 0.2, 1.0], [0.0, 0.05, 0.25, 0.92]])
        typed = np.array([False, True, False, False])
        df = evaluate.calibration(truth, probability, typed).set_index("probability")
        assert np.sum(df.alleles) == 6
        assert df.alleles["0.9-0.99"] == 2
        assert df["mean probability"]["0.9-0.99"] == pytest.approx(0.935)
        assert df.derived["0.9-0.99"] == 0.5
        assert df.alleles["0.1-0.3"] == 2
        assert df.derived["0.1-0.3"] == 1
        assert df.alleles["0-0.001"] == 1
        assert df.alleles["0.999-1"] == 1

    def test_check_pairs(self):
        evaluate.check_pairs(pd.DataFrame({"sample_id": ["a", "a", "b", "b"]}))
        with pytest.raises(ValueError, match="pairs"):
            evaluate.check_pairs(pd.DataFrame({"sample_id": ["a", "b", "b", "a"]}))


class TestBeagleFiles:
    def test_write_vcf(self, tmp_path):
        path = tmp_path / "x.vcf.gz"
        G = np.array([[0, 1, 1, 1], [1, 0, 0, 0]])
        beagle.write_vcf(path, [100.0, 250.0], ["A", "C"], ["G", "T"], ["s1", "s2"], G)
        with gzip.open(path, "rt") as f:
            lines = [line.rstrip("\n") for line in f if not line.startswith("##")]
        assert lines[0].split("\t")[-3:] == ["FORMAT", "s1", "s2"]
        assert lines[1] == "chr20\t100\t.\tA\tG\t.\tPASS\t.\tGT\t0|1\t1|1"
        assert lines[2] == "chr20\t250\t.\tC\tT\t.\tPASS\t.\tGT\t1|0\t0|0"

    def test_read_probabilities(self, tmp_path):
        path = tmp_path / "x.vcf.gz"
        with gzip.open(path, "wt") as f:
            f.write("##fileformat=VCFv4.2\n#CHROM\tPOS\n")
            f.write(
                "chr20\t250\t.\tC\tT\t.\tPASS\t.\tGT:DS:AP1:AP2"
                "\t0|1:1:0.1:0.9\t0|0:0:0:0.25\n"
            )
        P = beagle.read_probabilities(path, np.array([100.0, 250.0]), 4)
        assert np.all(np.isnan(P[:, 0]))
        np.testing.assert_allclose(P[:, 1], [0.1, 0.9, 0, 0.25])

    def test_write_plink_map(self, tmp_path):
        hapmap = tmp_path / "map.txt"
        hapmap.write_text(
            "Chromosome Position(bp) Rate(cM/Mb) Map(cM)\nc 5 1 0\nc 1000 1 2.5\n"
        )
        path = tmp_path / "plink.map"
        beagle.write_plink_map(hapmap, path)
        assert path.read_text().splitlines() == [
            "chr20 . 0.0000000000 5",
            "chr20 . 2.5000000000 1000",
        ]

    def test_panel_samples(self):
        ts = simulate()
        tables = ts.dump_tables()
        tables.individuals.metadata_schema = tskit.MetadataSchema({"codec": "json"})
        individuals = tables.individuals.copy()
        tables.individuals.clear()
        for j in range(len(individuals)):
            tables.individuals.add_row(metadata={"sample_id": f"s{j}"})
        nodes, sample_ids = beagle.panel_samples(tables.tree_sequence())
        np.testing.assert_array_equal(nodes, np.arange(20))
        assert sample_ids == [f"s{j}" for j in range(10)]
