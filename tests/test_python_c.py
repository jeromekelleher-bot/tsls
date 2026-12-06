"""
Tests for the low-level _tsls module.
"""

import numpy as np
import pytest
import tskit

import _tsls

TABLE_NAMES = [
    "individuals",
    "nodes",
    "edges",
    "migrations",
    "sites",
    "mutations",
    "populations",
    "provenances",
]


def example_ts():
    # 2.00┊    6    ┊
    #     ┊  ┏━┻━┓  ┊
    # 1.00┊  4   5  ┊
    #     ┊ ┏┻┓ ┏┻┓ ┊
    # 0.00┊ 0 1 2 3 ┊
    #     0         8
    tables = tskit.Tree.generate_balanced(4, span=8).tree_sequence.dump_tables()
    tables.sites.add_row(position=1, ancestral_state="A")
    tables.sites.add_row(position=3, ancestral_state="G")
    tables.sites.add_row(position=5, ancestral_state="A")
    tables.mutations.add_row(site=0, node=0, derived_state="T")
    # A mutation with a parent
    tables.mutations.add_row(site=1, node=4, derived_state="C")
    tables.mutations.add_row(site=1, node=1, derived_state="T")
    tables.mutations.add_row(site=2, node=5, derived_state="C")
    tables.sort()
    tables.build_index()
    tables.compute_mutation_parents()
    return tables.tree_sequence()


def tables_dict(ts):
    """
    Return the dictionary encoding of all the tables of the tree sequence,
    as tskit makes it. The arrays are copies.
    """
    return ts.dump_tables().asdict()


def viterbi(index, h):
    """
    Return the (left, right, parent, matched) tuple for the Viterbi path
    of the haplotype in a new Hmm for the index.
    """
    m = index.num_sites
    rate = np.full(m, 0.01)
    result = _tsls.Hmm(index).viterbi(np.array(h, dtype=np.int8), rate, rate, 0, m)
    path_length, left, right, parent, matched = result[:5]
    return left[:path_length], right[:path_length], parent[:path_length], matched


def assert_indexes_equal(index1, index2):
    assert index1.num_nodes == index2.num_nodes
    assert index1.num_sites == index2.num_sites
    np.testing.assert_array_equal(index1.num_alleles, index2.num_alleles)
    for h in [[0, 0, 0], [1, 1, 0], [0, 2, 0], [0, 0, 1]]:
        for a, b in zip(viterbi(index1, h), viterbi(index2, h)):
            np.testing.assert_array_equal(a, b)


class TestIndex:
    """
    Tests for the Index C Python interface.
    """

    def test_properties(self):
        ts = example_ts()
        index = _tsls.Index(tables_dict(ts))
        assert index.num_nodes == ts.num_nodes
        assert index.num_sites == ts.num_sites
        num_alleles = index.num_alleles
        assert num_alleles.dtype == np.int64
        assert list(num_alleles) == [2, 3, 2]

    def test_path(self):
        index = _tsls.Index(tables_dict(example_ts()))
        # The haplotype of node 1
        left, right, parent, matched = viterbi(index, [0, 2, 0])
        assert list(left) == [0]
        assert list(right) == [8]
        assert list(parent) == [1]
        assert list(matched) == [0, 2, 0]

    def test_no_arguments(self):
        with pytest.raises(TypeError):
            _tsls.Index()

    @pytest.mark.parametrize(
        "tables", [None, 1, "tables", [], (), tskit.TableCollection(1)]
    )
    def test_tables_not_a_dict(self, tables):
        with pytest.raises(TypeError):
            _tsls.Index(tables)

    def test_empty_dict(self):
        with pytest.raises(TypeError, match="sequence_length"):
            _tsls.Index({})

    def test_no_sequence_length(self):
        tables = tables_dict(example_ts())
        del tables["sequence_length"]
        with pytest.raises(TypeError, match="sequence_length"):
            _tsls.Index(tables)

    @pytest.mark.parametrize("name", TABLE_NAMES)
    def test_no_table(self, name):
        tables = tables_dict(example_ts())
        del tables[name]
        with pytest.raises(TypeError, match=name):
            _tsls.Index(tables)

    @pytest.mark.parametrize("name", TABLE_NAMES)
    def test_table_not_a_dict(self, name):
        tables = tables_dict(example_ts())
        tables[name] = []
        with pytest.raises(TypeError, match=name):
            _tsls.Index(tables)

    @pytest.mark.parametrize(
        ("name", "column"),
        [
            ("nodes", "time"),
            ("edges", "left"),
            ("sites", "ancestral_state_offset"),
            ("mutations", "node"),
        ],
    )
    def test_no_column(self, name, column):
        tables = tables_dict(example_ts())
        del tables[name][column]
        with pytest.raises(TypeError, match=column):
            _tsls.Index(tables)

    def test_bad_column(self):
        tables = tables_dict(example_ts())
        tables["edges"]["left"] = tables["edges"]["left"][:-1]
        with pytest.raises(ValueError, match="dimensions"):
            _tsls.Index(tables)
        tables["edges"]["left"] = ["a", "b"]
        with pytest.raises(ValueError):
            _tsls.Index(tables)

    @pytest.mark.parametrize("sequence_length", [0, -1, np.nan])
    def test_bad_sequence_length(self, sequence_length):
        tables = tables_dict(example_ts())
        tables["sequence_length"] = sequence_length
        with pytest.raises(ValueError, match="[Ss]equence length"):
            _tsls.Index(tables)

    def test_not_a_tree_sequence(self):
        tables = tables_dict(example_ts())
        tables["edges"]["child"] = tables["edges"]["parent"]
        with pytest.raises(ValueError):
            _tsls.Index(tables)

    def test_bad_mutation_parents(self):
        # tskit checks the mutation parents when it builds a tree sequence
        tables = tables_dict(example_ts())
        assert np.any(tables["mutations"]["parent"] != tskit.NULL)
        tables["mutations"]["parent"][:] = tskit.NULL
        with pytest.raises(ValueError, match="parent"):
            _tsls.Index(tables)

    def test_no_indexes(self):
        # The indexes are built if they are not given
        tables = tables_dict(example_ts())
        index1 = _tsls.Index(tables)
        del tables["indexes"]
        index2 = _tsls.Index(tables)
        assert_indexes_equal(index1, index2)

    def test_optional_columns(self):
        # Metadata, the individual and population of a node and the time of
        # a mutation are optional, and make no difference
        tables = tables_dict(example_ts())
        index1 = _tsls.Index(tables)
        for name in ["nodes", "edges", "sites", "mutations"]:
            del tables[name]["metadata"]
            del tables[name]["metadata_offset"]
        del tables["nodes"]["individual"]
        del tables["nodes"]["population"]
        del tables["mutations"]["time"]
        del tables["time_units"]
        del tables["encoding_version"]
        index2 = _tsls.Index(tables)
        assert_indexes_equal(index1, index2)

    def test_tables_are_copied(self):
        # The Index does not refer to the arrays it was built from
        ts = example_ts()
        tables = tables_dict(ts)
        index1 = _tsls.Index(tables)
        for name in ["nodes", "edges", "sites", "mutations", "indexes"]:
            for array in tables[name].values():
                if isinstance(array, np.ndarray):
                    array[:] = 0
        del tables
        assert_indexes_equal(index1, _tsls.Index(tables_dict(ts)))

    def test_failed_init(self):
        # The Index is not initialised after an error in the tables
        tables = tables_dict(example_ts())
        tables["edges"]["child"] = tables["edges"]["parent"]
        index = _tsls.Index.__new__(_tsls.Index)
        with pytest.raises(ValueError):
            index.__init__(tables)
        with pytest.raises(SystemError, match="not initialised"):
            _ = index.num_nodes

    def test_uninitialised(self):
        index = _tsls.Index.__new__(_tsls.Index)
        with pytest.raises(SystemError, match="not initialised"):
            _ = index.num_nodes
        with pytest.raises(SystemError, match="not initialised"):
            _ = index.num_sites
        with pytest.raises(SystemError, match="not initialised"):
            _ = index.num_alleles
        with pytest.raises(SystemError, match="not initialised"):
            _tsls.Hmm(index)

    def test_alleles(self):
        tables = tables_dict(example_ts())
        alleles = ["A", "T", "A", "C", "G", "T", "C", "A"]
        index = _tsls.Index(tables, alleles=alleles, num_alleles=[2, 4, 2])
        assert list(index.num_alleles) == [2, 4, 2]
        # The haplotype of node 1: A, T and A in the lists of their sites
        _, _, parent, matched = viterbi(index, [0, 3, 1])
        assert list(parent) == [1]
        assert list(matched) == [0, 3, 1]

    def test_alleles_without_num_alleles(self):
        tables = tables_dict(example_ts())
        with pytest.raises(ValueError, match="specified together"):
            _tsls.Index(tables, alleles=["A", "C", "G", "T"])
        with pytest.raises(ValueError, match="specified together"):
            _tsls.Index(tables, num_alleles=[2, 2, 2])

    def test_bad_alleles(self):
        tables = tables_dict(example_ts())
        alleles = ["A", "C", "G", "T"] * 3
        with pytest.raises(TypeError, match="sequence"):
            _tsls.Index(tables, alleles=1, num_alleles=[4, 4, 4])
        with pytest.raises(ValueError, match="one entry for each site"):
            _tsls.Index(tables, alleles=alleles, num_alleles=[4, 4])
        with pytest.raises(ValueError):
            _tsls.Index(tables, alleles=alleles, num_alleles=[[4, 4, 4]])
        with pytest.raises(ValueError, match="sum of num_alleles"):
            _tsls.Index(tables, alleles=alleles, num_alleles=[4, 4, 3])
        with pytest.raises(TypeError):
            _tsls.Index(tables, alleles=[b"A"] * 12, num_alleles=[4, 4, 4])
        # An ancestral or derived state that is not in the list
        with pytest.raises(ValueError, match="allele"):
            _tsls.Index(tables, alleles=["A", "C"] * 3, num_alleles=[2, 2, 2])
