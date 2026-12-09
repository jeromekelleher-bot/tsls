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


def disjoint_trees_ts():
    # Two trees with no nodes in common
    #
    # 1.00┊  2  ┊  5  ┊
    #     ┊ ┏┻┓ ┊ ┏┻┓ ┊
    # 0.00┊ 0 1 ┊ 3 4 ┊
    #     0     5    10
    tables = tskit.TableCollection(sequence_length=10)
    for time in [0, 0, 1, 0, 0, 1]:
        tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE if time == 0 else 0, time=time)
    for left, right, parent, child in [
        (0, 5, 2, 0),
        (0, 5, 2, 1),
        (5, 10, 5, 3),
        (5, 10, 5, 4),
    ]:
        tables.edges.add_row(left, right, parent, child)
    tables.sites.add_row(position=2, ancestral_state="A")
    tables.sites.add_row(position=7, ancestral_state="A")
    tables.mutations.add_row(site=0, node=0, derived_state="T")
    tables.mutations.add_row(site=1, node=3, derived_state="T")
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
    m = len(index.num_alleles)
    rate = np.full(m, 0.01)
    result = _tsls.Hmm(index).viterbi(np.array(h, dtype=np.int8), rate, rate, 0, m)
    path_length, left, right, parent, matched = result[:5]
    return left[:path_length], right[:path_length], parent[:path_length], matched


def assert_indexes_equal(index1, index2):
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
        num_alleles = index.num_alleles
        assert num_alleles.dtype == np.int64
        assert list(num_alleles) == [2, 3, 2]
        num_tree_nodes = index.num_tree_nodes
        assert num_tree_nodes.dtype == np.int64
        assert list(num_tree_nodes) == [7, 7, 7]

    def test_num_tree_nodes_changes(self):
        # Each tree has three of the six nodes
        index = _tsls.Index(tables_dict(disjoint_trees_ts()))
        assert list(index.num_tree_nodes) == [3, 3]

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
            _ = index.num_alleles
        with pytest.raises(SystemError, match="not initialised"):
            _ = index.num_tree_nodes

    def test_uninitialised(self):
        index = _tsls.Index.__new__(_tsls.Index)
        with pytest.raises(SystemError, match="not initialised"):
            _ = index.num_alleles
        with pytest.raises(SystemError, match="not initialised"):
            _ = index.num_tree_nodes
        with pytest.raises(SystemError, match="not initialised"):
            _tsls.Hmm(index)
        with pytest.raises(SystemError, match="not initialised"):
            _tsls.Sweep(index)

    def test_alleles(self):
        tables = tables_dict(example_ts())
        alleles = ["A", "T", "A", "C", "G", "T", "C", "A"]
        index = _tsls.Index(tables, alleles=alleles, num_alleles=[2, 4, 2])
        assert list(index.num_alleles) == [2, 4, 2]
        # The haplotype of node 1: A, T and A in the lists of their sites
        _, _, parent, matched = viterbi(index, [0, 3, 1])
        assert list(parent) == [1]
        assert list(matched) == [0, 3, 1]

    def test_alleles_sequences(self):
        # The alleles are any sequence of strings, and num_alleles a
        # sequence of integers or an array that is cast to uint64 without
        # loss
        tables = tables_dict(example_ts())
        alleles = ["A", "T", "A", "C", "G", "T", "C", "A"]
        expected = _tsls.Index(tables, alleles=alleles, num_alleles=[2, 4, 2])
        for alleles_arg, num_alleles_arg in [
            (tuple(alleles), (2, 4, 2)),
            (np.array(alleles), np.array([2, 4, 2], dtype=np.uint64)),
            (np.array(alleles, dtype=object), np.array([2, 4, 2], dtype=np.uint8)),
            (iter(alleles), [2, 4, 2]),
        ]:
            index = _tsls.Index(tables, alleles=alleles_arg, num_alleles=num_alleles_arg)
            assert_indexes_equal(index, expected)
        for dtype in [np.int8, np.int64, np.float64]:
            with pytest.raises(TypeError, match="Cannot cast"):
                _tsls.Index(
                    tables, alleles=alleles, num_alleles=np.array([2, 4, 2], dtype=dtype)
                )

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

    def test_unknown_allele(self):
        # An ancestral or derived state that is not in the list of its site
        tables = tables_dict(example_ts())
        with pytest.raises(ValueError, match="not in its site.s list"):
            _tsls.Index(tables, alleles=["A", "C"] * 3, num_alleles=[2, 2, 2])

    def test_duplicate_allele(self):
        tables = tables_dict(example_ts())
        alleles = ["A", "T", "A", "C", "G", "T", "T", "C", "A"]
        with pytest.raises(ValueError, match="unique"):
            _tsls.Index(tables, alleles=alleles, num_alleles=[2, 5, 2])

    def test_too_many_alleles(self):
        tables = tables_dict(example_ts())
        many = ["A", "C", "G", "T"] + [f"x{j}" for j in range(124)]
        assert len(many) == 128
        with pytest.raises(ValueError, match="Too many"):
            _tsls.Index(
                tables, alleles=["A", "T", *many, "C", "A"], num_alleles=[2, 128, 2]
            )
        index = _tsls.Index(
            tables, alleles=["A", "T", *many[:-1], "C", "A"], num_alleles=[2, 127, 2]
        )
        assert list(index.num_alleles) == [2, 127, 2]


ACGT = ["A", "C", "G", "T"]
# The haplotypes of nodes in example_ts, with the alleles numbered as tskit
# does and by their index in ACGT. Every node is a state of the HMM, and
# nodes 2 and 3 have the haplotype of node 5.
NODE_HAPLOTYPES = {0: [1, 1, 0], 1: [0, 2, 0], 5: [0, 0, 1]}
ACGT_NODE_HAPLOTYPES = {0: [3, 1, 0], 1: [0, 3, 0], 5: [0, 2, 1]}
SAME_HAPLOTYPE = {0: (0,), 1: (1,), 5: (2, 3, 5)}
ALL_NODE_HAPLOTYPES = [
    [1, 1, 0],
    [0, 2, 0],
    [0, 0, 1],
    [0, 0, 1],
    [0, 1, 0],
    [0, 0, 1],
    [0, 0, 0],
]
NUM_SITES = 3
NUM_NODES = 7
RATE = np.full(NUM_SITES, 0.01)


def example_index():
    return _tsls.Index(tables_dict(example_ts()))


def acgt_index():
    """
    Return the Index for example_ts in which the alleles of every site are
    ACGT, so that a haplotype can have an allele that no node has.
    """
    return _tsls.Index(
        tables_dict(example_ts()),
        alleles=ACGT * NUM_SITES,
        num_alleles=[len(ACGT)] * NUM_SITES,
    )


def isolated_node_index():
    """
    Return the Index for example_ts with one more node, which is in no
    tree.
    """
    tables = example_ts().dump_tables()
    tables.nodes.add_row(time=0)
    return _tsls.Index(tables_dict(tables.tree_sequence()))


# The likelihood models, and the number of nodes that a recombination
# chooses among in each for isolated_node_index
MODEL_NUM_NODES = [
    (_tsls.MODEL_ALL_NODES, NUM_NODES + 1),
    (_tsls.MODEL_TREE_NODES, NUM_NODES),
    (_tsls.MODEL_CONSERVING, NUM_NODES),
]
BAD_MODELS = [-1, 3, 100]


def haplotype(values):
    return np.array(values, dtype=np.int8)


def certain_recombination():
    """
    Return the (h, recombination, mismatch) tuple of a haplotype with no
    alleles and the rates of a certain recombination and of no mismatch.
    The normalisation factor of each site in the forward algorithm is then
    the proportion of the nodes that a recombination chooses among that are
    in the tree (see certain_recombination_norm).
    """
    h = haplotype([_tsls.MISSING_DATA] * NUM_SITES)
    return h, np.ones(NUM_SITES), np.zeros(NUM_SITES)


def certain_recombination_norm(num_nodes):
    """
    Return the normalisation factors of the forward algorithm for
    certain_recombination when NUM_NODES nodes are in the tree at every
    site, of the num_nodes that a recombination chooses among. The first
    site has the factor twice: for the start, which is uniform over the
    same nodes, and for the recombination into the site.
    """
    norm = np.full(NUM_SITES, NUM_NODES / num_nodes)
    norm[0] *= NUM_NODES / num_nodes
    return norm


def run_method(hmm, method, h, recombination=RATE, mismatch=RATE, **kwargs):
    """
    Run the specified method of the Hmm on the haplotype over all the
    sites, with the arguments that the method takes.
    """
    args = [h, recombination, mismatch]
    if method in ("viterbi", "viterbi_matrix"):
        args.extend([0, NUM_SITES])
    elif method == "backward_matrix":
        norm = hmm.forward_matrix(haplotype(NODE_HAPLOTYPES[1]), RATE, RATE)[0]
        args.append(norm)
    return getattr(hmm, method)(*args, **kwargs)


METHODS = ["viterbi", "viterbi_matrix", "forward_matrix", "backward_matrix"]
VITERBI_METHODS = ["viterbi", "viterbi_matrix"]
MATRIX_METHODS = ["forward_matrix", "backward_matrix"]
STATISTICS = [
    "mean_traceback_size",
    "mean_num_values",
    "max_num_values",
    "mean_num_updated",
    "mean_delta_size",
    "num_sparse_sites",
    "total_memory",
]


def assert_compressed_matrix(matrix, *, with_flags):
    """
    Check the arrays of a compressed matrix: (normalisation_factor,
    offsets, nodes, values) and, for Viterbi, the flags.
    """
    assert isinstance(matrix, tuple)
    assert len(matrix) == (5 if with_flags else 4)
    norm, offsets, nodes, values = matrix[:4]
    assert norm.dtype == np.float64
    assert norm.shape == (NUM_SITES,)
    assert offsets.dtype == np.uint64
    assert offsets.shape == (NUM_SITES + 1,)
    assert offsets[0] == 0
    assert np.all(np.diff(offsets.astype(np.int64)) > 0)
    total = int(offsets[-1])
    assert nodes.dtype == np.int32
    assert nodes.shape == (total,)
    assert np.all((nodes >= 0) & (nodes < NUM_NODES))
    assert values.dtype == np.float64
    assert values.shape == (total,)
    assert np.all(values >= 0)
    if with_flags:
        flags = matrix[4]
        assert flags.dtype == np.int8
        assert flags.shape == (total,)
        assert np.all((flags == 0) | (flags == 1))


class TestHmm:
    """
    Tests for the Hmm C Python interface.
    """

    def test_no_arguments(self):
        with pytest.raises(TypeError):
            _tsls.Hmm()

    @pytest.mark.parametrize("index", [None, 1, "index", {}, tskit.TableCollection(1)])
    def test_index_not_an_index(self, index):
        with pytest.raises(TypeError):
            _tsls.Hmm(index)

    def test_tables_not_an_index(self):
        with pytest.raises(TypeError):
            _tsls.Hmm(tables_dict(example_ts()))

    def test_index_keyword(self):
        hmm = _tsls.Hmm(index=example_index())
        result = hmm.viterbi(haplotype(NODE_HAPLOTYPES[1]), RATE, RATE, 0, NUM_SITES)
        assert list(result[3][: result[0]]) == [1]

    @pytest.mark.parametrize(
        "name", ["num_threads", "sparse", "count_distinct", "sparse_min_sites"]
    )
    def test_unknown_keyword(self, name):
        with pytest.raises(TypeError):
            _tsls.Hmm(example_index(), **{name: 1})

    def test_bad_extended_checks_type(self):
        for bad_value in ["x", None, 1.5, []]:
            with pytest.raises(TypeError):
                _tsls.Hmm(example_index(), extended_checks=bad_value)

    @pytest.mark.parametrize("extended_checks", [0, 1, False, True])
    def test_extended_checks(self, extended_checks):
        # The checks make no difference to the paths
        index = example_index()
        hmm = _tsls.Hmm(index, extended_checks=extended_checks)
        for node, h in NODE_HAPLOTYPES.items():
            path_length, left, right, parent, matched = hmm.viterbi(
                haplotype(h), RATE, RATE, 0, NUM_SITES
            )[:5]
            assert path_length == 1
            assert left[0] == 0
            assert right[0] == 8
            assert parent[0] in SAME_HAPLOTYPE[node]
            assert list(matched) == h

    @pytest.mark.parametrize(("model", "num_nodes"), MODEL_NUM_NODES)
    def test_model(self, model, num_nodes):
        index = isolated_node_index()
        assert list(index.num_tree_nodes) == [NUM_NODES] * NUM_SITES
        hmm = _tsls.Hmm(index, model=model)
        norm = hmm.forward_matrix(*certain_recombination())[0]
        np.testing.assert_allclose(norm, certain_recombination_norm(num_nodes))

    def test_default_model(self):
        index = isolated_node_index()
        norms = [
            hmm.forward_matrix(*certain_recombination())[0]
            for hmm in [_tsls.Hmm(index), _tsls.Hmm(index, model=_tsls.MODEL_ALL_NODES)]
        ]
        np.testing.assert_array_equal(norms[0], norms[1])

    @pytest.mark.parametrize("model", BAD_MODELS)
    def test_bad_model(self, model):
        with pytest.raises(ValueError, match="Bad parameter value"):
            _tsls.Hmm(example_index(), model=model)

    @pytest.mark.parametrize("model", ["all_nodes", None, 1.5, []])
    def test_bad_model_type(self, model):
        with pytest.raises(TypeError):
            _tsls.Hmm(example_index(), model=model)

    def test_bad_model_not_initialised(self):
        hmm = _tsls.Hmm.__new__(_tsls.Hmm)
        with pytest.raises(ValueError, match="Bad parameter value"):
            hmm.__init__(example_index(), model=BAD_MODELS[0])
        with pytest.raises(SystemError, match="not initialised"):
            hmm.viterbi(haplotype(NODE_HAPLOTYPES[1]), RATE, RATE, 0, NUM_SITES)

    def test_keeps_index(self):
        # The Hmm has a reference to its Index
        hmm = _tsls.Hmm(example_index())
        result = hmm.viterbi(haplotype(NODE_HAPLOTYPES[0]), RATE, RATE, 0, NUM_SITES)
        assert list(result[3][: result[0]]) == [0]

    def test_many_hmms_for_an_index(self):
        index = example_index()
        hmms = [_tsls.Hmm(index) for _ in range(5)]
        h = haplotype(NODE_HAPLOTYPES[1])
        del index
        for hmm in hmms:
            result = hmm.viterbi(h, RATE, RATE, 0, NUM_SITES)
            assert list(result[3][: result[0]]) == [1]

    def test_uninitialised(self):
        hmm = _tsls.Hmm.__new__(_tsls.Hmm)
        h = haplotype(NODE_HAPLOTYPES[1])
        with pytest.raises(SystemError, match="not initialised"):
            hmm.viterbi(h, RATE, RATE, 0, NUM_SITES)
        with pytest.raises(SystemError, match="not initialised"):
            hmm.viterbi_matrix(h, RATE, RATE, 0, NUM_SITES)
        with pytest.raises(SystemError, match="not initialised"):
            hmm.forward_matrix(h, RATE, RATE)
        with pytest.raises(SystemError, match="not initialised"):
            hmm.backward_matrix(h, RATE, RATE, np.ones(NUM_SITES))
        for name in STATISTICS:
            with pytest.raises(SystemError, match="not initialised"):
                getattr(hmm, name)

    def test_failed_init(self):
        # The Hmm is not initialised if its arguments are not parsed
        hmm = _tsls.Hmm.__new__(_tsls.Hmm)
        with pytest.raises(TypeError):
            hmm.__init__(None)
        with pytest.raises(SystemError, match="not initialised"):
            _ = hmm.total_memory

    def test_viterbi(self):
        hmm = _tsls.Hmm(example_index())
        result = hmm.viterbi(haplotype(NODE_HAPLOTYPES[1]), RATE, RATE, 0, NUM_SITES)
        assert isinstance(result, tuple)
        assert len(result) == 7
        path_length, left, right, parent, matched, left_min, left_max = result
        assert isinstance(path_length, int)
        assert path_length == 1
        # The arrays have room for a path with an edge for each site
        assert left.dtype == np.float64
        assert left.shape == (NUM_SITES,)
        assert right.dtype == np.float64
        assert right.shape == (NUM_SITES,)
        assert parent.dtype == np.int32
        assert parent.shape == (NUM_SITES,)
        assert matched.dtype == np.int8
        assert matched.shape == (NUM_SITES,)
        assert left_min.dtype == np.float64
        assert left_min.shape == (NUM_SITES,)
        assert left_max.dtype == np.float64
        assert left_max.shape == (NUM_SITES,)
        assert left[0] == 0
        assert right[0] == 8
        assert parent[0] == 1
        assert list(matched) == NODE_HAPLOTYPES[1]
        # The start of the path is where it is
        assert left_min[0] == 0
        assert left_max[0] == 0

    def test_viterbi_recombinant(self):
        # Node 0 at the first site, and node 2, 3 or 5 after it
        # with a mismatch that is much less likely than a recombination
        hmm = _tsls.Hmm(example_index())
        path_length, left, right, parent, matched, left_min, left_max = hmm.viterbi(
            haplotype([1, 0, 1]), np.full(NUM_SITES, 0.1), np.full(NUM_SITES, 1e-6), 0, 3
        )
        assert path_length == 2
        # The path is from right to left
        assert list(left[:2]) == [3, 0]
        assert list(right[:2]) == [8, 3]
        assert parent[0] in SAME_HAPLOTYPE[5]
        assert parent[1] == 0
        assert list(matched) == [1, 0, 1]
        # The breakpoint can't move: the nodes differ at the sites either
        # side of it
        assert list(left_min[:2]) == [3, 0]
        assert list(left_max[:2]) == [3, 0]

    def test_viterbi_matrix(self):
        hmm = _tsls.Hmm(example_index())
        h = haplotype(NODE_HAPLOTYPES[1])
        result = hmm.viterbi_matrix(h, RATE, RATE, 0, NUM_SITES)
        assert isinstance(result, tuple)
        assert len(result) == 8
        expected = hmm.viterbi(h, RATE, RATE, 0, NUM_SITES)
        assert result[0] == expected[0]
        for a, b in zip(result[1:7], expected[1:7]):
            np.testing.assert_array_equal(a[: result[0]], b[: result[0]])
        assert_compressed_matrix(result[7], with_flags=True)
        norm, offsets, nodes, values, flags = result[7]
        assert np.all(norm > 0)
        # The values are normalised so that the largest at a site is 1,
        # which is the value of node 1 at the last site
        for j in range(NUM_SITES):
            assert np.max(values[offsets[j] : offsets[j + 1]]) == 1
        last = slice(offsets[-2], offsets[-1])
        assert nodes[last][np.argmax(values[last])] == 1

    @pytest.mark.parametrize("method", VITERBI_METHODS)
    def test_viterbi_window(self, method):
        hmm = _tsls.Hmm(example_index())
        h = haplotype(NODE_HAPLOTYPES[1])
        result = getattr(hmm, method)(h, RATE, RATE, 1, 2)
        path_length, left, right, parent, matched = result[:5]
        assert path_length == 1
        assert parent[0] == 1
        # The sites that are not matched are missing data
        assert list(matched) == [_tsls.MISSING_DATA, 2, _tsls.MISSING_DATA]
        if method == "viterbi_matrix":
            norm, offsets, nodes, values, flags = result[7]
            assert offsets.shape == (NUM_SITES + 1,)
            # There are only values for the site in the window
            assert list(np.diff(offsets.astype(np.int64)) > 0) == [False, True, False]

    @pytest.mark.parametrize("method", VITERBI_METHODS)
    def test_viterbi_keywords(self, method):
        hmm = _tsls.Hmm(example_index())
        h = haplotype(NODE_HAPLOTYPES[0])
        kwargs = dict(
            haplotype=h,
            recombination=RATE,
            mismatch=RATE,
            start=0,
            end=NUM_SITES,
            prune_threshold=0.5,
        )
        if method == "viterbi":
            kwargs["sparse_min_sites"] = 1
        result = getattr(hmm, method)(**kwargs)
        assert list(result[3][: result[0]]) == [0]
        assert list(result[4]) == NODE_HAPLOTYPES[0]

    @pytest.mark.parametrize("method", ["viterbi", "viterbi_matrix", "sample_path"])
    @pytest.mark.parametrize(
        ("seed", "error"),
        [(-1, OverflowError), (2**64, OverflowError), (1.5, TypeError)],
    )
    def test_bad_seed(self, method, seed, error):
        hmm = _tsls.Hmm(example_index())
        with pytest.raises(error):
            getattr(hmm, method)([0] * NUM_SITES, RATE, RATE, 0, NUM_SITES, seed=seed)

    def test_sample_path_errors_and_reuse(self):
        hmm = _tsls.Hmm(example_index())
        h = haplotype(NODE_HAPLOTYPES[0])
        for seed in [{}, {"seed": None}]:
            with pytest.raises(TypeError, match="seed"):
                hmm.sample_path(h, RATE, RATE, 0, NUM_SITES, **seed)
        for start, end in [(0, 0), (-1, 2), (0, NUM_SITES + 1)]:
            with pytest.raises(ValueError):
                hmm.sample_path(h, RATE, RATE, start, end, seed=0)
        for bad in [-0.1, 1.1, np.nan, np.inf]:
            with pytest.raises(ValueError):
                hmm.sample_path(h, np.full(NUM_SITES, bad), RATE, 0, NUM_SITES, seed=0)
        with pytest.raises(ValueError):
            hmm.sample_path(
                haplotype([100] * NUM_SITES), RATE, RATE, 0, NUM_SITES, seed=1
            )
        args = (h, RATE, RATE, 0, NUM_SITES)
        result = hmm.sample_path(*args, seed=np.uint64(2**64 - 1))
        assert len(result) == 6
        assert result[0] > 0
        assert np.isfinite(result[-1])
        # Another algorithm can reuse the same HMM.
        assert list(hmm.viterbi(*args)[4]) == NODE_HAPLOTYPES[0]

    def test_viterbi_matrix_no_sparse_min_sites(self):
        # Storing the values processes every site in full
        hmm = _tsls.Hmm(example_index())
        h = haplotype(NODE_HAPLOTYPES[0])
        with pytest.raises(TypeError, match="sparse_min_sites"):
            hmm.viterbi_matrix(h, RATE, RATE, 0, NUM_SITES, sparse_min_sites=1)
        with pytest.raises(TypeError):
            hmm.viterbi_matrix(h, RATE, RATE, 0, NUM_SITES, 0.5, 1)
        result = hmm.viterbi(h, RATE, RATE, 0, NUM_SITES, 0.5, 1)
        assert list(result[3][: result[0]]) == [0]

    @pytest.mark.parametrize("sparse_min_sites", [0, -1, -(2**31)])
    def test_viterbi_bad_sparse_min_sites(self, sparse_min_sites):
        hmm = _tsls.Hmm(example_index())
        h = haplotype(NODE_HAPLOTYPES[0])
        with pytest.raises(ValueError, match="Bad parameter value"):
            hmm.viterbi(h, RATE, RATE, 0, NUM_SITES, sparse_min_sites=sparse_min_sites)
        # The Hmm can still be used
        result = hmm.viterbi(h, RATE, RATE, 0, NUM_SITES)
        assert list(result[3][: result[0]]) == [0]

    def test_viterbi_bad_sparse_min_sites_type(self):
        hmm = _tsls.Hmm(example_index())
        h = haplotype(NODE_HAPLOTYPES[0])
        for bad_value in ["x", None, 1.5, []]:
            with pytest.raises(TypeError):
                hmm.viterbi(h, RATE, RATE, 0, NUM_SITES, sparse_min_sites=bad_value)
        with pytest.raises(OverflowError):
            hmm.viterbi(h, RATE, RATE, 0, NUM_SITES, sparse_min_sites=2**31)

    def test_viterbi_sparse_min_sites(self):
        # A tree is numbered, and its sites can then be processed sparsely,
        # if it has at least sparse_min_sites sites. The default is 16,
        # whatever the run before used.
        hmm = _tsls.Hmm(example_index())
        h = haplotype(NODE_HAPLOTYPES[0])
        for sparse_min_sites, sparse in [
            (1, True),
            (None, False),
            (NUM_SITES, True),
            (NUM_SITES + 1, False),
            (1, True),
            (2**31 - 1, False),
        ]:
            kwargs = {}
            if sparse_min_sites is not None:
                kwargs["sparse_min_sites"] = sparse_min_sites
            result = hmm.viterbi(h, RATE, RATE, 0, NUM_SITES, **kwargs)
            assert list(result[3][: result[0]]) == [0]
            assert (hmm.num_sparse_sites > 0) == sparse

    @pytest.mark.parametrize("method", VITERBI_METHODS)
    def test_viterbi_missing_arguments(self, method):
        hmm = _tsls.Hmm(example_index())
        h = haplotype(NODE_HAPLOTYPES[0])
        args = [h, RATE, RATE, 0, NUM_SITES]
        for k in range(len(args)):
            with pytest.raises(TypeError):
                getattr(hmm, method)(*args[:k])

    @pytest.mark.parametrize("method", VITERBI_METHODS)
    def test_viterbi_too_many_arguments(self, method):
        hmm = _tsls.Hmm(example_index())
        h = haplotype(NODE_HAPLOTYPES[0])
        with pytest.raises(TypeError):
            getattr(hmm, method)(h, RATE, RATE, 0, NUM_SITES, 0, 0, 0, 0)
        with pytest.raises(TypeError):
            getattr(hmm, method)(h, RATE, RATE, 0, NUM_SITES, matrix=True)

    @pytest.mark.parametrize("method", VITERBI_METHODS)
    @pytest.mark.parametrize(
        ("start", "end"),
        [(-1, 3), (0, 4), (0, 0), (2, 2), (2, 1), (3, 3), (3, 4), (-2, -1)],
    )
    def test_viterbi_bad_site_range(self, method, start, end):
        hmm = _tsls.Hmm(example_index())
        h = haplotype(NODE_HAPLOTYPES[0])
        with pytest.raises(ValueError, match="site range"):
            getattr(hmm, method)(h, RATE, RATE, start, end)

    @pytest.mark.parametrize("method", VITERBI_METHODS)
    def test_viterbi_bad_site_range_type(self, method):
        hmm = _tsls.Hmm(example_index())
        h = haplotype(NODE_HAPLOTYPES[0])
        for bad_value in [None, "0", 0.5, [0]]:
            with pytest.raises(TypeError):
                getattr(hmm, method)(h, RATE, RATE, bad_value, NUM_SITES)
            with pytest.raises(TypeError):
                getattr(hmm, method)(h, RATE, RATE, 0, bad_value)
        with pytest.raises(OverflowError):
            getattr(hmm, method)(h, RATE, RATE, 0, 2**31)

    @pytest.mark.parametrize("method", VITERBI_METHODS)
    def test_viterbi_bad_prune_threshold(self, method):
        hmm = _tsls.Hmm(example_index())
        h = haplotype(NODE_HAPLOTYPES[0])
        for bad_value in [-0.1, 1.1, np.nan, np.inf, -np.inf]:
            with pytest.raises(ValueError, match="pruning"):
                getattr(hmm, method)(
                    h, RATE, RATE, 0, NUM_SITES, prune_threshold=bad_value
                )
        for bad_value in [None, "0.5", [0.5]]:
            with pytest.raises(TypeError):
                getattr(hmm, method)(
                    h, RATE, RATE, 0, NUM_SITES, prune_threshold=bad_value
                )

    @pytest.mark.parametrize("method", VITERBI_METHODS)
    def test_viterbi_prune_threshold_limits(self, method):
        hmm = _tsls.Hmm(example_index())
        h = haplotype(NODE_HAPLOTYPES[0])
        for value in [0, 1]:
            result = getattr(hmm, method)(
                h, RATE, RATE, 0, NUM_SITES, prune_threshold=value
            )
            assert list(result[3][: result[0]]) == [0]

    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize(
        "name", ["likelihood_threshold", "relative_prune_threshold"]
    )
    def test_no_other_thresholds(self, method, name):
        hmm = _tsls.Hmm(example_index())
        h = haplotype(NODE_HAPLOTYPES[0])
        with pytest.raises(TypeError):
            run_method(hmm, method, h, **{name: 0.5})

    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize("size", [0, 1, NUM_SITES - 1, NUM_SITES + 1])
    def test_haplotype_size(self, method, size):
        hmm = _tsls.Hmm(example_index())
        with pytest.raises(ValueError, match="haplotype"):
            run_method(hmm, method, np.zeros(size, dtype=np.int8))

    @pytest.mark.parametrize("method", METHODS)
    def test_bad_haplotype(self, method):
        hmm = _tsls.Hmm(example_index())
        for bad_value in [
            np.zeros((NUM_SITES, 1), dtype=np.int8),
            ["A", "C", "G"],
            0,
            None,
        ]:
            with pytest.raises(ValueError):
                run_method(hmm, method, bad_value)

    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize("allele", [-2, -128, 2, 127])
    def test_bad_haplotype_allele(self, method, allele):
        # The first site has two alleles
        hmm = _tsls.Hmm(example_index())
        with pytest.raises(ValueError, match="Haplotype allele"):
            run_method(hmm, method, haplotype([allele, 0, 0]))

    @pytest.mark.parametrize("method", METHODS)
    def test_haplotype_allele_out_of_range(self, method):
        hmm = _tsls.Hmm(example_index())
        for bad_value in [128, -129, 2**40]:
            with pytest.raises((ValueError, OverflowError)):
                run_method(hmm, method, [bad_value, 0, 0])

    @pytest.mark.parametrize("method", METHODS)
    def test_missing_data(self, method):
        hmm = _tsls.Hmm(example_index())
        h = haplotype([_tsls.MISSING_DATA] * NUM_SITES)
        result = run_method(hmm, method, h)
        if method in VITERBI_METHODS:
            # Any node matches, and the path gives its haplotype
            path_length, _, _, parent, matched = result[:5]
            assert path_length == 1
            assert list(matched) == ALL_NODE_HAPLOTYPES[parent[0]]

    @pytest.mark.parametrize("method", METHODS)
    def test_haplotype_array_like(self, method):
        hmm = _tsls.Hmm(example_index())
        expected = run_method(hmm, method, haplotype(NODE_HAPLOTYPES[0]))
        spaced = np.zeros(2 * NUM_SITES, dtype=np.int8)
        spaced[::2] = NODE_HAPLOTYPES[0]
        read_only = haplotype(NODE_HAPLOTYPES[0])
        read_only.flags.writeable = False
        for h in [NODE_HAPLOTYPES[0], tuple(NODE_HAPLOTYPES[0]), spaced[::2], read_only]:
            result = run_method(hmm, method, h)
            if method in VITERBI_METHODS:
                assert list(result[3][: result[0]]) == [0]
                assert list(result[4]) == NODE_HAPLOTYPES[0]
            else:
                for a, b in zip(result, expected):
                    np.testing.assert_array_equal(a, b)

    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize("dtype", [np.int16, np.int64, np.uint8, np.float64])
    def test_haplotype_dtype(self, method, dtype):
        # An array must have a type that is cast to int8 without loss
        hmm = _tsls.Hmm(example_index())
        with pytest.raises(TypeError, match="Cannot cast"):
            run_method(hmm, method, np.array(NODE_HAPLOTYPES[0], dtype=dtype))

    @pytest.mark.parametrize("method", METHODS)
    def test_arguments_not_changed(self, method):
        hmm = _tsls.Hmm(example_index())
        h = haplotype(NODE_HAPLOTYPES[0])
        recombination = np.full(NUM_SITES, 0.02)
        mismatch = np.full(NUM_SITES, 0.03)
        run_method(hmm, method, h, recombination, mismatch)
        assert list(h) == NODE_HAPLOTYPES[0]
        assert np.all(recombination == 0.02)
        assert np.all(mismatch == 0.03)

    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize("name", ["recombination", "mismatch"])
    @pytest.mark.parametrize("size", [0, 1, NUM_SITES - 1, NUM_SITES + 1])
    def test_rate_size(self, method, name, size):
        hmm = _tsls.Hmm(example_index())
        h = haplotype(NODE_HAPLOTYPES[0])
        with pytest.raises(ValueError, match=f"Size of {name} array"):
            run_method(hmm, method, h, **{name: np.full(size, 0.01)})

    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize("name", ["recombination", "mismatch"])
    def test_bad_rate(self, method, name):
        hmm = _tsls.Hmm(example_index())
        h = haplotype(NODE_HAPLOTYPES[0])
        # The rates are arrays: a number is not a rate for every site
        for bad_value in [
            0.01,
            np.full((NUM_SITES, 1), 0.01),
            ["a", "b", "c"],
            None,
        ]:
            with pytest.raises(ValueError):
                run_method(hmm, method, h, **{name: bad_value})

    @pytest.mark.parametrize("method", METHODS)
    def test_rate_array_like(self, method):
        hmm = _tsls.Hmm(example_index())
        h = haplotype(NODE_HAPLOTYPES[0])
        expected = run_method(hmm, method, h)
        spaced = np.zeros(2 * NUM_SITES)
        spaced[::2] = RATE
        for rate in [list(RATE), tuple(RATE), RATE.astype(np.float32), spaced[::2]]:
            result = run_method(hmm, method, h, rate, rate)
            if method in VITERBI_METHODS:
                assert list(result[3][: result[0]]) == [0]
            elif not isinstance(rate, np.ndarray) or rate.dtype == np.float64:
                for a, b in zip(result, expected):
                    np.testing.assert_array_equal(a, b)

    @pytest.mark.parametrize("method", ["viterbi", "viterbi_matrix", "forward_matrix"])
    def test_match_impossible(self, method):
        # No node has G at the first site, and there is no mismatch
        hmm = _tsls.Hmm(acgt_index())
        h = haplotype([ACGT.index("G"), 0, 0])
        zero = np.zeros(NUM_SITES)
        with pytest.raises(_tsls.MatchImpossible):
            run_method(hmm, method, h, RATE, zero)
        # The Hmm can be used after the error
        result = run_method(hmm, method, haplotype(ACGT_NODE_HAPLOTYPES[1]), RATE, zero)
        if method in VITERBI_METHODS:
            assert list(result[3][: result[0]]) == [1]

    def test_match_impossible_mismatch(self):
        hmm = _tsls.Hmm(acgt_index())
        h = haplotype([ACGT.index("G"), 0, 0])
        with pytest.raises(
            _tsls.MatchImpossible, match="mismatch probability is 0 or 1"
        ):
            hmm.viterbi(h, RATE, np.zeros(NUM_SITES), 0, NUM_SITES)

    def test_match_impossible_recombination(self):
        # No node is in both trees, and there is no recombination
        ts = disjoint_trees_ts()
        hmm = _tsls.Hmm(_tsls.Index(tables_dict(ts)))
        h = haplotype([1, 1])
        rate = np.full(ts.num_sites, 0.01)
        zero = np.zeros(ts.num_sites)
        with pytest.raises(
            _tsls.MatchImpossible, match="recombination probability is zero"
        ):
            hmm.viterbi(h, zero, rate, 0, ts.num_sites)
        with pytest.raises(_tsls.MatchImpossible, match="Unexpected failure"):
            hmm.forward_matrix(h, zero, rate)
        # Nodes 0 and 3 with recombination
        path_length, left, right, parent = hmm.viterbi(h, rate, rate, 0, 2)[:4]
        assert path_length == 2
        assert list(parent[:2]) == [3, 0]
        # The path changes node at the position of the second site
        assert list(left[:2]) == [7, 0]
        assert list(right[:2]) == [10, 7]

    def test_match_impossible_is_not_a_library_error(self):
        hmm = _tsls.Hmm(acgt_index())
        h = haplotype([ACGT.index("G"), 0, 0])
        with pytest.raises(_tsls.MatchImpossible) as excinfo:
            hmm.viterbi(h, RATE, np.zeros(NUM_SITES), 0, NUM_SITES)
        assert excinfo.type is _tsls.MatchImpossible
        assert not isinstance(excinfo.value, (ValueError, _tsls.LibraryError))

    @pytest.mark.parametrize("method", MATRIX_METHODS)
    def test_matrix(self, method):
        hmm = _tsls.Hmm(example_index())
        h = haplotype(NODE_HAPLOTYPES[1])
        result = run_method(hmm, method, h)
        assert_compressed_matrix(result, with_flags=False)
        norm, offsets, nodes, values = result
        assert np.all(norm > 0)
        for j in range(NUM_SITES):
            site_nodes = nodes[offsets[j] : offsets[j + 1]]
            assert len(set(site_nodes)) == len(site_nodes)

    def test_forward_matrix_values(self):
        # The values of the nodes with their own value at the last site are
        # normalised, and node 1 is the most likely
        hmm = _tsls.Hmm(example_index())
        h = haplotype(NODE_HAPLOTYPES[1])
        norm, offsets, nodes, values = hmm.forward_matrix(h, RATE, RATE)
        last = slice(offsets[-2], offsets[-1])
        assert nodes[last][np.argmax(values[last])] == 1
        assert np.all(values <= 1)

    def test_backward_matrix_normalisation_factor(self):
        # The normalisation factors returned are those given
        hmm = _tsls.Hmm(example_index())
        h = haplotype(NODE_HAPLOTYPES[1])
        forward_norm = hmm.forward_matrix(h, RATE, RATE)[0]
        norm = hmm.backward_matrix(h, RATE, RATE, forward_norm)[0]
        np.testing.assert_array_equal(norm, forward_norm)
        assert norm is not forward_norm
        norm = hmm.backward_matrix(h, RATE, RATE, list(2 * forward_norm))[0]
        np.testing.assert_array_equal(norm, 2 * forward_norm)

    def test_forward_matrix_keywords(self):
        hmm = _tsls.Hmm(example_index())
        h = haplotype(NODE_HAPLOTYPES[1])
        result = hmm.forward_matrix(
            haplotype=h,
            recombination=RATE,
            mismatch=RATE,
        )
        assert_compressed_matrix(result, with_flags=False)

    def test_backward_matrix_keywords(self):
        hmm = _tsls.Hmm(example_index())
        h = haplotype(NODE_HAPLOTYPES[1])
        result = hmm.backward_matrix(
            haplotype=h,
            recombination=RATE,
            mismatch=RATE,
            normalisation_factor=np.ones(NUM_SITES),
        )
        assert_compressed_matrix(result, with_flags=False)

    def test_forward_matrix_missing_arguments(self):
        hmm = _tsls.Hmm(example_index())
        args = [haplotype(NODE_HAPLOTYPES[1]), RATE, RATE]
        for k in range(len(args)):
            with pytest.raises(TypeError):
                hmm.forward_matrix(*args[:k])

    def test_backward_matrix_missing_arguments(self):
        hmm = _tsls.Hmm(example_index())
        args = [haplotype(NODE_HAPLOTYPES[1]), RATE, RATE, np.ones(NUM_SITES)]
        for k in range(len(args)):
            with pytest.raises(TypeError):
                hmm.backward_matrix(*args[:k])

    @pytest.mark.parametrize("method", MATRIX_METHODS)
    def test_matrix_unknown_arguments(self, method):
        # The matrices are for all the sites, and the options of Viterbi
        # are not arguments
        hmm = _tsls.Hmm(example_index())
        h = haplotype(NODE_HAPLOTYPES[1])
        with pytest.raises(TypeError):
            run_method(hmm, method, h, start=0)
        with pytest.raises(TypeError):
            run_method(hmm, method, h, end=NUM_SITES)
        with pytest.raises(TypeError):
            run_method(hmm, method, h, prune_threshold=0.5)
        with pytest.raises(TypeError):
            run_method(hmm, method, h, sparse_min_sites=1)

    @pytest.mark.parametrize("method", MATRIX_METHODS)
    def test_matrix_too_many_arguments(self, method):
        hmm = _tsls.Hmm(example_index())
        h = haplotype(NODE_HAPLOTYPES[1])
        args = [h, RATE, RATE]
        if method == "backward_matrix":
            args.append(np.ones(NUM_SITES))
        with pytest.raises(TypeError):
            getattr(hmm, method)(*args, 0.5)

    @pytest.mark.parametrize("size", [0, 1, NUM_SITES - 1, NUM_SITES + 1])
    def test_backward_matrix_normalisation_factor_size(self, size):
        hmm = _tsls.Hmm(example_index())
        h = haplotype(NODE_HAPLOTYPES[1])
        with pytest.raises(ValueError, match="normalisation_factor must have length"):
            hmm.backward_matrix(h, RATE, RATE, np.ones(size))

    def test_backward_matrix_bad_normalisation_factor(self):
        hmm = _tsls.Hmm(example_index())
        h = haplotype(NODE_HAPLOTYPES[1])
        for bad_value in [1.0, np.ones((NUM_SITES, 1)), ["a", "b", "c"], None]:
            with pytest.raises(ValueError):
                hmm.backward_matrix(h, RATE, RATE, bad_value)

    @pytest.mark.parametrize("value", [0, -1, np.nan, -np.inf])
    def test_backward_matrix_normalisation_factor_not_positive(self, value):
        hmm = _tsls.Hmm(example_index())
        h = haplotype(NODE_HAPLOTYPES[1])
        for site in range(NUM_SITES):
            norm = np.ones(NUM_SITES)
            norm[site] = value
            with pytest.raises(ValueError, match="normalisation factors must be > 0"):
                hmm.backward_matrix(h, RATE, RATE, norm)

    def test_statistics(self):
        hmm = _tsls.Hmm(example_index())
        hmm.viterbi(haplotype(NODE_HAPLOTYPES[1]), RATE, RATE, 0, NUM_SITES)
        for name in [
            "mean_traceback_size",
            "mean_num_values",
            "mean_num_updated",
            "mean_delta_size",
        ]:
            value = getattr(hmm, name)
            assert isinstance(value, float), name
            assert 0 < value <= NUM_NODES, name
        for name in ["max_num_values", "num_sparse_sites", "total_memory"]:
            assert isinstance(getattr(hmm, name), int), name
        assert hmm.mean_num_values <= hmm.max_num_values <= NUM_NODES
        assert 0 <= hmm.num_sparse_sites <= NUM_SITES
        assert hmm.total_memory > 0

    @pytest.mark.parametrize("name", STATISTICS)
    def test_statistics_read_only(self, name):
        hmm = _tsls.Hmm(example_index())
        with pytest.raises(AttributeError):
            setattr(hmm, name, 0)
        with pytest.raises(AttributeError):
            delattr(hmm, name)


class TestSweep:
    """
    Tests for the Sweep C Python interface.
    """

    def test_no_arguments(self):
        with pytest.raises(TypeError):
            _tsls.Sweep()

    @pytest.mark.parametrize("index", [None, 1, "index", {}, tskit.TableCollection(1)])
    def test_index_not_an_index(self, index):
        with pytest.raises(TypeError):
            _tsls.Sweep(index)

    def test_tables_not_an_index(self):
        with pytest.raises(TypeError):
            _tsls.Sweep(tables_dict(example_ts()))

    @pytest.mark.parametrize("name", ["extended_checks", "num_threads"])
    def test_unknown_keyword(self, name):
        with pytest.raises(TypeError):
            _tsls.Sweep(example_index(), **{name: 1})

    def test_index_keyword(self):
        sweep = _tsls.Sweep(index=example_index())
        probabilities, _ = sweep.allele_probabilities(
            haplotype(NODE_HAPLOTYPES[1]), RATE, RATE
        )
        assert list(np.argmax(probabilities, axis=1)) == NODE_HAPLOTYPES[1]

    @pytest.mark.parametrize(("model", "num_nodes"), MODEL_NUM_NODES)
    def test_model(self, model, num_nodes):
        sweep = _tsls.Sweep(isolated_node_index(), model=model)
        norm = sweep.allele_probabilities(*certain_recombination())[1]
        np.testing.assert_allclose(norm, certain_recombination_norm(num_nodes))

    def test_default_model(self):
        index = isolated_node_index()
        norms = [
            sweep.allele_probabilities(*certain_recombination())[1]
            for sweep in [
                _tsls.Sweep(index),
                _tsls.Sweep(index, model=_tsls.MODEL_ALL_NODES),
            ]
        ]
        np.testing.assert_array_equal(norms[0], norms[1])

    @pytest.mark.parametrize("model", BAD_MODELS)
    def test_bad_model(self, model):
        with pytest.raises(ValueError, match="Bad parameter value"):
            _tsls.Sweep(example_index(), model=model)

    @pytest.mark.parametrize("model", ["all_nodes", None, 1.5, []])
    def test_bad_model_type(self, model):
        with pytest.raises(TypeError):
            _tsls.Sweep(example_index(), model=model)

    def test_bad_model_not_initialised(self):
        sweep = _tsls.Sweep.__new__(_tsls.Sweep)
        with pytest.raises(ValueError, match="Bad parameter value"):
            sweep.__init__(example_index(), model=BAD_MODELS[0])
        with pytest.raises(SystemError, match="not initialised"):
            sweep.allele_probabilities(haplotype(NODE_HAPLOTYPES[1]), RATE, RATE)

    def test_many_sweeps_for_an_index(self):
        # A Sweep has a reference to its Index
        index = example_index()
        sweeps = [_tsls.Sweep(index) for _ in range(5)]
        h = haplotype(NODE_HAPLOTYPES[1])
        del index
        expected = sweeps[0].allele_probabilities(h, RATE, RATE)
        for sweep in sweeps:
            for a, b in zip(sweep.allele_probabilities(h, RATE, RATE), expected):
                np.testing.assert_array_equal(a, b)

    def test_uninitialised(self):
        sweep = _tsls.Sweep.__new__(_tsls.Sweep)
        with pytest.raises(SystemError, match="not initialised"):
            sweep.allele_probabilities(haplotype(NODE_HAPLOTYPES[1]), RATE, RATE)

    def test_failed_init(self):
        # The Sweep is not initialised if its arguments are not parsed
        sweep = _tsls.Sweep.__new__(_tsls.Sweep)
        with pytest.raises(TypeError):
            sweep.__init__(None)
        with pytest.raises(SystemError, match="not initialised"):
            sweep.allele_probabilities(haplotype(NODE_HAPLOTYPES[1]), RATE, RATE)

    def test_allele_probabilities(self):
        index = example_index()
        sweep = _tsls.Sweep(index)
        h = haplotype(NODE_HAPLOTYPES[1])
        result = sweep.allele_probabilities(h, RATE, RATE)
        assert isinstance(result, tuple)
        assert len(result) == 2
        probabilities, norm = result
        # A column for each allele of the site with the most alleles
        assert probabilities.dtype == np.float64
        assert probabilities.shape == (NUM_SITES, 3)
        assert np.all(probabilities[[0, 2], 2] == 0)
        np.testing.assert_allclose(np.sum(probabilities, axis=1), 1)
        # Node 1 is the most likely, so its alleles are
        assert list(np.argmax(probabilities, axis=1)) == NODE_HAPLOTYPES[1]
        assert norm.dtype == np.float64
        assert norm.shape == (NUM_SITES,)
        # The normalisation factors of the forward algorithm
        forward_norm = _tsls.Hmm(index).forward_matrix(h, RATE, RATE)[0]
        np.testing.assert_allclose(norm, forward_norm)

    def test_no_data(self):
        # Every node is in the tree, so with no alleles they are equally
        # likely, and the probability of an allele is the fraction of the
        # nodes that have it
        sweep = _tsls.Sweep(example_index())
        h = haplotype([_tsls.MISSING_DATA] * NUM_SITES)
        probabilities, norm = sweep.allele_probabilities(h, RATE, RATE)
        states = np.array(ALL_NODE_HAPLOTYPES)
        for allele in range(3):
            np.testing.assert_allclose(
                probabilities[:, allele], np.mean(states == allele, axis=0), atol=1e-12
            )
        # The sites have 2, 3 and 2 alleles
        np.testing.assert_allclose(norm, 1 - np.array([1, 2, 1]) * RATE)

    def test_all_alleles(self):
        sweep = _tsls.Sweep(acgt_index())
        h = haplotype(ACGT_NODE_HAPLOTYPES[0])
        probabilities, _ = sweep.allele_probabilities(h, RATE, RATE)
        assert probabilities.shape == (NUM_SITES, len(ACGT))
        assert list(np.argmax(probabilities, axis=1)) == ACGT_NODE_HAPLOTYPES[0]

    def test_keywords(self):
        sweep = _tsls.Sweep(example_index())
        h = haplotype(NODE_HAPLOTYPES[1])
        expected = sweep.allele_probabilities(h, RATE, RATE)
        result = sweep.allele_probabilities(
            haplotype=h, recombination=RATE, mismatch=RATE
        )
        for a, b in zip(result, expected):
            np.testing.assert_array_equal(a, b)

    def test_arguments(self):
        sweep = _tsls.Sweep(example_index())
        args = [haplotype(NODE_HAPLOTYPES[1]), RATE, RATE]
        for k in range(len(args)):
            with pytest.raises(TypeError):
                sweep.allele_probabilities(*args[:k])
        with pytest.raises(TypeError):
            sweep.allele_probabilities(*args, np.ones(NUM_SITES))
        # The sites are not a window, and there is no pruning
        for name in ["start", "end", "prune_threshold", "normalisation_factor"]:
            with pytest.raises(TypeError):
                sweep.allele_probabilities(*args, **{name: 0})

    def test_repeated_runs(self):
        # A run leaves nothing for the runs after it but its memory
        index = example_index()
        sweep = _tsls.Sweep(index)
        for _ in range(2):
            for h in NODE_HAPLOTYPES.values():
                result = sweep.allele_probabilities(haplotype(h), RATE, RATE)
                expected = _tsls.Sweep(index).allele_probabilities(
                    haplotype(h), RATE, RATE
                )
                for a, b in zip(result, expected):
                    np.testing.assert_array_equal(a, b)

    @pytest.mark.parametrize("size", [0, 1, NUM_SITES - 1, NUM_SITES + 1])
    def test_haplotype_size(self, size):
        sweep = _tsls.Sweep(example_index())
        with pytest.raises(ValueError, match="haplotype"):
            sweep.allele_probabilities(np.zeros(size, dtype=np.int8), RATE, RATE)

    def test_bad_haplotype(self):
        sweep = _tsls.Sweep(example_index())
        for bad_value in [
            np.zeros((NUM_SITES, 1), dtype=np.int8),
            ["A", "C", "G"],
            0,
            None,
        ]:
            with pytest.raises(ValueError):
                sweep.allele_probabilities(bad_value, RATE, RATE)
        with pytest.raises(TypeError, match="Cannot cast"):
            sweep.allele_probabilities(np.zeros(NUM_SITES, dtype=np.int64), RATE, RATE)

    @pytest.mark.parametrize("allele", [-2, -128, 2, 127])
    def test_bad_haplotype_allele(self, allele):
        # The first site has two alleles
        sweep = _tsls.Sweep(example_index())
        with pytest.raises(ValueError, match="Haplotype allele"):
            sweep.allele_probabilities(haplotype([allele, 0, 0]), RATE, RATE)
        # The Sweep can be used after the error
        sweep.allele_probabilities(haplotype([0, 0, 0]), RATE, RATE)

    @pytest.mark.parametrize("name", ["recombination", "mismatch"])
    @pytest.mark.parametrize("size", [0, 1, NUM_SITES - 1, NUM_SITES + 1])
    def test_rate_size(self, name, size):
        sweep = _tsls.Sweep(example_index())
        rates = {"recombination": RATE, "mismatch": RATE}
        rates[name] = np.full(size, 0.01)
        with pytest.raises(ValueError, match=f"Size of {name} array"):
            sweep.allele_probabilities(haplotype(NODE_HAPLOTYPES[0]), **rates)

    @pytest.mark.parametrize("name", ["recombination", "mismatch"])
    def test_bad_rate(self, name):
        sweep = _tsls.Sweep(example_index())
        # The rates are arrays: a number is not a rate for every site
        for bad_value in [0.01, np.full((NUM_SITES, 1), 0.01), ["a", "b", "c"], None]:
            rates = {"recombination": RATE, "mismatch": RATE}
            rates[name] = bad_value
            with pytest.raises(ValueError):
                sweep.allele_probabilities(haplotype(NODE_HAPLOTYPES[0]), **rates)

    def test_array_like(self):
        sweep = _tsls.Sweep(example_index())
        expected = sweep.allele_probabilities(haplotype(NODE_HAPLOTYPES[0]), RATE, RATE)
        spaced = np.zeros(2 * NUM_SITES, dtype=np.int8)
        spaced[::2] = NODE_HAPLOTYPES[0]
        read_only = haplotype(NODE_HAPLOTYPES[0])
        read_only.flags.writeable = False
        spaced_rate = np.zeros(2 * NUM_SITES)
        spaced_rate[::2] = RATE
        haplotypes = [NODE_HAPLOTYPES[0], tuple(NODE_HAPLOTYPES[0]), spaced[::2]]
        haplotypes.append(read_only)
        for h in haplotypes:
            for rate in [RATE, list(RATE), tuple(RATE), spaced_rate[::2]]:
                result = sweep.allele_probabilities(h, rate, rate)
                for a, b in zip(result, expected):
                    np.testing.assert_array_equal(a, b)

    def test_arguments_not_changed(self):
        sweep = _tsls.Sweep(example_index())
        h = haplotype(NODE_HAPLOTYPES[0])
        recombination = np.full(NUM_SITES, 0.02)
        mismatch = np.full(NUM_SITES, 0.03)
        sweep.allele_probabilities(h, recombination, mismatch)
        assert list(h) == NODE_HAPLOTYPES[0]
        assert np.all(recombination == 0.02)
        assert np.all(mismatch == 0.03)

    def test_match_impossible(self):
        # No node has G at the first site, and there is no mismatch
        sweep = _tsls.Sweep(acgt_index())
        h = haplotype([ACGT.index("G"), 0, 0])
        zero = np.zeros(NUM_SITES)
        with pytest.raises(_tsls.MatchImpossible) as excinfo:
            sweep.allele_probabilities(h, RATE, zero)
        assert not isinstance(excinfo.value, (ValueError, _tsls.LibraryError))
        # The Sweep can be used after the error
        h = haplotype(ACGT_NODE_HAPLOTYPES[1])
        probabilities, _ = sweep.allele_probabilities(h, RATE, zero)
        assert list(np.argmax(probabilities, axis=1)) == ACGT_NODE_HAPLOTYPES[1]


class TestModule:
    """
    Tests for the contents of the module.
    """

    def test_contents(self):
        names = {name for name in dir(_tsls) if not name.startswith("__")}
        assert names == {
            "Hmm",
            "Index",
            "LibraryError",
            "MISSING_DATA",
            "MODEL_ALL_NODES",
            "MODEL_CONSERVING",
            "MODEL_TREE_NODES",
            "MatchImpossible",
            "Sweep",
        }

    def test_missing_data(self):
        assert isinstance(_tsls.MISSING_DATA, int)
        assert _tsls.MISSING_DATA == -1

    def test_models(self):
        assert isinstance(_tsls.MODEL_ALL_NODES, int)
        assert _tsls.MODEL_ALL_NODES == 0
        assert _tsls.MODEL_TREE_NODES == 1
        assert _tsls.MODEL_CONSERVING == 2

    @pytest.mark.parametrize("name", ["LibraryError", "MatchImpossible"])
    def test_exceptions(self, name):
        error = getattr(_tsls, name)
        assert issubclass(error, Exception)
        assert error.__bases__ == (Exception,)
        assert error.__module__ == "tsls"
        assert error.__name__ == name
        with pytest.raises(error, match="message"):
            raise error("message")

    def test_exceptions_are_distinct(self):
        assert not issubclass(_tsls.MatchImpossible, _tsls.LibraryError)
        assert not issubclass(_tsls.LibraryError, _tsls.MatchImpossible)

    @pytest.mark.parametrize("name", ["Index", "Hmm", "Sweep"])
    def test_types(self, name):
        cls = getattr(_tsls, name)
        assert isinstance(cls, type)
        assert cls.__module__ == "_tsls"
        assert cls.__name__ == name

    def test_subclasses(self):
        # tsls.Index, tsls.Hmm and tsls.Sweep are subclasses, with their own
        # attributes
        class Index(_tsls.Index):
            def __init__(self, ts):
                self.ts = ts
                super().__init__(tables_dict(ts))

        class Hmm(_tsls.Hmm):
            def __init__(self, index):
                self.index = index
                super().__init__(index)

        class Sweep(_tsls.Sweep):
            def __init__(self, index):
                self.index = index
                super().__init__(index)

        ts = example_ts()
        index = Index(ts)
        assert index.ts is ts
        assert len(index.num_alleles) == NUM_SITES
        hmm = Hmm(index)
        assert hmm.index is index
        result = hmm.viterbi(haplotype(NODE_HAPLOTYPES[1]), RATE, RATE, 0, NUM_SITES)
        assert list(result[3][: result[0]]) == [1]
        sweep = Sweep(index)
        assert sweep.index is index
        probabilities, _ = sweep.allele_probabilities(
            haplotype(NODE_HAPLOTYPES[1]), RATE, RATE
        )
        assert list(np.argmax(probabilities, axis=1)) == NODE_HAPLOTYPES[1]
