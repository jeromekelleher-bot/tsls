"""
Tests for tsls.MatchingManager, which runs matches in worker threads with
an Hmm for each worker.
"""

import sys
import threading

import msprime
import numpy as np
import pytest
from test_matching import (
    ALLELES,
    EXAMPLES,
    assert_matches_equal,
    queries,
    rate_parameters,
    single_tree_ts,
    two_tree_ts,
)

import dense
import tsls

NUM_THREADS = [0, 1, 4]

# Long enough for a thread to be scheduled, however busy the machine is.
TIMEOUT = 60


def viterbi_work(ts, repeats=4):
    """
    Return a list of (key, haplotype, recombination, mismatch, thresholds)
    items of work, with different parameters for consecutive items.
    """
    A, present, _ = dense.node_states(ts, ALLELES)
    H = queries(ts, A, present) * repeats
    parameters = rate_parameters(ts.num_sites)
    work = []
    for j, h in enumerate(H):
        rho, mu, thresholds = parameters[j % len(parameters)]
        work.append((j, h, rho, mu, thresholds))
    return work


def repeated(work, repeats):
    """
    Return the items of work the specified number of times, with new keys.
    """
    return [(j, *item[1:]) for j, item in enumerate(work * repeats)]


def run_viterbi(hmm, item):
    key, h, rho, mu, thresholds = item
    return key, hmm.viterbi(h, rho, mu, **thresholds)


def run_all(manager, function, work):
    """
    Return the results of the manager for the work, which are (key, value)
    tuples, as a list of the values in the order of the work.
    """
    results = dict(manager.run(function, work))
    assert list(sorted(results)) == [item[0] for item in work]
    return [results[item[0]] for item in work]


def worker_threads():
    return [
        thread
        for thread in threading.enumerate()
        if thread.name.startswith("tsls-match")
    ]


@pytest.mark.parametrize("num_threads", NUM_THREADS)
class TestResults:
    @pytest.mark.parametrize("name", list(EXAMPLES))
    def test_viterbi(self, name, num_threads):
        ts = EXAMPLES[name]()
        index = tsls.Index(ts, alleles=ALLELES)
        work = viterbi_work(ts)
        manager = tsls.MatchingManager(index, num_threads=num_threads)
        matches = run_all(manager, run_viterbi, work)
        for item, match in zip(work, matches):
            _, expected = run_viterbi(tsls.Hmm(index), item)
            assert_matches_equal(match, expected)
            assert match.mean_traceback_size == expected.mean_traceback_size

    def test_forward_backward(self, num_threads):
        ts = two_tree_ts()
        index = tsls.Index(ts, alleles=ALLELES)
        work = viterbi_work(ts)

        def run_match(hmm, item):
            key, h, rho, mu, _ = item
            fm = hmm.forward_matrix(h, rho, mu)
            bm = hmm.backward_matrix(h, rho, mu, fm.normalisation_factor)
            return key, (fm, bm)

        manager = tsls.MatchingManager(index, num_threads=num_threads)
        results = run_all(manager, run_match, work)
        for item, matrices in zip(work, results):
            _, expected = run_match(tsls.Hmm(index), item)
            for x, y in zip(matrices, expected):
                for attr in ["normalisation_factor", "offsets", "nodes", "values"]:
                    np.testing.assert_array_equal(getattr(x, attr), getattr(y, attr))

    def test_alleles(self, num_threads):
        # The manager makes the tsls.Index from a tskit tree sequence
        # and the alleles, as tsls.Hmm does.
        ts = two_tree_ts()
        work = viterbi_work(ts)
        manager = tsls.MatchingManager(ts, alleles=ALLELES, num_threads=num_threads)
        assert manager.ts is ts
        assert isinstance(manager.index, tsls.Index)
        assert manager.index.alleles is ALLELES
        matches = run_all(manager, run_viterbi, work)
        hmm = tsls.Hmm(ts, alleles=ALLELES)
        for item, match in zip(work, matches):
            assert_matches_equal(match, run_viterbi(hmm, item)[1])

    def test_function_returns_none(self, num_threads):
        ts = single_tree_ts()
        manager = tsls.MatchingManager(ts, num_threads=num_threads)
        assert list(manager.run(lambda hmm, item: None, range(10))) == [None] * 10


class TestHmms:
    @pytest.mark.parametrize("num_threads", NUM_THREADS)
    def test_hmm_for_each_worker(self, num_threads):
        ts = two_tree_ts()
        index = tsls.Index(ts, alleles=ALLELES)
        work = viterbi_work(ts)
        num_workers = max(num_threads, 1)
        # The first matches wait until every worker is running one, so that
        # every worker is used.
        barrier = threading.Barrier(num_workers)

        def run_match(hmm, item):
            if item[0] < num_workers:
                barrier.wait(TIMEOUT)
            assert isinstance(hmm, tsls.Hmm)
            assert hmm.index is index
            return item[0], hmm

        manager = tsls.MatchingManager(index, num_threads=num_threads)
        assert manager.num_threads == num_threads
        assert manager.total_memory == 0
        hmms = run_all(manager, run_match, work)
        used = {id(hmm): hmm for hmm in hmms}
        assert len(used) == num_workers
        assert manager.total_memory == sum(hmm.total_memory for hmm in used.values())
        assert manager.total_memory > 0

        # The Hmms are kept for the next run.
        barrier.reset()
        hmms = run_all(manager, run_match, work)
        assert {id(hmm) for hmm in hmms} == set(used)

    @pytest.mark.parametrize("num_threads", NUM_THREADS)
    def test_threads(self, num_threads):
        ts = two_tree_ts()
        manager = tsls.MatchingManager(ts, num_threads=num_threads)
        threads = set(
            manager.run(lambda hmm, item: threading.current_thread(), range(20))
        )
        if num_threads == 0:
            assert threads == {threading.current_thread()}
        else:
            assert 1 <= len(threads) <= num_threads
            assert threading.current_thread() not in threads
        assert worker_threads() == []

    @pytest.mark.parametrize("num_threads", NUM_THREADS)
    def test_match_impossible(self, num_threads):
        # A run that fails leaves the Hmm ready for the next match.
        ts = single_tree_ts()
        index = tsls.Index(ts, alleles=ALLELES)
        impossible = np.full(ts.num_sites, 4, dtype=np.int8)
        work = viterbi_work(ts)

        def run_match(hmm, item):
            with pytest.raises(tsls.MatchImpossible):
                hmm.viterbi(impossible, 0, 0)
            return run_viterbi(hmm, item)

        manager = tsls.MatchingManager(index, num_threads=num_threads)
        matches = run_all(manager, run_match, work)
        hmm = tsls.Hmm(index)
        for item, match in zip(work, matches):
            assert_matches_equal(match, run_viterbi(hmm, item)[1])


@pytest.mark.parametrize("num_threads", NUM_THREADS)
class TestRun:
    def check_works(self, manager):
        """
        Check that the manager runs matches, and has no threads left from
        the runs before.
        """
        assert worker_threads() == []
        work = viterbi_work(manager.ts)
        matches = run_all(manager, run_viterbi, work)
        hmm = tsls.Hmm(manager.index)
        for item, match in zip(work, matches):
            assert_matches_equal(match, run_viterbi(hmm, item)[1])
        assert worker_threads() == []

    def manager(self, num_threads):
        return tsls.MatchingManager(
            two_tree_ts(), alleles=ALLELES, num_threads=num_threads
        )

    def test_empty_work(self, num_threads):
        manager = self.manager(num_threads)
        assert list(manager.run(run_viterbi, [])) == []
        assert manager.total_memory == 0
        self.check_works(manager)

    def test_work_is_consumed_lazily(self, num_threads):
        manager = self.manager(num_threads)
        num_taken = 0

        def work():
            nonlocal num_taken
            for item in viterbi_work(manager.ts, repeats=1000):
                num_taken += 1
                yield item

        results = manager.run(run_viterbi, work())
        assert num_taken == 0
        next(results)
        if num_threads == 0:
            assert num_taken == 1
        results.close()
        # The workers stop after the match they are running.
        assert 1 <= num_taken < len(viterbi_work(manager.ts, repeats=1000))
        self.check_works(manager)

    def test_function_exception(self, num_threads):
        manager = self.manager(num_threads)
        work = viterbi_work(manager.ts, repeats=1000)
        num_run = 0

        def run_match(hmm, item):
            nonlocal num_run
            num_run += 1
            if item[0] == 5:
                raise KeyError("item 5")
            return run_viterbi(hmm, item)

        results = []
        with pytest.raises(KeyError, match="item 5"):
            for result in manager.run(run_match, work):
                results.append(result)
        # The matches before the exception are returned, and the workers
        # stop after the match they are running.
        assert len(results) <= num_run < len(work)
        if num_threads == 0:
            assert [key for key, _ in results] == [0, 1, 2, 3, 4]
        self.check_works(manager)

    def test_work_exception(self, num_threads):
        manager = self.manager(num_threads)

        def work():
            yield from viterbi_work(manager.ts)[:3]
            raise KeyError("no more work")

        results = []
        with pytest.raises(KeyError, match="no more work"):
            for result in manager.run(run_viterbi, work()):
                results.append(result)
        assert len(results) <= 3
        if num_threads == 0:
            assert [key for key, _ in results] == [0, 1, 2]
        self.check_works(manager)

    def test_work_not_iterable(self, num_threads):
        manager = self.manager(num_threads)
        with pytest.raises(TypeError, match="iterable"):
            list(manager.run(run_viterbi, None))
        self.check_works(manager)

    def test_close_before_start(self, num_threads):
        manager = self.manager(num_threads)
        results = manager.run(run_viterbi, viterbi_work(manager.ts))
        results.close()
        assert manager.total_memory == 0
        self.check_works(manager)

    def test_concurrent_runs(self, num_threads):
        manager = self.manager(num_threads)
        work = viterbi_work(manager.ts)
        results = manager.run(run_viterbi, work)
        first = next(results)
        other = manager.run(run_viterbi, work)
        with pytest.raises(RuntimeError, match="already in progress"):
            next(other)
        # The first run is not affected.
        rest = list(results)
        assert sorted(key for key, _ in [first, *rest]) == [item[0] for item in work]
        self.check_works(manager)


@pytest.fixture(scope="module")
def large_example():
    """
    A tree sequence and work for which the traceback of each match takes
    more than the block of memory that an Hmm starts with. Returns the
    (tree_sequence, work, expected, baseline, grown) tuple, where expected
    is the list of matches, and baseline and grown are the total_memory of
    an Hmm before and after the matches.
    """
    ts = msprime.sim_ancestry(
        250,
        sequence_length=1e7,
        recombination_rate=1e-8,
        population_size=10_000,
        random_seed=1,
    )
    ts = msprime.sim_mutations(ts, rate=1e-8, random_seed=1)
    index = tsls.Index(ts)
    rng = np.random.default_rng(1)
    work = []
    for j in range(4):
        h = rng.integers(0, 2, size=ts.num_sites).astype(np.int8)
        work.append((j, h, 1e-2, 1e-2, {}))
    hmm = tsls.Hmm(index)
    baseline = hmm.total_memory
    expected = []
    for item in work:
        expected.append(run_viterbi(hmm, item)[1])
        hmm._release_memory()
    expected.append(run_viterbi(hmm, work[-1])[1])
    assert_matches_equal(expected.pop(), expected[-1])
    grown = hmm.total_memory
    assert grown > baseline
    return index, work, expected, baseline, grown


def check_matches(matches, expected):
    for match, expected_match in zip(matches, expected, strict=True):
        assert_matches_equal(match, expected_match)


@pytest.mark.skipif(
    sys.platform == "win32", reason="Hmm.total_memory is not available on Windows"
)
class TestMemoryLimit:
    def test_release_memory(self, large_example):
        index, work, expected, baseline, grown = large_example
        hmm = tsls.Hmm(index)
        hmm._release_memory()
        assert hmm.total_memory == baseline
        for _ in range(2):
            check_matches([run_viterbi(hmm, work[0])[1]], expected[:1])
            assert hmm.total_memory == grown
            hmm._release_memory()
            assert hmm.total_memory == baseline
            assert hmm.mean_traceback_size == expected[0].mean_traceback_size

    @pytest.mark.parametrize("memory_limit", [None, 2**40])
    def test_memory_is_kept_under_limit(self, large_example, memory_limit):
        index, work, expected, _, grown = large_example
        manager = tsls.MatchingManager(index, memory_limit=memory_limit)
        assert manager.memory_limit == memory_limit
        for _ in range(2):
            check_matches(run_all(manager, run_viterbi, work), expected)
            assert manager.total_memory == grown

    @pytest.mark.parametrize("memory_limit", [0, 1, 4 * 2**20])
    def test_memory_is_released_over_limit(self, large_example, memory_limit):
        index, work, expected, baseline, grown = large_example
        assert memory_limit < grown
        manager = tsls.MatchingManager(index, memory_limit=memory_limit)
        memory = []

        def run_match(hmm, item):
            # The memory was released before the match
            memory.append(hmm.total_memory)
            return run_viterbi(hmm, item)

        check_matches(run_all(manager, run_match, work), expected)
        assert memory == [baseline] * len(work)
        assert manager.total_memory == baseline

    def test_limit_set_between_runs(self, large_example):
        # Memory kept by a run is released by the next match that starts
        # over the limit.
        index, work, expected, baseline, grown = large_example
        manager = tsls.MatchingManager(index, memory_limit=2**40)
        check_matches(run_all(manager, run_viterbi, work), expected)
        assert manager.total_memory == grown
        manager.memory_limit = 0
        memory = list(manager.run(lambda hmm, item: hmm.total_memory, range(3)))
        assert memory == [baseline] * 3

    @pytest.mark.parametrize("memory_limit", [0, 1])
    def test_tiny_limit_runs_one_match_at_a_time(self, large_example, memory_limit):
        index, work, expected, baseline, _ = large_example
        num_threads = 4
        lock = threading.Lock()
        num_running = 0
        max_running = 0

        def run_match(hmm, item):
            nonlocal num_running, max_running
            with lock:
                num_running += 1
                max_running = max(max_running, num_running)
            try:
                return run_viterbi(hmm, item)
            finally:
                with lock:
                    num_running -= 1

        manager = tsls.MatchingManager(
            index, num_threads=num_threads, memory_limit=memory_limit
        )
        matches = run_all(manager, run_match, repeated(work, 3))
        check_matches(matches, expected * 3)
        assert max_running == 1
        hmms = [hmm for hmm in manager._hmms if hmm is not None]
        assert 1 <= len(hmms) <= num_threads
        assert manager.total_memory == baseline * len(hmms)

    @pytest.mark.parametrize("blocks", [1.5, 2.5, 6])
    def test_threads_end_within_limit(self, large_example, blocks):
        # After a run, the Hmms hold no more than the limit when it is
        # enough for the first block of each of them.
        index, work, expected, baseline, grown = large_example
        num_threads = 4
        memory_limit = int(blocks * grown)
        assert memory_limit > num_threads * baseline
        manager = tsls.MatchingManager(
            index, num_threads=num_threads, memory_limit=memory_limit
        )
        for _ in range(2):
            matches = run_all(manager, run_viterbi, repeated(work, 3))
            check_matches(matches, expected * 3)
            assert manager.total_memory <= memory_limit

    def test_exception_with_limit(self, large_example):
        # Workers waiting for memory stop when another raises an exception.
        index, work, expected, _, _ = large_example
        manager = tsls.MatchingManager(index, num_threads=4, memory_limit=0)

        def run_match(hmm, item):
            if item[0] == 3:
                raise KeyError("item 3")
            return run_viterbi(hmm, item)

        with pytest.raises(KeyError, match="item 3"):
            list(manager.run(run_match, repeated(work, 3)))
        assert worker_threads() == []
        assert manager._num_running == 0
        check_matches(run_all(manager, run_viterbi, work), expected)


class TestBadArguments:
    def test_num_threads(self):
        with pytest.raises(ValueError, match="num_threads"):
            tsls.MatchingManager(two_tree_ts(), num_threads=-1)

    def test_memory_limit(self):
        with pytest.raises(ValueError, match="memory_limit"):
            tsls.MatchingManager(two_tree_ts(), memory_limit=-1)

    def test_alleles_with_index(self):
        index = tsls.Index(two_tree_ts(), alleles=ALLELES)
        with pytest.raises(ValueError, match="alleles"):
            tsls.MatchingManager(index, alleles=ALLELES)

    def test_keyword_only(self):
        with pytest.raises(TypeError):
            tsls.MatchingManager(two_tree_ts(), ALLELES)
