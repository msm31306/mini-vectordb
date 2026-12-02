import threading

import numpy as np
import pytest

from minivectordb import HNSWIndex


def clustered(n, d, seed=0, centers=50):
    """Gaussian blobs: closer to real embeddings than uniform noise."""
    rng = np.random.default_rng(seed)
    c = rng.standard_normal((centers, d)).astype(np.float32) * 4
    lab = rng.integers(0, centers, n)
    return (c[lab] + rng.standard_normal((n, d)).astype(np.float32)).astype(np.float32)


def recall(found, truth):
    return np.mean([len(set(a) & set(b)) / len(b) for a, b in zip(found, truth)])


@pytest.fixture(scope="module")
def data():
    X = clustered(5000, 32)
    Q = clustered(100, 32, seed=1)
    return X, Q


@pytest.mark.parametrize("metric", ["l2", "cosine"])
def test_recall_vs_bruteforce(data, metric):
    X, Q = data
    idx = HNSWIndex(32, metric, M=16, ef_construction=100)
    idx.add_batch(X, np.arange(len(X)))
    truth, _ = idx.search_exact_batch(Q, 10)
    found, _ = idx.search_batch(Q, 10, ef=128)
    assert recall(found, truth) > 0.95


def test_exact_search_matches_numpy(data):
    X, Q = data
    idx = HNSWIndex(32, "l2")
    idx.add_batch(X[:500], np.arange(500))
    ids, dist = idx.search_exact_batch(Q[:5], 3)
    d2 = ((Q[:5, None, :] - X[None, :500, :]) ** 2).sum(-1)
    np.testing.assert_array_equal(ids, np.argsort(d2, axis=1)[:, :3])
    np.testing.assert_allclose(dist, np.sort(d2, axis=1)[:, :3], rtol=1e-4)


def test_cosine_distance_values():
    idx = HNSWIndex(2, "cosine")
    idx.add(np.array([1, 0], np.float32), 1)
    idx.add(np.array([0, 5], np.float32), 2)  # not unit length: gets normalized
    ids, d = idx.search(np.array([3, 0], np.float32), k=2)
    assert list(ids) == [1, 2]
    np.testing.assert_allclose(d, [0.0, 1.0], atol=1e-6)


def test_results_sorted_and_k_larger_than_n():
    idx = HNSWIndex(4)
    rng = np.random.default_rng(0)
    idx.add_batch(rng.standard_normal((5, 4)).astype(np.float32), np.arange(5))
    ids, d = idx.search(np.zeros(4, np.float32), k=10)
    assert len(ids) == 5 and np.all(np.diff(d) >= 0)
    I, D = idx.search_batch(np.zeros((1, 4), np.float32), k=8)
    assert list(I[0, 5:]) == [-1, -1, -1] and np.isinf(D[0, 5:]).all()


def test_empty_index():
    idx = HNSWIndex(3)
    ids, d = idx.search(np.zeros(3, np.float32), k=5)
    assert len(ids) == 0 and len(idx) == 0


def test_dimension_checked():
    idx = HNSWIndex(3)
    with pytest.raises(ValueError):
        idx.add(np.zeros(4, np.float32), 1)
    with pytest.raises(ValueError):
        idx.search(np.zeros(2, np.float32))


def test_delete_never_returned(data):
    X, Q = data
    idx = HNSWIndex(32)
    idx.add_batch(X, np.arange(len(X)))
    gone = set(range(0, len(X), 2))  # delete half
    for i in gone:
        assert idx.remove(i)
    assert not idx.remove(0)  # second delete is a no-op
    assert len(idx) == len(X) - len(gone) and idx.slots_used() == len(X)
    found, _ = idx.search_batch(Q, 10, ef=128)
    assert not (set(found.ravel()) & gone)
    live = np.array(sorted(set(range(len(X))) - gone))
    d2 = ((Q[:, None, :] - X[None, live, :]) ** 2).sum(-1)
    truth = live[np.argsort(d2, axis=1)[:, :10]]
    assert recall(found, truth) > 0.95  # tombstones still route the graph


def test_upsert_replaces_vector():
    idx = HNSWIndex(2)
    idx.add(np.array([0, 0], np.float32), 7)
    idx.add(np.array([10, 10], np.float32), 7)
    assert len(idx) == 1
    np.testing.assert_array_equal(idx.get(7), [10, 10])
    ids, _ = idx.search(np.array([10, 10], np.float32), k=5)
    assert list(ids) == [7]


def test_filtered_search_both_strategies(data):
    X, Q = data
    idx = HNSWIndex(32)
    idx.add_batch(X, np.arange(len(X)))
    for frac in [0.01, 0.3]:  # 1% -> brute-force path, 30% -> graph path
        allowed = np.arange(0, len(X), int(1 / frac))
        aset = set(allowed)
        for q in Q[:20]:
            ids, _ = idx.search(q, k=10, ef=128, allowed=allowed)
            truth, _ = idx.search_exact(q, k=10, allowed=allowed)
            assert set(ids) <= aset
            assert len(set(ids) & set(truth)) >= 9


def test_concurrent_insert_and_search(data):
    X, Q = data
    idx = HNSWIndex(32)
    idx.add_batch(X[:1000], np.arange(1000))
    errors = []

    def writer():
        try:
            for i in range(1000, 3000):
                idx.add(X[i], i)
        except Exception as e:  # pragma: no cover
            errors.append(e)

    def reader():
        try:
            for _ in range(200):
                ids, d = idx.search(Q[0], k=10)
                assert len(ids) == 10 and np.all(np.diff(d) >= 0)
        except Exception as e:  # pragma: no cover
            errors.append(e)

    ts = [threading.Thread(target=writer)] + [threading.Thread(target=reader) for _ in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errors and len(idx) == 3000


def test_save_load_roundtrip(tmp_path, data):
    X, Q = data
    idx = HNSWIndex(32, "cosine", M=8, ef_construction=64)
    idx.add_batch(X[:2000], np.arange(2000))
    idx.remove(5)
    p = str(tmp_path / "i.bin")
    idx.save(p)
    back = HNSWIndex.load(p)
    assert (back.dim, back.metric, back.M, len(back)) == (32, "cosine", 8, 1999)
    a, _ = idx.search_batch(Q, 10, ef=64)
    b, _ = back.search_batch(Q, 10, ef=64)
    np.testing.assert_array_equal(a, b)  # identical graph -> identical results
    back.add(X[3000], 3000)  # still writable after load
    assert 3000 in back and 5 not in back


def test_load_rejects_truncated_file(tmp_path):
    idx = HNSWIndex(8)
    idx.add_batch(np.ones((10, 8), np.float32), np.arange(10))
    p = tmp_path / "i.bin"
    idx.save(str(p))
    raw = p.read_bytes()
    p.write_bytes(raw[: len(raw) - 20])
    with pytest.raises(RuntimeError):
        HNSWIndex.load(str(p))


@pytest.mark.parametrize("dim", [1, 3, 4, 15, 16, 17, 100, 129])
@pytest.mark.parametrize("metric", ["l2", "cosine"])
def test_simd_matches_scalar(dim, metric):
    rng = np.random.default_rng(dim)
    X = rng.standard_normal((300, dim)).astype(np.float32)
    idx = HNSWIndex(dim, metric)
    idx.add_batch(X, np.arange(300))
    q = rng.standard_normal(dim).astype(np.float32)
    idx.simd = True
    i1, d1 = idx.search_exact(q, k=20)
    idx.simd = False
    i0, d0 = idx.search_exact(q, k=20)
    np.testing.assert_allclose(d1, d0, rtol=1e-4, atol=1e-5)
    ref = ((X - q) ** 2).sum(1) if metric == "l2" else 1 - (X / np.linalg.norm(X, axis=1, keepdims=True)) @ (q / np.linalg.norm(q))
    np.testing.assert_allclose(d1, np.sort(ref)[:20], rtol=1e-4, atol=1e-5)
