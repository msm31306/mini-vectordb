"""The attack tool finds deleted records in plain files and not in erasable ones.
(No model needed: this covers reading the files, not guessing facts from vectors.)"""
import shutil

import numpy as np
import pytest

from attack.recover import from_links, recover
from minivectordb.collection import Collection
from minivectordb.sealed import SealedCollection

D, N, GONE = 32, 500, [3, 77, 410]


@pytest.mark.parametrize("snapshot", [True, False])
@pytest.mark.parametrize("kind", ["plain", "erasable"])
def test_attack(tmp_path, kind, snapshot):
    X = np.random.default_rng(0).standard_normal((N, D)).astype(np.float32)
    data = str(tmp_path / "d")
    c = Collection(data, D) if kind == "plain" else SealedCollection(data, str(tmp_path / "k"), D)
    keys = getattr(c, "keys", None)
    c.upsert(list(range(N)), X, [{"name": f"p{i}"} for i in range(N)])
    if snapshot:
        c.snapshot()
    shutil.copytree(data, tmp_path / "backup")
    before = recover(str(tmp_path / "backup"), keys)
    assert set(before.vectors) == set(before.metadata) == set(range(N))
    if snapshot:  # with the keys of that moment, links can be read in both formats
        assert sum(from_links(before, g) is not None for g in GONE) == len(GONE)

    assert c.delete(GONE) == len(GONE)
    after = recover(str(tmp_path / "backup"), keys)
    if kind == "plain":
        assert set(GONE) <= set(after.vectors) and after.metadata[3] == {"name": "p3"}
        np.testing.assert_array_equal(after.vectors[3], X[3])
    else:
        assert set(after.vectors) == set(after.metadata) == set(range(N)) - set(GONE)
        assert after.no_key == len(GONE) and not after.linked_from
    c.close()
