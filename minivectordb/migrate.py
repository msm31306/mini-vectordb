"""Turn a plain collection into an erasable one. Stop the server first.

    python -m minivectordb.migrate ./data docs            # keys go to ./data-keys
    python -m minivectordb.migrate ./data docs --keys /secure/keys

The old plaintext files are overwritten and deleted at the end. That is best
effort: backups, freed disk blocks and SSD spare blocks from before the
migration can still hold plaintext. Only data written afterwards is protected.
"""
import argparse
import json
import os
import shutil

from .collection import Collection, Database
from .sealed import SealedCollection
from .wal import durable_sync

BATCH = 1000


def _overwrite(folder: str) -> None:
    for d, _, files in os.walk(folder):
        for name in files:
            p = os.path.join(d, name)
            left = os.path.getsize(p)
            with open(p, "r+b") as f:
                while left > 0:
                    f.write(bytes(min(left, 1 << 20)))
                    left -= 1 << 20
                f.flush()
                durable_sync(f.fileno())


def migrate(root: str, name: str, keys_root: str | None = None) -> int:
    keys_root = keys_root or os.path.abspath(root) + "-keys"
    path, work = os.path.join(root, name), os.path.abspath(root) + "-migrating"
    new, old = os.path.join(work, name), os.path.join(work, name + ".old")
    keys = os.path.join(keys_root, name)
    if not os.path.exists(path) and os.path.exists(old):
        os.rename(old, path)  # an earlier run stopped between the two renames below
    if not os.path.exists(os.path.join(path, "config.json")):
        raise SystemExit(f"no collection at {path}")
    with open(os.path.join(path, "config.json")) as f:
        if json.load(f).get("format") == SealedCollection.FORMAT:
            raise SystemExit(f"{name} is already erasable")
    src = Collection(path, compact_ratio=0)
    shutil.rmtree(new, ignore_errors=True)
    if os.path.exists(keys):
        src.close()
        raise SystemExit(f"{keys} already exists. If it is left over from a stopped migration, delete it "
                         "and run this again. If not, it may hold the keys of another collection.")
    c = src.config
    dst = SealedCollection(new, keys, c["dim"], metric=c["metric"], M=c["M"],
                           ef_construction=c["ef_construction"], compact_ratio=0)
    ids, X = src.index.export_live()
    for i in range(0, len(ids), BATCH):
        part = ids[i : i + BATCH].tolist()
        dst.upsert(part, X[i : i + BATCH], [src.metadata.get(j, {}) for j in part])
    dst.snapshot()
    if len(dst) != len(src):
        raise SystemExit(f"copied {len(dst)} of {len(src)} records, nothing was changed")
    src.close()
    dst.close()
    os.rename(path, old)
    os.rename(new, path)
    _overwrite(old)
    shutil.rmtree(work)
    return len(ids)


def main() -> None:
    ap = argparse.ArgumentParser(description="Turn a plain collection into an erasable one")
    ap.add_argument("data")
    ap.add_argument("name")
    ap.add_argument("--keys", default=os.environ.get("MVDB_KEYS"))
    a = ap.parse_args()
    n = migrate(a.data, a.name, a.keys)
    Database(a.data, keys_root=a.keys).close()  # proves that the server can open it
    print(f"{a.name}: {n} records are now erasable")


if __name__ == "__main__":
    main()
