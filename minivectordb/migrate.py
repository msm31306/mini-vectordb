"""Turn a plain collection into an erasable one. Stop the server first.

    python -m minivectordb.migrate ./data docs            # keys go to ./data-keys
    python -m minivectordb.migrate ./data docs --keys /secure/keys

If it is stopped halfway, run it again: it continues or starts over, and never
leaves the collection missing.

The old plaintext files are overwritten and deleted at the end. That is best
effort: backups, freed disk blocks and SSD spare blocks from before the
migration can still hold plaintext. Only data written afterwards is protected.
"""
import argparse
import json
import os
import shutil

from .collection import Collection, Database, _fsync_dir
from .keytree import KeyTree
from .sealed import SealedCollection
from .wal import durable_sync

BATCH = 1000
WORK = ".migrating"  # inside the data folder, so that the renames stay on one filesystem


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


def _config(folder: str) -> dict:
    try:
        with open(os.path.join(folder, "config.json")) as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def _copy(path: str, new: str, keys: str) -> None:
    src = Collection(path, compact_ratio=0)
    c = src.config
    dst = SealedCollection(new, keys, c["dim"], metric=c["metric"], M=c["M"],
                           ef_construction=c["ef_construction"], compact_ratio=0)
    ids, X = src.index.export_live()
    for i in range(0, len(ids), BATCH):
        part = ids[i : i + BATCH].tolist()
        dst.upsert(part, X[i : i + BATCH], [src.metadata.get(j, {}) for j in part])
    dst.snapshot()
    copied, total = len(dst), len(src)
    src.close()
    dst.close()
    if copied != total:
        raise SystemExit(f"copied {copied} of {total} records, nothing was changed")


def migrate(root: str, name: str, keys_root: str | None = None) -> None:
    keys_root = keys_root or os.path.abspath(root) + "-keys"
    if os.environ.get("MVDB_KEYS_MOUNT_REQUIRED") == "1" and not os.path.ismount(keys_root):
        raise SystemExit(f"mount a volume at {keys_root} first")
    path, work = os.path.join(root, name), os.path.join(root, WORK)
    new, old = os.path.join(work, name), os.path.join(work, name + ".old")
    keys = os.path.join(keys_root, name)

    if not os.path.exists(path) and os.path.exists(old):
        os.rename(new, path)  # stopped between the two renames below: the copy is complete
    cfg = _config(path)
    if not cfg:
        raise SystemExit(f"no collection at {path}")
    if cfg.get("format") != SealedCollection.FORMAT:
        keys_id = _config(new).get("keys_id")
        if keys_id and KeyTree.read_id(keys) == keys_id:  # a copy that was stopped: start over
            KeyTree.wipe(keys)
            shutil.rmtree(keys)
        shutil.rmtree(new, ignore_errors=True)
        if os.path.exists(keys):
            raise SystemExit(f"{keys} already exists and may hold the keys of another collection. "
                             "If you are sure it does not, delete it and run this again.")
        _copy(path, new, keys)
        os.rename(path, old)
        os.rename(new, path)
    elif not os.path.exists(old):
        raise SystemExit(f"{name} is already erasable")
    # The swap must be on disk before the only other copy is destroyed.
    _fsync_dir(work)
    _fsync_dir(root)
    _overwrite(old)
    shutil.rmtree(old)
    if not os.listdir(work):  # it may hold another collection's stopped migration
        os.rmdir(work)


def main() -> None:
    ap = argparse.ArgumentParser(description="Turn a plain collection into an erasable one")
    ap.add_argument("data")
    ap.add_argument("name")
    ap.add_argument("--keys", default=os.environ.get("MVDB_KEYS"))
    a = ap.parse_args()
    migrate(a.data, a.name, a.keys)
    db = Database(a.data, keys_root=a.keys)  # proves that the server can open it
    print(f"{a.name}: {len(db.collections[a.name])} records are now erasable")
    db.close()


if __name__ == "__main__":
    main()
