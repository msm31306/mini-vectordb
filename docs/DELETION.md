# How deletion works

This is the design as built. For the short version, read the "Deleting for real" section of the [README](../README.md). For a beginner's explanation, read [EXPLAINED.md](EXPLAINED.md).

## The promise

When `delete` returns, nobody can read the record again from the data folder or from any copy of it: backups, old snapshots, the write-ahead log, freed disk blocks, graph links. That covers the vector, the metadata and the document. Replacing a record does the same to its old version.

This holds as long as no copy of the **key folder** was taken before the delete. The limits are listed at the end.

## The idea

You cannot find and overwrite every old copy of a record. You can make sure every copy is encrypted, and then destroy the one key that opens them. This is called crypto-shredding and it is an old idea. The hard part is destroying a key for real, because a key file has old copies on disk too.

```
 data folder (back it up)                       key folder (never back it up)

 wal-N.log       one encrypted payload          root.bin   the root key, 512 bytes,
                 per write                                 overwritten in place
 snap-N/                                           |
   records.bin   encrypted live records         pages.db   encrypted pages of keys
   graph.bin     encrypted graph links             |       (a tree, 4 levels)
       ^                                           |
       |                                           v
       +-------- opened with ------------  one key per record version,
                                           one key for the graph
```

## The key tree

`minivectordb/keytree.py`. Every record version has its own AES-256 key. The keys sit in the leaves of a tree of 4 KB pages with 100 entries each. Every page is encrypted with a key that is stored in its parent page. The key of the top page is the root key, and only that one is stored in the open.

To destroy a record key:

1. Write new versions of the 4 pages from its leaf to the top, each under a new random key, without the destroyed entry.
2. Sync them.
3. Write the new root key into the free half of `root.bin` and sync. This is the commit point.
4. Overwrite the old root key and sync. From here on the old pages cannot be opened by anyone.

The old pages may stay on the disk for years. It does not matter, because the only key that opened them is gone. So only one 512-byte slot has to be erased for real, however many records there are. Reardon et al. described this approach in "Secure Data Deletion from Persistent Media" (2013).

A crash at any step leaves either the old root or the new one. If both are there, the newer one wins and the other is wiped on start.

## The write path

```
 upsert   take a key that is already on disk -> encrypt -> log -> sync -> apply -> acknowledge
 delete   log -> sync -> wipe in memory and repair the graph -> destroy the key -> acknowledge
```

- The log record of a delete is always on disk before the key is destroyed, whatever the fsync policy. After a crash the log says which keys still have to go, and the restart finishes the job.
- Many clients that delete at the same time share one key change, the same way group commit shares an fsync.
- A delete that fails halfway returns an error, and so does a retry, until a restart has finished it. A retry never answers "already gone" while the key still exists.
- A snapshot first destroys every key that is waiting, because it throws away the log that remembers them.

## The graph

Encrypting vectors is not enough. HNSW links say which records were close to the deleted one, and that gives away a lot: in the attack below, links alone revealed the diagnosis of 98 out of 100 deleted patients. So:

- `graph.bin` has its own key, and every delete replaces it. All older graph files become unreadable.
- In memory, `erase()` removes the node instead of marking it. Nodes that pointed at it keep their other links and get replacements from the deleted node's neighbors. The vector and links are overwritten with zeros.
- After a clean shutdown a fresh graph is on disk. After a delete and then a crash, the graph is rebuilt from the vectors.

## Files and formats

| File | Content | Readable without a key |
|---|---|---|
| `config.json`, `CURRENT` | dimension, metric, key store id, snapshot name | all of it |
| `wal-N.log` | one AES-256-GCM payload per write; deletes list slot numbers | slot numbers, record sizes, that a delete happened |
| `snap-N/records.bin` | the live records, same payloads | slot numbers, record sizes |
| `snap-N/graph.bin` | graph links | size |
| `keys/<name>/root.bin` | the root key | everything depends on this file |
| `keys/<name>/pages.db` | encrypted key pages | size |

## Dropping a collection

The keys go first, then the files. A marker file records how far it got, so a crash in between is finished on the next start. If the key folder is missing (a volume that is not mounted, for example), the drop stops with an error instead of pretending, because those keys may still exist. `DELETE /collections/{name}?force=true` removes the data anyway.

## Choices and what they cost

| Choice | Alternative | Why |
|---|---|---|
| One key per record version | one key per day or per user | a delete never has to re-encrypt other records |
| Destroy the key before answering | do it in the background | "deleted" is true at the moment the client reads it |
| Keys in a separate folder | keys inside the data folder | a normal backup of the data folder must not contain them |
| Repair the graph on delete | tombstones and compaction | a tombstone still holds the vector |
| New graph key on every delete | keep the old graph file | links leak. The price is a graph rebuild after a crash |
| Vectors unencrypted in memory | decrypt during search | search speed stays the same |

## Limits

- **Copies of the keys.** If someone copied both the data folder and the key folder before the delete, they can still read the record. Never back up the key folder.
- **Losing the key folder loses the data.** That is the same mechanism. Keep it on reliable storage.
- **Overwriting in place is a request, not a guarantee.** SSDs can keep an old block for a while, and copy-on-write filesystems (APFS on macOS, btrfs, ZFS) write the new root key somewhere else. Reading it back then needs raw access to the disk. Full-disk encryption covers most of that case. A hardware key store would close it, and that is not built.
- **Memory.** Vectors and links are wiped on delete. Python and the HTTP layer can still hold fragments of old requests until the process restarts, and swap or a core dump can contain them.
- **Restoring an old backup** brings back the records that were not deleted and not replaced since. A record that was replaced after the backup is gone from it, because its old version's key was destroyed.
- **Live links can still hint.** The repaired links were chosen because of the deleted record. Nothing in them points to it any more.
- **Other copies are out of reach:** the source file the record came from, logs of the calling application, a model that read the text.
- **Plain collections** (`"erasable": false`) keep the old behavior. Deleted data stays readable in files until a compaction, and in backups and free disk blocks after it.

## How it is checked

- `attack/run.py` deletes 100 made-up patients and attacks the files, an old backup and the graph links.
- `tests/test_erasure.py` stops the process at every single disk write of a delete and of an update, restarts, and opens an old backup with the current keys.
- `tests/test_crash.py` sends `kill -9` to a real server during deletes.
- `attack/others.py` runs the same file scan against Chroma and Qdrant.

## Where the problem was described first

- [Ghost Vectors](https://arxiv.org/abs/2606.18497) showed that soft-deleted vectors can be recovered from HNSW indexes. This project started from that paper.
- [Ghost Echoes](https://arxiv.org/abs/2608.20352) studied how a deleted record keeps influencing search results.
- [TSD-Audit](https://neurips.cc/virtual/2026/160153) is about deleted vectors that are still read during a search (I only read the abstract).
- [Mixpeek's guide](https://mixpeek.com/guides/deleting-data-from-a-vector-index) already recommends destroying keys and warns about logs and backups.
- Reardon et al., "Secure Data Deletion from Persistent Media" (2013), is where the key tree comes from.
