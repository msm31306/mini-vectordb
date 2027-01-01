"""Before and after, in one command:

    pip install -r attack/requirements.txt
    python -m attack.run [--people 2000] [--victims 12] [--out attack/results.json]

Stores made-up patients in a plain and in an erasable collection, takes a backup,
deletes some of them through the normal API, then attacks the files.
"""
import argparse
import json
import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from minivectordb.collection import Collection
from minivectordb.sealed import SealedCollection

from .embed import DIM, Embedder
from .people import FIELDS, people, sentence
from .recover import from_links, guess_person, recover


def score(guesses: dict[int, dict], truth: list[dict], total: int) -> dict:
    """Correct guesses per field, out of all victims. No guess counts as wrong."""
    return {f: sum(g[f] == truth[i][f] for i, g in guesses.items()) for f in FIELDS} | {"of": total}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--people", type=int, default=2000)
    ap.add_argument("--victims", type=int, default=12)
    ap.add_argument("--out")
    a = ap.parse_args()

    workers = os.cpu_count() or 1
    embed = Embedder(threads=1)
    pool = ThreadPoolExecutor(workers)

    def guess(vectors: dict[int, np.ndarray]) -> dict[int, dict]:
        return dict(zip(vectors, pool.map(lambda v: guess_person(v, embed), vectors.values())))

    P = people(a.people)
    texts = [sentence(p) for p in P]
    parts = [texts[i : i + 128] for i in range(0, len(texts), 128)]
    X = np.concatenate(list(pool.map(embed, parts)))
    rng = np.random.default_rng(3)
    picked = rng.permutation(a.people)
    victims = picked[: a.victims].tolist()
    still_here = picked[a.victims : 2 * a.victims].tolist()
    root = tempfile.mkdtemp()
    report = {"people": a.people, "victims": a.victims,
              "random_guess_pct": {f: round(100 / len(v), 1) for f, v in FIELDS.items()}}

    for kind in ("plain", "erasable"):
        data, keys = os.path.join(root, kind), os.path.join(root, kind + "-keys")
        c = (Collection(data, DIM, metric="cosine") if kind == "plain"
             else SealedCollection(data, keys, DIM, metric="cosine"))
        c.upsert(list(range(a.people)), X, [{"name": f"{p['first']} {p['last']}"} for p in P])
        c.snapshot()
        backup = os.path.join(root, kind + "-backup")
        shutil.copytree(data, backup)
        assert c.delete(victims) == a.victims
        assert all(c.get(v) is None for v in victims)
        tree = c.keys if kind == "erasable" else None
        r = report[kind] = {"api_still_returns": 0}
        for where, path in (("files_after_delete", data), ("old_backup", backup)):
            f = recover(path, tree)
            vec = {v: f.vectors[v] for v in victims if v in f.vectors}
            r[where] = {"names_readable": sum(v in f.metadata for v in victims),
                        "vectors_readable": len(vec)}
            if where == "old_backup":
                r["facts_from_vector"] = score(guess(vec), P, a.victims)
                links = {v: e for v in victims if (e := from_links(f, v)) is not None}
                r["facts_from_links_only"] = score(guess(links), P, a.victims)
                # Control: the same attack must succeed on people who were NOT deleted,
                # or "0 recovered" would only mean the attack is broken.
                live = {v: f.vectors[v] for v in still_here if v in f.vectors}
                r["control_live_people"] = score(guess(live), P, a.victims)
        c.close()
    shutil.rmtree(root)
    print_report(report)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(report, f, indent=2)
            f.write("\n")


def print_report(r: dict) -> None:
    n = r["victims"]
    print(f"\n{r['people']} made-up patients, {n} deleted through the API. What the files still give away:\n")
    print(f"{'':44}{'plain':>10}{'erasable':>10}")

    def row(label, get):
        print(f"{label:44}" + "".join(f"{get(r[k])}/{n}".rjust(10) for k in ("plain", "erasable")))

    row("Name readable in today's files", lambda k: k["files_after_delete"]["names_readable"])
    row("Name readable in an old backup", lambda k: k["old_backup"]["names_readable"])
    row("Vector readable in an old backup", lambda k: k["old_backup"]["vectors_readable"])
    for f in ("diagnosis", "medicine", "city", "first", "last", "age"):
        row(f"  {f} worked out from the vector", lambda k, f=f: k["facts_from_vector"][f])
    for f in ("diagnosis", "medicine", "city", "first", "last", "age"):
        row(f"  {f} from graph links only", lambda k, f=f: k["facts_from_links_only"][f])
    row("Control: diagnosis of people not deleted", lambda k: k["control_live_people"]["diagnosis"])
    print()


if __name__ == "__main__":
    main()
