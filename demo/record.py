"""Build the public demo page: run the real demo for some patients and save every answer.

    pip install -r attack/requirements.txt
    python -m demo.record          # writes docs/index.html, served by GitHub Pages

The patients are the next ones from the same random generator, not picked by hand,
and whatever the attack gets wrong stays wrong on the page.
"""
import datetime
import json
import shutil
import tempfile
import time
from pathlib import Path

from attack.people import people

from .app import KINDS, OTHERS, PATIENT, Demo

RUNS = 10
HEAD = """<meta name="theme-color" content="#1d5b5c">
<meta name="description" content="Delete a made-up patient, then attack an old backup of the database.">
<meta property="og:title" content="Deleted, or just hidden?">
<meta property="og:description" content="Delete a made-up patient, then attack an old backup of the database.">
<meta property="og:image" content="https://msm31306.github.io/mini-vectordb/img/preview.png">
<meta property="og:url" content="https://msm31306.github.io/mini-vectordb/">
<meta name="twitter:card" content="summary_large_image">
"""


def attack(d: Demo) -> dict:
    return {k: d.attack(k) for k in KINDS}


def record(d: Demo, p: dict) -> dict:
    d.save(p)
    out = {"patient": p, "before": attack(d), "delete": {}}
    for k, c in d.db.items():
        t0 = time.perf_counter()
        c.delete([PATIENT])
        out["delete"][k] = {"ms": round((time.perf_counter() - t0) * 1000, 1),
                            "found_after": c.get(PATIENT) is not None}
    out["after"] = attack(d)
    return out


def main():
    root = tempfile.mkdtemp(prefix="mvdb-record-")
    d = Demo(root)
    runs = [record(d, p) for p in people(OTHERS + RUNS)[OTHERS:]]
    for c in d.db.values():
        c.close()
    shutil.rmtree(root)
    for r in runs:
        right = {k: sum((r["after"][k]["recovered"] or {}).get(f) == v for f, v in r["patient"].items()) for k in KINDS}
        print(r["patient"]["first"], r["patient"]["last"], "facts recovered after the delete:", right)
    results = json.loads((Path(__file__).parent.parent / "attack" / "results.json").read_text())
    today = datetime.date.today()
    data = json.dumps({"when": f"{today.day} {today:%B %Y}", "runs": runs,
                       "hundred": {k: results[k]["facts_from_vector"] for k in KINDS}}, separators=(",", ":")).replace("<", "\\u003c")
    here = Path(__file__).parent
    page = (here / "index.html").read_text()
    page = page.replace("<!-- recorded -->", f"<script>window.RECORDED = {data};</script>")
    page = page.replace("<style>", HEAD + "<style>", 1)
    (here.parent / "docs" / "index.html").write_text(page)


if __name__ == "__main__":
    main()
