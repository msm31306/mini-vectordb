"""Save a made-up patient, delete them, attack the backup. Plain and erasable side by side.

    pip install -r attack/requirements.txt
    uvicorn demo.app:app --port 8300      # then open http://127.0.0.1:8300

Everything on the page comes from real files in a temporary folder, which is
removed on exit. Made for one person on their own machine.
"""
import os
import shutil
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from attack.embed import DIM, Embedder
from attack.people import CITY, DIAGNOSIS, MEDICINE, people, sentence
from attack.recover import guess_person, recover
from minivectordb.collection import Collection
from minivectordb.sealed import HEAD, SealedCollection

KINDS = ("plain", "erasable")
OTHERS = 400  # the database is not empty: other patients are in it
PATIENT = 10_000


class Demo:
    def __init__(self, root: str):
        self.root, self.lock = root, threading.Lock()
        self.embed = Embedder()
        self.others = people(OTHERS)
        self.X = self.embed([sentence(p) for p in self.others])
        self.db: dict[str, Collection] = {}
        self.slot = None
        self.reset()

    def path(self, kind: str, what: str = "") -> str:
        return os.path.join(self.root, kind + what)

    def reset(self) -> None:
        for c in self.db.values():
            c.close()
        for name in os.listdir(self.root):
            shutil.rmtree(os.path.join(self.root, name))
        self.db = {"plain": Collection(self.path("plain"), DIM, metric="cosine"),
                   "erasable": SealedCollection(self.path("erasable"), self.path("erasable", "-keys"),
                                                DIM, metric="cosine")}
        for c in self.db.values():
            c.upsert(list(range(OTHERS)), self.X, [{"name": f"{p['first']} {p['last']}"} for p in self.others])
        self.slot = None

    def save(self, p: dict) -> None:
        self.reset()
        v = self.embed([sentence(p)])
        for kind, c in self.db.items():
            c.upsert([PATIENT], v, [{"name": f"{p['first']} {p['last']}"}])
            c.snapshot()
            shutil.copytree(self.path(kind), self.path(kind, "-backup"))
        self.slot = self.db["erasable"]._slots[PATIENT]

    def record_bytes(self, kind: str) -> tuple[str, bytes]:
        """The first 120 bytes of this record in the backup."""
        snap = os.path.join(self.path(kind, "-backup"), "snap-000001")
        if kind == "plain":
            raw = open(os.path.join(snap, "metadata.json"), "rb").read()
            at = raw.find(f'"{PATIENT}"'.encode())
            return "snap-000001/metadata.json", raw[at:][:120]
        for p in SealedCollection._read_records(os.path.join(snap, "records.bin")):
            if HEAD.unpack_from(p)[1] == self.slot:
                return "snap-000001/records.bin", p[HEAD.size :][:120]
        raise RuntimeError("record not in backup")

    def attack(self, kind: str) -> dict:
        t0 = time.perf_counter()
        c = self.db[kind]
        found = recover(self.path(kind, "-backup"), getattr(c, "keys", None))
        meta, vec = found.metadata.get(PATIENT), found.vectors.get(PATIENT)
        facts = None
        if vec is not None:
            first, _, last = (meta or {}).get("name", "").partition(" ")
            facts = guess_person(vec, self.embed, known={"first": first, "last": last})
        file, raw = self.record_bytes(kind)
        others = sum(i < OTHERS for i in found.vectors)
        return {"recovered": facts, "file": file, "bytes": raw.hex(), "others": others,
                "seconds": round(time.perf_counter() - t0, 1)}


@asynccontextmanager
async def lifespan(app: FastAPI):
    root = tempfile.mkdtemp(prefix="mvdb-demo-")
    app.state.demo = Demo(root)
    yield
    for c in app.state.demo.db.values():
        c.close()
    shutil.rmtree(root, ignore_errors=True)


app = FastAPI(title="mini-vectordb deletion demo", lifespan=lifespan)
app.mount("/fonts", StaticFiles(directory=Path(__file__).parent.parent / "docs" / "fonts"))


class Patient(BaseModel):
    first: str = Field(min_length=1, max_length=30, pattern=r"^[^\s]+$")
    last: str = Field(min_length=1, max_length=30, pattern=r"^[^\s]+$")
    age: int = Field(ge=19, le=88)
    city: str
    diagnosis: str
    medicine: str


@app.get("/")
def page():
    return FileResponse(Path(__file__).parent / "index.html")


@app.get("/options")
def options():
    return {"city": CITY, "diagnosis": DIAGNOSIS, "medicine": MEDICINE, "others": OTHERS}


@app.post("/save")
def save(p: Patient):
    if p.city not in CITY or p.diagnosis not in DIAGNOSIS or p.medicine not in MEDICINE:
        raise HTTPException(422, "pick a value from the lists")
    d = app.state.demo
    with d.lock:
        d.save(p.model_dump())
    return {"saved": True}


@app.post("/delete")
def delete():
    d = app.state.demo
    with d.lock:
        if d.slot is None:
            raise HTTPException(409, "save a patient first")
        out = {}
        for kind, c in d.db.items():
            t0 = time.perf_counter()
            n = c.delete([PATIENT])
            out[kind] = {"deleted": n, "ms": round((time.perf_counter() - t0) * 1000, 1),
                         "found_after": c.get(PATIENT) is not None}
        return out


@app.post("/attack")
def attack():
    d = app.state.demo
    with d.lock:
        if d.slot is None:
            raise HTTPException(409, "save a patient first")
        return {kind: d.attack(kind) for kind in KINDS}
