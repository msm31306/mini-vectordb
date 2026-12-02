"""REST API.

Run:  MVDB_DATA=./data uvicorn minivectordb.server:app --port 8000

Handlers are plain `def` (not async): FastAPI runs them in a thread pool, and
the C++ index releases the GIL, so searches really run in parallel.
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal

from fastapi import FastAPI, HTTPException, Path
from pydantic import BaseModel, Field

from .collection import Database, FilterError

Meta = dict[str, Any]
Id = Annotated[int, Field(ge=-(2**63), le=2**63 - 1)]  # ids are signed 64-bit


class CreateCollection(BaseModel):
    name: str
    dim: int = Field(gt=0, le=4096)
    metric: Literal["l2", "cosine"] = "l2"
    M: int = Field(16, ge=2, le=128)
    ef_construction: int = Field(200, ge=8, le=2000)


class Item(BaseModel):
    id: Id
    vector: list[float]
    metadata: Meta | None = None


class Upsert(BaseModel):
    items: list[Item] = Field(min_length=1, max_length=10_000)


class Search(BaseModel):
    vector: list[float]
    k: int = Field(10, ge=1, le=1000)
    ef: int = Field(64, ge=1, le=5000)
    filter: Meta | None = None
    exact: bool = False


class DeleteReq(BaseModel):
    ids: list[Id] = Field(min_length=1, max_length=10_000)


db: Database | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global db
    db = Database(os.environ.get("MVDB_DATA", "./data"), fsync=os.environ.get("MVDB_FSYNC", "always"))
    yield
    db.close()


app = FastAPI(title="mini-vectordb", version="0.1.0", lifespan=lifespan)


def coll(name: str):
    try:
        return db.collections[name]
    except KeyError:
        raise HTTPException(404, f"collection {name!r} not found")


@app.get("/health")
def health():
    return {"status": "ok", "collections": len(db.collections)}


@app.post("/collections", status_code=201)
def create_collection(req: CreateCollection):
    try:
        c = db.create(req.name, req.dim, req.metric, req.M, req.ef_construction)
    except KeyError:
        raise HTTPException(409, f"collection {req.name!r} already exists")
    except ValueError as e:
        raise HTTPException(422, str(e))
    return c.stats()


@app.get("/collections")
def list_collections():
    return {name: {"dim": c.dim, "count": len(c)} for name, c in db.collections.items()}


@app.get("/collections/{name}")
def get_collection(name: str):
    return coll(name).stats()


@app.delete("/collections/{name}")
def drop_collection(name: str):
    coll(name)
    db.drop(name)
    return {"dropped": name}


@app.post("/collections/{name}/upsert")
def upsert(name: str, req: Upsert):
    c = coll(name)
    try:
        n = c.upsert([it.id for it in req.items], [it.vector for it in req.items],
                     [it.metadata for it in req.items])
    except ValueError as e:
        raise HTTPException(422, str(e))
    return {"upserted": n}


@app.post("/collections/{name}/search")
def search(name: str, req: Search):
    c = coll(name)
    try:
        hits = c.search(req.vector, req.k, req.ef, req.filter, req.exact)
    except (ValueError, FilterError) as e:
        raise HTTPException(422, str(e))
    return {"results": hits}


@app.post("/collections/{name}/delete")
def delete(name: str, req: DeleteReq):
    return {"deleted": coll(name).delete(req.ids)}


@app.get("/collections/{name}/items/{item_id}")
def get_item(name: str, item_id: Annotated[int, Path(ge=-(2**63), le=2**63 - 1)]):
    item = coll(name).get(item_id)
    if item is None:
        raise HTTPException(404, "item not found")
    return item


@app.post("/collections/{name}/snapshot")
def snapshot(name: str):
    return {"snapshot": coll(name).snapshot()}


@app.post("/collections/{name}/compact")
def compact(name: str):
    """Rebuild the graph without tombstones. Blocks until done; writes and
    searches keep working meanwhile. Also runs automatically in the background."""
    return coll(name).compact()
