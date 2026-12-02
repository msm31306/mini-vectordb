"""Kill a real server process with SIGKILL while it is taking writes, restart it,
and check that every write the server acknowledged is still there."""
import os
import signal
import socket
import subprocess
import sys
import threading
import time

import httpx
import numpy as np
import pytest

D = 16


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start(data_dir, port):
    env = {**os.environ, "MVDB_DATA": str(data_dir), "MVDB_FSYNC": "always"}
    p = subprocess.Popen([sys.executable, "-m", "uvicorn", "minivectordb.server:app",
                          "--port", str(port), "--log-level", "warning"], env=env)
    for _ in range(100):
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health").status_code == 200:
                return p
        except httpx.TransportError:
            time.sleep(0.1)
    p.kill()
    raise RuntimeError("server did not start")


@pytest.mark.parametrize("snapshot_midway", [False, True])
def test_sigkill_loses_no_acknowledged_write(tmp_path, snapshot_midway):
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    proc = start(tmp_path, port)
    httpx.post(f"{url}/collections", json={"name": "c", "dim": D}).raise_for_status()

    rng = np.random.default_rng(0)
    acked: dict[int, list[float]] = {}
    stop = threading.Event()

    def writer(start_id):
        i = start_id
        with httpx.Client(base_url=url, timeout=5) as c:
            while not stop.is_set():
                batch = [{"id": i + j, "vector": rng.standard_normal(D).tolist(),
                          "metadata": {"w": start_id}} for j in range(5)]
                try:
                    r = c.post("/collections/c/upsert", json={"items": batch})
                except httpx.TransportError:
                    return  # server died mid-request: this batch was never acked
                if r.status_code == 200:
                    for it in batch:
                        acked[it["id"]] = it["vector"]
                i += 5

    threads = [threading.Thread(target=writer, args=(k * 1_000_000,)) for k in range(3)]
    for t in threads:
        t.start()
    time.sleep(0.7)
    if snapshot_midway:
        httpx.post(f"{url}/collections/c/snapshot", timeout=10).raise_for_status()
        time.sleep(0.5)
    os.kill(proc.pid, signal.SIGKILL)  # no shutdown hooks, no flush
    proc.wait()
    stop.set()
    for t in threads:
        t.join()
    assert len(acked) > 50

    proc = start(tmp_path, port)
    try:
        stats = httpx.get(f"{url}/collections/c").json()
        assert stats["count"] >= len(acked)  # unacked in-flight writes may also have landed
        with httpx.Client(base_url=url) as c:
            for id_, vec in list(acked.items())[:: max(1, len(acked) // 200)]:
                r = c.get(f"/collections/c/items/{id_}")
                assert r.status_code == 200, f"acked id {id_} lost"
                np.testing.assert_allclose(r.json()["vector"], vec, rtol=1e-6)
            missing = [i for i in acked if c.get(f"/collections/c/items/{i}").status_code != 200]
        assert missing == []
    finally:
        proc.terminate()
        proc.wait()
