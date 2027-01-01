"""all-MiniLM-L6-v2 on the CPU through ONNX, downloaded once (about 80 MB)."""
import hashlib
import io
import os
import tarfile
import urllib.request

import numpy as np

URL = "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz"
SHA256 = "913d7300ceae3b2dbc2c50d1de4baacab4be7b9380491c27fab7418616a16ec3"
CACHE = os.environ.get("ATTACK_MODEL", os.path.expanduser("~/.cache/mini-vectordb-attack"))
DIM = 384


class Embedder:
    def __init__(self, threads: int = 0):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        d = os.path.join(CACHE, "onnx")
        if not os.path.exists(os.path.join(d, "model.onnx")):
            raw = urllib.request.urlopen(URL).read()
            if hashlib.sha256(raw).hexdigest() != SHA256:
                raise RuntimeError("model download does not match its checksum")
            with tarfile.open(fileobj=io.BytesIO(raw)) as t:
                t.extractall(CACHE, filter="data")
        self.tok = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
        self.tok.enable_truncation(256)
        self.tok.enable_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.net = ort.InferenceSession(os.path.join(d, "model.onnx"), opts)

    def __call__(self, texts: list[str], batch: int = 128) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch):
            enc = self.tok.encode_batch(texts[i : i + batch])
            ids = np.array([e.ids for e in enc])
            mask = np.array([e.attention_mask for e in enc])
            h = self.net.run(None, {"input_ids": ids, "attention_mask": mask,
                                    "token_type_ids": np.zeros_like(ids)})[0]
            v = (h * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
            out.append(v / np.linalg.norm(v, axis=1, keepdims=True))
        return np.concatenate(out).astype(np.float32)
