"""Offline stand-in for NVIDIAEmbeddings (testing only): hashed word/char features."""
import hashlib
import re

import numpy as np
from langchain_core.embeddings import Embeddings


class FakeEmbeddings(Embeddings):
    dim = 512

    def _v(self, s):
        toks = re.findall(r"[a-z0-9.]+", s.lower())
        v = np.zeros(self.dim)
        for t in toks + [t[i:i + 4] for t in toks for i in range(max(1, len(t) - 3))]:
            h = int(hashlib.md5(t.encode()).hexdigest(), 16)
            v[h % self.dim] += 1 if h & 1 else -1
        return (v / (np.linalg.norm(v) + 1e-9)).tolist()

    def embed_documents(self, texts):
        return [self._v(t) for t in texts]

    def embed_query(self, text):
        return self._v(text)