"""Test doubles shared by test modules."""
import zlib

import numpy as np


class FakeEncoder:
    """Hashed bag of words, so tests never load the real model."""

    def encode(self, texts, **_):
        out = np.zeros((len(texts), 32), dtype=np.float32)
        for i, text in enumerate(texts):
            for word in text.lower().split():
                out[i, zlib.crc32(word.encode()) % 32] += 1
        return out + 1e-6
