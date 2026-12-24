"""Bounded process-local cache of exact text-embedding BATCHES, never answers."""
from collections import OrderedDict

import numpy as np


class CachedTextEncoder:
    """Delegate model operations; cache only immutable arrays by exact text batch.

    Kept per encoder instance (so model identity/device cannot be mixed).
    LRU max entries and vector bytes; no persistent cache or answer IDs.
    Each call returns a copy, so callers cannot mutate cached embeddings.
    """

    def __init__(self, encoder, max_entries=256, max_bytes=8*1024*1024):
        if max_entries<1 or max_bytes<1:
            raise ValueError("Positive cache limits required")
        self.encoder=encoder
        self.max_entries=max_entries
        self.max_bytes=max_bytes
        self._cache=OrderedDict()
        self._bytes=0
        self.hits=0;self.misses=0;self.evictions=0

    def __getattr__(self,name):
        return getattr(self.encoder,name)

    def encode_text(self,texts):
        key=tuple(texts)
        if key in self._cache:
            self.hits+=1
            self._cache.move_to_end(key)
            return self._cache[key].copy()
        self.misses+=1
        arr=np.asarray(self.encoder.encode_text(list(key)),dtype=np.float32)
        if arr.nbytes<=self.max_bytes:
            while self._cache and (len(self._cache)>=self.max_entries or
                                    self._bytes+arr.nbytes>self.max_bytes):
                _,v=self._cache.popitem(last=False)
                self._bytes-=v.nbytes;self.evictions+=1
            self._cache[key]=arr.copy()
            self._bytes+=arr.nbytes
        return arr

    def cache_info(self):
        return {"hits":self.hits,"misses":self.misses,"evictions":self.evictions,
                "entries":len(self._cache),"embedding_bytes":self._bytes,
                "max_entries":self.max_entries,"max_embedding_bytes":self.max_bytes}

    def clear(self):
        self._cache.clear();self._bytes=0;self.hits=self.misses=self.evictions=0
