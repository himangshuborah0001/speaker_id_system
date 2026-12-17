"""
Vector storage for speaker embeddings, kept separate from relational
metadata as recommended in the design doc (section 5, Databases).

This wraps FAISS but exposes a small interface so Milvus/Qdrant/pgvector
can be substituted without touching calling code.
"""
from __future__ import annotations

import json
import os

import numpy as np


class VectorStore:
    """Minimal interface every backend implements."""

    def add(self, speaker_id: str, embedding: np.ndarray) -> None: ...
    def remove(self, speaker_id: str) -> None: ...
    def update(self, speaker_id: str, embedding: np.ndarray) -> None: ...
    def get_all(self) -> dict[str, np.ndarray]: ...
    def search(self, embedding: np.ndarray) -> tuple[str | None, float]: ...
    def save(self) -> None: ...


class FlatFileVectorStore(VectorStore):
    """
    Dependency-free vector store backed by a JSON file. Fine for a handful
    of enrolled speakers or local development. Swap in FaissVectorStore
    below once FAISS is installed and the enrolled-speaker count grows.
    """

    def __init__(self, path: str = "models/speaker_embeddings.json"):
        print("***** USING FLATFILE VECTOR STORE *****")
        self.path = path
        self._store: dict[str, list[float]] = {}
        if os.path.exists(path):
            with open(path) as f:
                self._store = json.load(f)

    def add(self, speaker_id: str, embedding: np.ndarray) -> None:
        self._store[speaker_id] = embedding.tolist()
        self.save()

    def update(self, speaker_id: str, embedding: np.ndarray) -> None:
        # Same operation as add() for a flat dict -- overwrite is idempotent
        # whether the key existed before or not.
        self._store[speaker_id] = embedding.tolist()
        self.save()

    def remove(self, speaker_id: str) -> None:
        self._store.pop(speaker_id, None)
        self.save()

    def get_all(self) -> dict[str, np.ndarray]:
        return {k: np.array(v, dtype=np.float32) for k, v in self._store.items()}
    
    def search(self, embedding: np.ndarray) -> tuple[str | None, float]:
        """
        Returns the most similar speaker_id and cosine similarity.
        Assumes embeddings are L2-normalized.
        """
        best_id = None
        best_score = -1.0
    
        query = embedding.astype(np.float32)
    
        for speaker_id, stored in self._store.items():
            stored = np.array(stored, dtype=np.float32)
    
            score = float(np.dot(query, stored))
    
            if score > best_score:
                best_score = score
                best_id = speaker_id
    
        return best_id, best_score
    
    def save(self) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "w") as f:
            json.dump(self._store, f)


class FaissVectorStore(VectorStore):
    """Production-oriented backend for large enrolled-speaker populations."""

    def __init__(self, dim: int, index_path: str = "models/speaker_index.faiss",
                 ids_path: str = "models/speaker_ids.json"):
        import faiss  # optional heavy dependency
        import logging

        print("***** USING FAISS VECTOR STORE *****")

        self.faiss = faiss
        self.dim = dim
        self.index_path = index_path
        self.ids_path = ids_path
        self.ids: list[str] = []

        if os.path.exists(index_path) and os.path.exists(ids_path):
            loaded_index = faiss.read_index(index_path)
            if loaded_index.d != dim:
                # Stale index from a previous embedder with a different
                # dimension (e.g. switching between the dev fallback and
                # ECAPA). Rebuilding from scratch is safer than crashing on
                # the first add() -- but it does mean previously enrolled
                # speakers are gone and will need to be re-enrolled against
                # the current embedder.
                print(f"***** STALE FAISS INDEX: on-disk dim={loaded_index.d} but "
                      f"current embedder dim={dim}; rebuilding fresh index *****")
                logging.getLogger("vector_store").warning(
                    "FAISS index at %s has dim=%d but current embedder produces dim=%d; "
                    "rebuilding a fresh index (previously enrolled speakers will need "
                    "to be re-enrolled).", index_path, loaded_index.d, dim
                )
                self.index = faiss.IndexFlatIP(dim)
            else:
                self.index = loaded_index
                with open(ids_path) as f:
                    self.ids = json.load(f)
        else:
            self.index = faiss.IndexFlatIP(dim)  # inner product == cosine on normalized vectors

    def add(self, speaker_id: str, embedding: np.ndarray) -> None:
        self.index.add(embedding.reshape(1, -1).astype(np.float32))
        print("\n===== FAISS ADD =====")
        print("Speaker:", speaker_id)
        print("Dimension:", embedding.shape)
        print("Norm:", np.linalg.norm(embedding))
        print("=====================\n") 
        self.ids.append(speaker_id)
        self.save()

    def remove(self, speaker_id: str) -> None:
        # IndexFlatIP has no native delete; rebuild the index without the target id.
        keep = [i for i, sid in enumerate(self.ids) if sid != speaker_id]
        vectors = np.stack([self.index.reconstruct(i) for i in keep]) if keep else np.zeros((0, self.dim), dtype=np.float32)
        self.index = self.faiss.IndexFlatIP(self.dim)
        if len(vectors):
            self.index.add(vectors)
        self.ids = [self.ids[i] for i in keep]
        self.save()

    def update(self, speaker_id: str, embedding: np.ndarray) -> None:
        # IndexFlatIP has no in-place vector update either -- remove the old
        # entry (if present) and add the new one. remove() already
        # no-ops safely if speaker_id isn't found.
        self.remove(speaker_id)
        self.add(speaker_id, embedding)

    def get_all(self) -> dict[str, np.ndarray]:
        return {sid: self.index.reconstruct(i) for i, sid in enumerate(self.ids)}
    
    def search(self, embedding: np.ndarray) -> tuple[str | None, float]:
         """
         Returns the closest speaker and cosine similarity.
         Assumes embeddings are already L2-normalized.
         """
     
         if self.index.ntotal == 0:
             return None, -1.0
     
         query = embedding.reshape(1, -1).astype(np.float32)
     
         scores, indices = self.index.search(query, 1)
     
         idx = int(indices[0][0])
     
         if idx < 0:
             return None, -1.0
     
         return self.ids[idx], float(scores[0][0])
     
    def save(self) -> None:
        os.makedirs(os.path.dirname(self.index_path) or ".", exist_ok=True)
        self.faiss.write_index(self.index, self.index_path)
        with open(self.ids_path, "w") as f:
            json.dump(self.ids, f)


def get_vector_store(backend: str = "flatfile", **kwargs) -> VectorStore:
    if backend == "faiss":
        return FaissVectorStore(**kwargs)

    return FlatFileVectorStore()