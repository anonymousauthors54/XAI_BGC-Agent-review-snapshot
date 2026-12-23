"""Content-addressed sentence-embedding cache."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np


class EmbeddingCache:
    """Reuse identical encoded text without coupling runs to notebook state."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def get_or_compute(
        self,
        *,
        dataset: str,
        split: str,
        revision: str | None,
        model_name: str,
        texts: Sequence[str],
        encode: Callable[[Sequence[str]], np.ndarray],
    ) -> tuple[np.ndarray, str, bool]:
        """Return embeddings, cache digest, and whether an existing file was used."""
        digest = self._digest(revision, model_name, texts)
        cache_dir = self.root / dataset / split
        array_path = cache_dir / f"{digest}.npy"
        metadata_path = cache_dir / f"{digest}.json"
        if array_path.is_file() and metadata_path.is_file():
            embeddings = np.load(array_path, mmap_mode="r")
            if len(embeddings) != len(texts):
                raise ValueError(f"Corrupt embedding cache row count: {array_path}")
            return embeddings, digest, True

        cache_dir.mkdir(parents=True, exist_ok=True)
        embeddings = np.asarray(encode(texts))
        if embeddings.ndim != 2 or len(embeddings) != len(texts):
            raise ValueError("Encoder returned an invalid embedding matrix")
        self._atomic_save_array(array_path, embeddings)
        metadata = {
            "dataset": dataset,
            "split": split,
            "revision": revision,
            "model_name": model_name,
            "rows": len(texts),
            "dimensions": int(embeddings.shape[1]),
            "sha256": digest,
        }
        metadata_path.write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return embeddings, digest, False

    def load(self, dataset: str, digest: str) -> np.ndarray:
        """Load a cached matrix by its manifest digest."""
        matches = tuple((self.root / dataset).glob(f"*/{digest}.npy"))
        if len(matches) != 1:
            raise FileNotFoundError(
                f"Expected one embedding cache for {dataset}/{digest}, "
                f"found {len(matches)}"
            )
        return np.load(matches[0], mmap_mode="r")

    @staticmethod
    def _digest(
        revision: str | None,
        model_name: str,
        texts: Sequence[str],
    ) -> str:
        digest = hashlib.sha256()
        digest.update((revision or "unversioned").encode("utf-8"))
        digest.update(b"\0")
        digest.update(model_name.encode("utf-8"))
        for text in texts:
            digest.update(b"\0")
            digest.update(str(text).encode("utf-8"))
        return digest.hexdigest()

    @staticmethod
    def _atomic_save_array(path: Path, array: np.ndarray) -> None:
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
        )
        try:
            with os.fdopen(descriptor, "wb") as stream:
                np.save(stream, array)
            Path(temporary_name).replace(path)
        except BaseException:
            Path(temporary_name).unlink(missing_ok=True)
            raise
