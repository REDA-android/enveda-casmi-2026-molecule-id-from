"""
Spectral Embedding Extractor inspired by DreaMS (pluskal-lab/DreaMS).
Produces L2-normalized multi-resolution spectral embeddings (fragment bins + neutral-loss bins)
for fast cosine similarity scoring across test/train MS/MS spectra.
"""

from pathlib import Path
from typing import Sequence
import numpy as np
import pandas as pd


class DreaMSSpectralEmbedder:
    """
    Multi-resolution MS/MS spectral embedder combining:
    - Fragment m/z representation (0..1000 Da, 0.5 Da bins -> 2000 dims)
    - Neutral-loss (precursor_mz - fragment_mz) representation (0..500 Da, 0.5 Da bins -> 1000 dims)
    - Sqrt intensity scaling + L2 normalization for fast dot-product cosine similarity.
    """

    def __init__(self, max_mz: float = 1000.0, max_nl: float = 500.0, bin_size: float = 0.5):
        self.max_mz = max_mz
        self.max_nl = max_nl
        self.bin_size = bin_size
        self.n_mz = int(max_mz / bin_size)
        self.n_nl = int(max_nl / bin_size)
        self.dim = self.n_mz + self.n_nl

    def encode_spectrum(
        self,
        precursor_mz: float,
        mzs: Sequence[float],
        intensities: Sequence[float],
    ) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for mz, inten in zip(mzs, intensities):
            mz_f = float(mz)
            val = np.sqrt(max(float(inten), 0.0))
            if 0.0 <= mz_f < self.max_mz:
                idx = int(mz_f / self.bin_size)
                if val > vec[idx]:
                    vec[idx] = val
            nl = float(precursor_mz) - mz_f
            if 0.0 <= nl < self.max_nl:
                nl_idx = self.n_mz + int(nl / self.bin_size)
                if val > vec[nl_idx]:
                    vec[nl_idx] = val
        norm = np.linalg.norm(vec)
        if norm > 1e-8:
            vec /= norm
        return vec

    def encode_dataframe(self, df: pd.DataFrame) -> np.ndarray:
        embs = [
            self.encode_spectrum(row.precursor_mz, row.ms2_mzs, row.ms2_normalized_intensities)
            for row in df.itertuples(index=False)
        ]
        return np.vstack(embs) if embs else np.empty((0, self.dim), dtype=np.float32)


if __name__ == "__main__":
    test_path = Path("data/raw/test.parquet")
    df = pd.read_parquet(test_path)
    embedder = DreaMSSpectralEmbedder()
    embs = embedder.encode_dataframe(df)
    print(f"Encoded {len(df)} test spectra into shape {embs.shape}, dtype={embs.dtype}")
    assert embs.shape == (len(df), embedder.dim)
    # Self-similarity check on first 10 spectra
    sim = embs[:10] @ embs[:10].T
    diag_min = float(np.diag(sim).min())
    print(f"Self-cosine diag min: {diag_min:.4f}")
    assert diag_min > 0.99
    print("dreams_embedder.py verification PASSED!")
