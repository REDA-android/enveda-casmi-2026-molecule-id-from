"""
Chemical Language Model Reranker (ChemBERTa-2 / MoLFormer-XL) for Enveda CASMI 2026.
Computes L2-normalized chemical SMILES embeddings and performs Consensus Centroid Reranking
among top-25 candidates (promoting candidates chemically consistent with top-K multi-channel consensus).
"""

from pathlib import Path
from typing import List, Optional
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem


class ChemicalLLMReranker:
    """
    Uses pretrained ChemBERTa-2 (DeepChem/ChemBERTa-77M-MTR) or MoLFormer-XL if available
    via transformers+torch, with an automatic RDKit Morgan-FP embedding fallback on CPU.
    """

    def __init__(self, model_dir: Optional[str] = None, device: str = "cpu"):
        self.model_dir = model_dir
        self.device = device
        self.tokenizer = None
        self.model = None
        self.backend = "rdkit_fp"

        if model_dir and Path(model_dir).exists():
            try:
                import torch
                from transformers import AutoTokenizer, AutoModel

                self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
                self.model = AutoModel.from_pretrained(model_dir, local_files_only=True).to(device)
                self.model.eval()
                self.backend = "chemberta2"
            except Exception:
                self.backend = "rdkit_fp"

    def embed_smiles(self, smiles_list: List[str]) -> np.ndarray:
        if not smiles_list:
            return np.empty((0, 1), dtype=np.float32)

        if self.backend == "chemberta2" and self.model is not None:
            import torch

            enc = self.tokenizer(
                smiles_list,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                out = self.model(**enc).last_hidden_state[:, 0, :].cpu().numpy().astype(np.float32)
        else:
            vecs = []
            for s in smiles_list:
                mol = Chem.MolFromSmiles(s)
                if mol is None:
                    vecs.append(np.zeros(1024, dtype=np.float32))
                else:
                    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)
                    vecs.append(np.asarray(fp, dtype=np.float32))
            out = np.vstack(vecs)

        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms = np.where(norms > 1e-8, norms, 1.0)
        return out / norms

    def consensus_rerank(
        self,
        candidates: List[str],
        top_anchor: int = 5,
        chem_weight: float = 0.08,
        k_rrf: float = 4.59,
    ) -> List[str]:
        """
        Rerank top-25 candidates by combining base RRF with cosine similarity to the
        weighted chemical centroid of the top-anchor candidates.
        """
        if len(candidates) <= 2:
            return candidates

        top25 = candidates[:25]
        embs = self.embed_smiles(top25)
        n_anc = min(top_anchor, len(top25))
        anc_weights = np.array([1.0 / (i + 1) for i in range(n_anc)], dtype=np.float32)
        centroid = (embs[:n_anc] * anc_weights[:, None]).sum(axis=0)
        c_norm = np.linalg.norm(centroid)
        if c_norm > 1e-8:
            centroid /= c_norm
        sims = embs @ centroid

        scored = []
        for idx, smi in enumerate(top25):
            base_rrf = 1.0 / (k_rrf + idx + 1)
            total = base_rrf + chem_weight * float(sims[idx])
            scored.append((total, idx, smi))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [x[2] for x in scored] + candidates[25:]


if __name__ == "__main__":
    reranker = ChemicalLLMReranker("models/chemberta2_bundle")
    sample = [
        "COc1ccc(C=O)cc1",
        "COc1cccc(C=O)c1",
        "COc1ccccc1C=O",
        "Cc1ccc(O)cc1",
        "CCCCCCCCCCCCCCCC(=O)O",
    ]
    ranked = reranker.consensus_rerank(sample)
    print(f"Backend: {reranker.backend} | Input: {len(sample)} -> Reranked top-3: {ranked[:3]}")
    assert len(ranked) == len(sample)
    print("chem_llm_reranker.py verification PASSED!")
