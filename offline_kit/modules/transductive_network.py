"""Offline Transductive Test-Time Molecular Networking (Pillar 3B, 100% Unsupervised).

Constructs a sparse spectrum-to-spectrum modified-cosine similarity graph across the test batch
itself using an O(1) dual inverted index (direct fragment peaks 0.025 Da + neutral losses 0.025 Da),
then propagates structural confidence from neighboring test spectra's top unsupervised candidate
predictions via Morgan-2048 Tanimoto similarity. Strictly zero ground-truth labels, zero network calls.
"""
from __future__ import annotations

import time
from collections import defaultdict
from typing import Any

import numpy as np

from .spectrum_prep import greedy_modified_cosine


def build_test_molecular_network(
    q_table: list[tuple[str, str, str, float, np.ndarray, np.ndarray, np.ndarray]],
    min_mod_cos: float = 0.70,
    min_matched_peaks: int = 4,
    max_dmz_da: float = 80.0,
    tol_da: float = 0.015,
    top_k_neighbors: int = 8,
    time_budget_s: float = 60.0,
) -> dict[str, list[tuple[str, float, int]]]:
    """Build sparse test-vs-test modified-cosine graph across all spectra in `q_table`.

    Each entry in `q_table` is `(mid, q_pol, q_add, q_pmz_corr, qm, qit, q_top8_mzs)`.
    Returns `neighbors[mid_i] = [(mid_j, mod_cos, n_matched), ...]` sorted descending by `mod_cos`.
    """
    t0 = time.time()
    n_q = len(q_table)
    if n_q < 2:
        return {}

    bin_scale = 40.0  # 0.025 Da bin
    peak_idx: dict[tuple[str, int], list[int]] = defaultdict(list)
    nl_idx: dict[tuple[str, int], list[int]] = defaultdict(list)

    for qi, (mid, q_pol, _, q_pmz_c, _, _, q_top8) in enumerate(q_table):
        seen_p, seen_n = set(), set()
        for mz_v in q_top8[:6]:
            pb = int(round(float(mz_v) * bin_scale))
            for db in (-1, 0, 1):
                if (pb + db) not in seen_p:
                    seen_p.add(pb + db)
                    peak_idx[(q_pol, pb + db)].append(qi)
            nl_v = float(q_pmz_c) - float(mz_v)
            if nl_v > 10.0:
                nb = int(round(nl_v * bin_scale))
                for db in (-1, 0, 1):
                    if (nb + db) not in seen_n:
                        seen_n.add(nb + db)
                        nl_idx[(q_pol, nb + db)].append(qi)

    # Probe candidate pairs (qi < qj) sharing >= 2 direct or neutral-loss bins
    edge_map: dict[str, dict[str, tuple[float, int]]] = defaultdict(dict)
    for qi in range(n_q):
        if (qi & 63) == 0 and (time.time() - t0) > time_budget_s:
            break
        mid_i, pol_i, _, pmz_i, qm_i, qit_i, top8_i = q_table[qi]
        if len(qm_i) < min_matched_peaks:
            continue
        hit_cnt: dict[int, int] = {}
        for mz_v in top8_i[:6]:
            plist = peak_idx.get((pol_i, int(round(float(mz_v) * bin_scale))))
            if plist:
                for qj in plist:
                    if qj > qi:
                        hit_cnt[qj] = hit_cnt.get(qj, 0) + 1
            nl_v = float(pmz_i) - float(mz_v)
            if nl_v > 10.0:
                nlist = nl_idx.get((pol_i, int(round(nl_v * bin_scale))))
                if nlist:
                    for qj in nlist:
                        if qj > qi:
                            hit_cnt[qj] = hit_cnt.get(qj, 0) + 1

        for qj, cnt in hit_cnt.items():
            if cnt < 2:
                continue
            mid_j, pol_j, _, pmz_j, qm_j, qit_j, _ = q_table[qj]
            if mid_j == mid_i or pol_j != pol_i:
                continue
            if abs(float(pmz_i) - float(pmz_j)) > max_dmz_da:
                continue
            if len(qm_j) < min_matched_peaks:
                continue
            cos_v, n_m = greedy_modified_cosine(
                qm_i, qit_i, qm_j, qit_j,
                mass_shift=(float(pmz_i) - float(pmz_j)),
                tol_da=tol_da,
            )
            if cos_v >= min_mod_cos and n_m >= min_matched_peaks:
                prev_ij = edge_map[mid_i].get(mid_j)
                if prev_ij is None or cos_v > prev_ij[0]:
                    edge_map[mid_i][mid_j] = (float(cos_v), int(n_m))
                    edge_map[mid_j][mid_i] = (float(cos_v), int(n_m))

    neighbors: dict[str, list[tuple[str, float, int]]] = {}
    for mid_k, nbrs in edge_map.items():
        ranked = sorted(
            ((nm_k, sc_v, nm_c) for nm_k, (sc_v, nm_c) in nbrs.items()),
            key=lambda x: (-x[1], -x[2], x[0]),
        )[:top_k_neighbors]
        if ranked:
            neighbors[mid_k] = ranked
    return neighbors


def propagate_network_consensus(
    mid: str,
    cand_smiles: list[str],
    neighbors: dict[str, list[tuple[str, float, int]]],
    top_preds_by_mid: dict[str, list[str]],
    conf_by_mid: dict[str, float] | None = None,
    rank_weights: tuple[float, ...] = (1.0, 0.55, 0.30),
    fp_cache: dict[str, Any] | None = None,
    kernel_power: float = 2.0,
) -> np.ndarray:
    """Propagate unsupervised structural consensus from molecular-network neighbors to `cand_smiles`."""
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    n = len(cand_smiles)
    out = np.zeros(n, dtype=np.float64)
    nbr_list = neighbors.get(str(mid), [])
    if n == 0 or not nbr_list:
        return out

    mgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    cache = fp_cache if fp_cache is not None else {}

    def _get_fp(sm: str):
        if sm in cache:
            return cache[sm]
        m = Chem.MolFromSmiles(sm)
        fp = mgen.GetFingerprint(m) if m is not None else None
        cache[sm] = fp
        return fp

    # Pre-collect neighbor reference (effective_weight, fp) tuples using sharpened congener kernel
    nbr_refs = []
    kp = max(1.0, float(kernel_power))
    for item in nbr_list:
        nbr_mid = str(item[0])
        mod_cos = max(0.0, float(item[1]))
        preds = top_preds_by_mid.get(nbr_mid, [])
        if not preds:
            continue
        w_conf = float(conf_by_mid.get(nbr_mid, 0.70)) if conf_by_mid is not None else 0.70
        w_cos = mod_cos ** kp
        for rk_i, sm_n in enumerate(preds[: len(rank_weights)]):
            nfp = _get_fp(sm_n)
            if nfp is not None:
                nbr_refs.append((w_conf * w_cos * float(rank_weights[rk_i]), nfp))
    if not nbr_refs:
        return out

    for i, c_smi in enumerate(cand_smiles):
        cfp = _get_fp(c_smi)
        if cfp is None:
            continue
        top3 = [0.0, 0.0, 0.0]
        for w_eff, nfp in nbr_refs:
            v = w_eff * float(DataStructs.TanimotoSimilarity(cfp, nfp))
            if v > top3[0]:
                top3[2] = top3[1]
                top3[1] = top3[0]
                top3[0] = v
            elif v > top3[1]:
                top3[2] = top3[1]
                top3[1] = v
            elif v > top3[2]:
                top3[2] = v
        # Blend strongest congener match with multi-neighbor consensus
        nz = [x for x in top3 if x > 0.0]
        out[i] = (0.70 * top3[0] + 0.30 * (sum(nz) / len(nz))) if nz else 0.0
    return out
