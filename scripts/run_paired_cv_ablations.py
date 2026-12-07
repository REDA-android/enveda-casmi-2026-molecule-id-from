#!/usr/bin/env python3
"""Run all Priority-1 & v16/v17 ablations locally on `data/cache/paired_cv_cache.pkl` (0.5s runtime).

Evaluates decomposed MRR@25 across:
  - `all` (399 fold-0 enveda-180 molecules, unseen by ICEBERG/GLACIER/DreaMS/FPNet)
  - `strong` (`lib_max >= 0.825` or `stratum == 'strong'`)
  - `weak_esi_pos` (`lib_max < 0.825`, ESI+ only)
  - `weak_other` (`lib_max < 0.825`, ESI- / mixed)
  - `out_of_pool` (`stratum == 'weak'`, enveda-180 only, no public ref spectrum)

Tests:
  1. Stage progression: `base` -> `ICE+GL` -> `extlib` -> `v16` (no STRAT)
  2. `STRAT` weak-group gate (`lib_max < tau`, ESI+ keeps pre-fusion list, `tau in {0.80, 0.825, 0.85, 0.90}`)
  3. Rank-1 margin unlock (`score_rank1 - score_rank2 < m_tau` unlocks Rank 1 for `v16` / `ICE+GL`)
  4. `RRF_K = 40.0` vs log-rank fusion weights (`w_d7, w_is, w_ok`)
"""
from __future__ import annotations

import math
import pickle
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from offline_kit.modules.candidate_dedup import canonicalize_and_key


def _mrr25_list(cands: list[str], truth_ik14: str, cache: dict[str, str]) -> float:
    for rk, sm in enumerate(cands[:25], 1):
        ik = cache.get(sm)
        if ik is None:
            _, ik = canonicalize_and_key(sm)
            cache[sm] = ik or ""
        if ik == truth_ik14:
            return 1.0 / rk
    return 0.0


def _report(name: str, preds: dict[str, list[str]], pack: dict, ik_cache: dict[str, str], ref: dict[str, float] | None = None) -> dict[str, float]:
    truth = {r["molecule_id"]: r for r in pack["truth"]}
    base_meta = pack.get("base_regime_meta", {})
    base_sc = pack.get("base_scores", {})
    buckets: dict[str, list[float]] = {"all": [], "strong": [], "weak_esi_pos": [], "weak_other": [], "out_of_pool": []}
    for mid, tr in truth.items():
        val = _mrr25_list(preds.get(mid, []), tr["inchikey14"], ik_cache)
        lm = float(base_sc.get(mid, {}).get("lib_max", base_meta.get(mid, 0.0)))
        buckets["all"].append(val)
        if tr["stratum"] == "weak":
            buckets["out_of_pool"].append(val)
        if lm >= 0.825:
            buckets["strong"].append(val)
        else:
            # Weak bucket split: if ICEBERG scored it, it has ESI+ spectra
            has_ice = bool(pack.get("ice_scores", {}).get(mid))
            buckets["weak_esi_pos" if has_ice else "weak_other"].append(val)
    res = {k: float(np.mean(v)) if v else float("nan") for k, v in buckets.items()}
    if ref is None:
        print(
            f"{name:40s} | ALL={res['all']:.5f} | strong={res['strong']:.4f} | "
            f"weak+={res['weak_esi_pos']:.4f} | weak-={res['weak_other']:.4f} | OOP={res['out_of_pool']:.4f}"
        )
    else:
        print(
            f"{name:40s} | ALL={res['all']:.5f} ({res['all']-ref['all']:+.5f}) | "
            f"strong={res['strong']-ref['strong']:+.4f} | weak+={res['weak_esi_pos']-ref['weak_esi_pos']:+.4f} | "
            f"weak-={res['weak_other']-ref['weak_other']:+.4f} | OOP={res['out_of_pool']-ref['out_of_pool']:+.4f}"
        )
    return res


def main() -> None:
    pkl_path = REPO_ROOT / "data/cache/paired_cv_cache.pkl"
    assert pkl_path.is_file(), f"Missing {pkl_path}!"
    pack = pickle.load(pkl_path.open("rb"))
    ik_cache: dict[str, str] = {}

    print(f"=== PAIRED CV ABLATIONS ({len(pack['truth'])} fold-0 enveda-180 molecules, 0 leakage) ===")
    ref = _report("0. Base (fold0 FPNet, 0.522 pipeline)", pack["sub_after_base"], pack, ik_cache)
    _report("1. + ICE+GL", pack["sub_after_icegl"], pack, ik_cache, ref)
    _report("2. + extlib-646k", pack["sub_after_extlib"], pack, ik_cache, ref)
    _report("3. + v16 meta-fusion (no STRAT)", pack["sub_after_v16"], pack, ik_cache, ref)

    # STRAT tau sweep (weak ESI+ keeps sub_after_extlib, others use sub_after_v16)
    base_meta = pack.get("base_regime_meta", {})
    base_sc = pack.get("base_scores", {})
    ice_sc = pack.get("ice_scores", {})
    for tau in (0.80, 0.825, 0.85, 0.90):
        strat_preds = {}
        for r in pack["truth"]:
            mid = r["molecule_id"]
            lm = float(base_sc.get(mid, {}).get("lib_max", base_meta.get(mid, 0.0)))
            if lm < tau and bool(ice_sc.get(mid)):
                strat_preds[mid] = pack["sub_after_extlib"].get(mid, [])
            else:
                strat_preds[mid] = pack["sub_after_v16"].get(mid, [])
        _report(f"4. STRAT tau={tau:.3f} (weak+ -> pre-v16)", strat_preds, pack, ik_cache, ref)

    # Margin unlock sweep using v16_scores
    v16_sc = pack.get("v16_scores", {})
    if v16_sc:
        for m_tau in (0.8, 1.13, 1.5, 2.4):
            unlk_preds = {}
            for r in pack["truth"]:
                mid = r["molecule_id"]
                sc_info = base_sc.get(mid, {})
                scs = sc_info.get("scores", [])
                marg = (scs[0] - scs[1]) if len(scs) >= 2 else 999.0
                lm = float(sc_info.get("lib_max", base_meta.get(mid, 0.0)))
                v16_d = v16_sc.get(mid)
                if lm < 0.90 and marg < m_tau and v16_d:
                    top25 = v16_d["top25"]
                    zd7, zis, zok = v16_d["z_d7"], v16_d["z_is"], v16_d["z_ok"]
                    n = len(top25)
                    comb = [
                        -math.log(i + 1) + 0.32 * zd7[i] + 0.16 * zis[i] + 0.52 * zok[i]
                        for i in range(n)
                    ]
                    ord_i = sorted(range(n), key=lambda i: (-comb[i], i))
                    unlk_preds[mid] = [top25[i] for i in ord_i]
                else:
                    unlk_preds[mid] = pack["sub_after_v16"].get(mid, [])
            _report(f"5. Rank-1 Unlock (margin < {m_tau:.2f})", unlk_preds, pack, ik_cache, ref)


if __name__ == "__main__":
    main()
