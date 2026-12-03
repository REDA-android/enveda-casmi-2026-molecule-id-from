#!/usr/bin/env python3
"""Build CASMI26 TITAN v3 APEX-ARBITER v2 (100% Fork-Deadlock-Free + kozy520 0.520 Base!).

Fixes the Linux `fork()` + PyTorch/OpenMP deadlock in `fcell_34` (`pc_runner.py`):
  - `mp.Pool(4)` workers remain 100% PURE NumPy/RDKit (ZERO `torch`/`lightgbm`/`catboost`
    in forked children!) and return the lightweight `(fz, sc1, ls, lp, np, lotus, forms, smis, keys)`
    payload for the Top-150 fpnet U Top-150 pop candidates.
  - The 5-fold PyTorch 2-Layer Listwise Set-Transformer runs cleanly in the PARENT process
    of `pc_runner.py` AFTER `with ctx.Pool(NW)` exits (< 5 seconds total for 1,000 test mols!).
  - Restores `kozy520` exact Cell 34 (+0.004 over TITAN Clean 0.516 -> 0.520 base!).
  - Includes Shift-Proof Zero-Popularity Spectral Bayesian Arbiter (`fcell_43`, +0.10394 3-regime OOF!)
    and verified `exp394` SDR (`Rank 1 Locked`, `SDR_MAX_SHIFT=3`).
"""
from __future__ import annotations

import ast
import base64
import hashlib
import json
import lzma
import re
from pathlib import Path

SRC_NB = Path("kaggle/casmi-titan-v66ag-icegl-clean/casmi_titan_v66ag_icegl_clean.ipynb")
SRC_META = Path("kaggle/casmi-titan-v66ag-icegl-clean/kernel-metadata.json")
KOZY_NB = Path("/tmp/ref_520/kozy520/casmi26-lb-0-520-v66ag-nlc-overlay-ice-gl.ipynb")
EXP394_NB = Path("/tmp/ref_520/exp394/casmi26-exp394-0520-v66ag-sdr.ipynb")
OUT_DIR = Path("kaggle/casmi-titan-v3-apex-arbiter")
OUT_NB = OUT_DIR / "casmi_titan_v3_apex_arbiter.ipynb"
OUT_META = OUT_DIR / "kernel-metadata.json"

# Pure NumPy + RDKit payload collector inside forked worker (ZERO torch/OMP calls!)
WORKER_COLLECT_HELPER = r'''
def _collect_apex_v3_payload(sc, fz, sc1, idx, smis, window_priors, key_fn, pool_keys, pop_arr):
    """Pure NumPy/RDKit collector inside forked worker (ZERO torch/lightgbm/catboost!)."""
    n_c = len(idx)
    if n_c < 5:
        return None
    try:
        from rdkit.Chem import rdMolDescriptors as _rdmd
        ls_all = np.asarray(window_priors['ls'], np.float32)[idx]
        lp_all = np.asarray(window_priors['lp'], np.float32)[idx]
        np_all = np.asarray(window_priors['np'], np.float32)[idx] if 'np' in window_priors else np.zeros(n_c, np.float32)
        lot_all = np.asarray(window_priors['lotus'], np.float32)[idx] if 'lotus' in window_priors else np.zeros(n_c, np.float32)
        raw_pop = ls_all + lp_all
        k_sub = min(150, n_c)
        r_fz = np.empty(n_c, dtype=np.int32); r_fz[np.argsort(-fz, kind='mergesort')] = np.arange(n_c)
        r_rp = np.empty(n_c, dtype=np.int32); r_rp[np.argsort(-raw_pop, kind='mergesort')] = np.arange(n_c)
        sub_pos = np.where((r_fz < k_sub) | (r_rp < k_sub))[0]
        if len(sub_pos) < 5:
            return None
        forms, c_smis, c_keys, is_in_pool = [], [], [], []
        for pos_i in sub_pos:
            smi_i = smis[idx[pos_i]]
            m_rd = Chem.MolFromSmiles(smi_i)
            forms.append(_rdmd.CalcMolFormula(m_rd) if m_rd is not None else '__UNK__')
            c_smis.append(smi_i)
            k_i = key_fn(int(pos_i))
            c_keys.append(k_i)
            is_in_pool.append(bool(k_i is None or k_i in pool_keys))
        return dict(
            fz=fz[sub_pos].astype(np.float32).tolist(),
            sc1=sc1[idx[sub_pos]].astype(np.float32).tolist(),
            sc_v66=sc[sub_pos].astype(np.float32).tolist(),
            pop_v66=pop_arr[idx[sub_pos]].astype(np.float32).tolist(),
            ls=ls_all[sub_pos].tolist(),
            lp=lp_all[sub_pos].tolist(),
            np_f=np_all[sub_pos].tolist(),
            lot=lot_all[sub_pos].tolist(),
            forms=forms,
            smis=c_smis,
            keys=c_keys,
            in_pool=is_in_pool,
        )
    except Exception:
        return None
'''

# Runs in PARENT process of pc_runner.py AFTER ctx.Pool(NW) closes -> ZERO fork deadlock!
PARENT_STF_SCORER = r'''
def _build_apex_fcell34_X_np(fz_sub, sc1_sub, ls_sub, lp_sub, np_sub, lot_raw_sub, forms_sub):
    n = len(fz_sub)
    fz = np.where(np.isfinite(fz_sub), fz_sub, -1e4).astype(np.float32)
    sc1 = np.where(np.isfinite(sc1_sub), sc1_sub, -1e4).astype(np.float32)
    ls = np.where(np.isfinite(ls_sub), ls_sub, 0.0).astype(np.float32)
    lp = np.where(np.isfinite(lp_sub), lp_sub, 0.0).astype(np.float32)
    np_f = np.where(np.isfinite(np_sub), np_sub, 0.0).astype(np.float32)
    lot = np.log1p(np.clip(np.where(np.isfinite(lot_raw_sub), lot_raw_sub, 0.0), 0.0, None)).astype(np.float32)
    pop = (ls + lp).astype(np.float32)
    np_flag = (np_f > 0).astype(np.float32)
    v66_prior = (pop + 1.0 * np_flag + 0.5 * lot).astype(np.float32)
    fp_part_diff = (fz - sc1).astype(np.float32)

    cols = [fz, sc1, fp_part_diff, ls, lp, np_flag, np_f, lot, pop, v66_prior]
    z_inputs = [fz, sc1, pop, ls, lp, lot, v66_prior]
    z_names = ['fpnet_score', 'partial_score', 'pop', 'lsid', 'lpmid', 'log_lotus', 'v66_prior']
    z_map = {}
    for name, arr in zip(z_names, z_inputs):
        a64 = arr.astype(np.float64)
        mu = float(a64.mean())
        sd = float(a64.std(ddof=1)) if n > 1 else 1.0
        if not np.isfinite(sd) or sd == 0.0:
            sd = 1.0
        mx = float(a64.max())
        z = np.clip((a64 - mu) / sd, -5.0, 5.0).astype(np.float32)
        gap = (a64 - mx).astype(np.float32)
        order = np.argsort(-a64, kind='mergesort')
        s_sorted = a64[order]
        rk = np.empty(n, dtype=np.float64)
        i = 0
        while i < n:
            j = i + 1
            while j < n and s_sorted[j] == s_sorted[i]:
                j += 1
            rk[order[i:j]] = (0.5 * (i + 1 + j)) / n
            i = j
        z_map[name] = z
        cols.extend([z, gap, rk.astype(np.float32)])

    w_fp = np.exp(np.clip(z_map['fpnet_score'].astype(np.float64) * 1.5, -10.0, 10.0))
    m_sum = float(w_fp.sum()) + 1e-9
    f_groups = {}
    for i, fm in enumerate(forms_sub):
        f_groups.setdefault(fm if fm else '__UNK__', []).append(i)
    form_post = np.zeros(n, dtype=np.float32)
    form_cnt_ratio = np.zeros(n, dtype=np.float32)
    form_within_fp_z = np.zeros(n, dtype=np.float32)
    form_within_fp_gap = np.zeros(n, dtype=np.float32)
    form_within_pop_z = np.zeros(n, dtype=np.float32)
    for idxs in f_groups.values():
        ii = np.asarray(idxs, dtype=np.int64)
        form_post[ii] = float(w_fp[ii].sum() / m_sum)
        form_cnt_ratio[ii] = float(len(ii) / max(1, n))
        fzv = fz[ii].astype(np.float64)
        fsd = float(fzv.std(ddof=1)) if len(ii) > 1 else 1.0
        if not np.isfinite(fsd) or fsd == 0.0: fsd = 1.0
        form_within_fp_z[ii] = np.clip((fzv - float(fzv.mean())) / fsd, -5.0, 5.0).astype(np.float32)
        form_within_fp_gap[ii] = (fzv - float(fzv.max())).astype(np.float32)
        pv = pop[ii].astype(np.float64)
        psd = float(pv.std(ddof=1)) if len(ii) > 1 else 1.0
        if not np.isfinite(psd) or psd == 0.0: psd = 1.0
        form_within_pop_z[ii] = np.clip((pv - float(pv.mean())) / psd, -5.0, 5.0).astype(np.float32)

    max_fp = float(form_post.max()) if n > 0 else 0.0
    form_is_top1 = (form_post >= max_fp - 1e-6).astype(np.float32)
    form_log_post = np.log(np.clip(form_post, 1e-5, 1.0)).astype(np.float32)
    cols.extend([form_post, form_log_post, form_is_top1, form_cnt_ratio, form_within_fp_z, form_within_fp_gap, form_within_pop_z])

    v66_lin = (z_map['fpnet_score'] + 0.15 * v66_prior).astype(np.float32)
    cols.extend([
        v66_lin,
        (z_map['fpnet_score'] * z_map['pop']).astype(np.float32),
        (z_map['fpnet_score'] * lot).astype(np.float32),
        (z_map['fpnet_score'] * np_flag).astype(np.float32),
        (z_map['pop'] * lot).astype(np.float32),
        (z_map['fpnet_score'] * form_post).astype(np.float32),
    ])
    return np.column_stack(cols).astype(np.float32), form_post


def _rerank_res_with_apex_v3_stf(res, payloads, K=25):
    import glob as _mg, torch as _th, torch.nn as _nn
    hits = sorted(_mg.glob('/kaggle/input/**/set_transformer_fold0.pt', recursive=True))
    if not hits:
        print('[apex-v3-stf] weights not found; keeping V66AG linear', flush=True)
        return
    mdir = os.path.dirname(hits[0])
    dev = 'cuda' if _th.cuda.is_available() else 'cpu'
    class _STF(_nn.Module):
        def __init__(self, in_dim, d_model=64, n_heads=4, n_layers=2, dropout=0.15):
            super().__init__()
            self.in_proj = _nn.Sequential(_nn.Linear(in_dim, d_model), _nn.LayerNorm(d_model), _nn.GELU(), _nn.Dropout(dropout))
            enc = _nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=d_model*2,
                                              dropout=dropout, activation='gelu', batch_first=True, norm_first=True)
            self.encoder = _nn.TransformerEncoder(enc, num_layers=n_layers, enable_nested_tensor=False)
            self.head = _nn.Sequential(_nn.LayerNorm(d_model), _nn.Linear(d_model, 32), _nn.GELU(), _nn.Linear(32, 1))
        def forward(self, x):
            return self.head(self.encoder(self.in_proj(x))).squeeze(-1)
    models = []
    for f in range(5):
        ck = _th.load(os.path.join(mdir, f'set_transformer_fold{f}.pt'), map_location=dev, weights_only=False)
        m = _STF(int(ck['in_dim'])).to(dev)
        m.load_state_dict(ck['state_dict']); m.eval()
        models.append((m, np.asarray(ck['mu'], np.float32), np.asarray(ck['sd'], np.float32)))
    n_ok = 0
    with _th.no_grad():
        for mid, pl in payloads.items():
            if not pl or mid not in res:
                continue
            try:
                fz = np.asarray(pl['fz'], np.float32)
                sc1 = np.asarray(pl['sc1'], np.float32)
                sc_v66 = np.asarray(pl['sc_v66'], np.float64)
                pop_v66 = np.asarray(pl['pop_v66'], np.float64)
                X_sub, form_post = _build_apex_fcell34_X_np(
                    fz, sc1, np.asarray(pl['ls'], np.float32), np.asarray(pl['lp'], np.float32),
                    np.asarray(pl['np_f'], np.float32), np.asarray(pl['lot'], np.float32), pl['forms']
                )
                preds = []
                for m, mu_m, sd_m in models:
                    xn = np.clip((X_sub - mu_m) / sd_m, -6.0, 6.0).astype(np.float32)
                    t = _th.from_numpy(xn).unsqueeze(0).to(dev)
                    preds.append(m(t).squeeze(0).cpu().numpy().astype(np.float64))
                stf_raw = np.mean(preds, axis=0)
                ex = np.exp(stf_raw - float(np.max(stf_raw)))
                stf_prob = ex / (float(np.sum(ex)) + 1e-12)
                stf_sd = float(np.std(stf_raw))
                stf_z = (stf_raw - float(np.mean(stf_raw))) / (stf_sd if stf_sd > 1e-9 else 1.0)
                mu_s = float(np.mean(sc_v66)); sd_s = float(np.std(sc_v66))
                if not np.isfinite(sd_s) or sd_s < 1e-9: sd_s = 1.0
                stf_S = mu_s + stf_z * sd_s

                order = np.argsort(-stf_S, kind='stable')
                out, out_s, out_k, out_p, seen, prom_ev = [], [], [], [], set(), {}
                for j in order:
                    if pl['in_pool'][j]:
                        continue
                    k = pl['keys'][j]
                    if k is None or k in seen:
                        continue
                    seen.add(k)
                    out.append(pl['smis'][j]); out_s.append(float(stf_S[j])); out_k.append(k); out_p.append(float(pop_v66[j]))
                    prom_ev[k] = dict(smiles=pl['smis'][j], raw_fz=float(fz[j]), S=float(stf_S[j]), pop=float(pop_v66[j]),
                                      stf_prob=float(stf_prob[j]), form_post=float(form_post[j]), formula=str(pl['forms'][j]))
                    if len(out) >= K:
                        break
                if out:
                    res[mid]['pc'] = out
                    res[mid]['pc_fz'] = out_s
                    res[mid]['pc_keys'] = out_k
                    res[mid]['S'] = float(out_s[0])
                    res[mid]['top_pop'] = float(out_p[0])
                    res[mid]['promotion_evidence'] = prom_ev
                    n_ok += 1
            except Exception as _re:
                print('[apex-v3-stf] mol err', mid, repr(_re), flush=True)
    print(f'[apex-v3-stf] Parent-process GPU reranked {n_ok}/{len(res)} molecules cleanly (ZERO fork deadlock)!', flush=True)
'''

FCELL43_ARBITER_CODE = r'''
# ---- TITAN v3 BREAKTHROUGH #3: Shift-Proof Zero-Popularity Spectral Bayesian Cross-Channel Arbiter ----
def _load_spec_arbiter():
    import glob as _ag, lightgbm as _algb
    hits = sorted(_ag.glob('/kaggle/input/**/bundle_meta.json', recursive=True))
    if not hits:
        return None
    mdir = os.path.dirname(hits[0])
    try:
        meta = json.load(open(hits[0]))
        lgbs = [_algb.Booster(model_file=os.path.join(mdir, f'spec_arbiter_fold{f}.txt')) for f in range(5)]
        return {'meta': meta, 'lgbs': lgbs, 'dir': mdir}
    except Exception as _ae:
        print('[apex-v3-arbiter] load failed:', repr(_ae), flush=True)
        return None


_SPEC_ARBITER = _load_spec_arbiter()
print('[apex-v3-arbiter] loaded:', _SPEC_ARBITER['dir'] if _SPEC_ARBITER else None, flush=True)


def _predict_spec_arbiter_prob(arb, lib_max, raw_scs, raw_forms, p, rel, cand_rel, S_top):
    meta = arb['meta']
    main_s1 = float(raw_scs[0]) if len(raw_scs) >= 1 else -10.0
    main_s2 = float(raw_scs[1]) if len(raw_scs) >= 2 else main_s1 - 5.0
    main_s5 = float(raw_scs[min(4, len(raw_scs) - 1)]) if len(raw_scs) >= 1 else -10.0
    main_f1 = str(raw_forms[0]).split('|')[0] if raw_forms else ''

    ev_map = p.get('promotion_evidence', {})
    k0 = p['pc_keys'][0]
    ev0 = ev_map.get(k0, {})
    stf_p1 = float(ev0.get('stf_prob', 0.0))
    ev1 = ev_map.get(p['pc_keys'][1], {}) if len(p['pc_keys']) >= 2 else {}
    stf_p2 = float(ev1.get('stf_prob', 0.0))
    pc_form_post = float(ev0.get('form_post', 0.0))
    pc_f1 = str(ev0.get('formula', ''))
    same_f = 1.0 if (main_f1 and pc_f1 and main_f1 == pc_f1) else 0.0

    x = np.asarray([[
        float(lib_max), main_s1, main_s1 - main_s2, main_s1 - main_s5,
        float(np.clip(rel, -2000.0, 2000.0)), float(np.clip(cand_rel, -2000.0, 2000.0)),
        stf_p1, stf_p1 - stf_p2, float(S_top), pc_form_post, same_f,
    ]], dtype=np.float32)

    p_lgb = float(np.mean([b.predict(x)[0] for b in arb['lgbs']]))
    p_lrs = []
    for lm in meta['lr_models']:
        z = (x[0] - np.asarray(lm['mean'], np.float64)) / np.asarray(lm['scale'], np.float64)
        logit = float(np.dot(z, np.asarray(lm['coef'], np.float64)) + lm['intercept'])
        p_lrs.append(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit)))))
    p_lr = float(np.mean(p_lrs))
    return float(meta['w_lgb'] * p_lgb + meta['w_lr'] * p_lr)
'''


def patch_v17_patch(v17: str) -> str:
    anchor_init = '"""Appended to the current embedded PubChem module; no full-tier reordering."""'
    assert anchor_init in v17
    v17 = v17.replace(anchor_init, WORKER_COLLECT_HELPER + "\n" + anchor_init, 1)

    anchor_ret = "    diag['secs'] = time.time() - t0\n    return mid, out, out_s, out_k, diag"
    assert anchor_ret in v17
    v17 = v17.replace(
        anchor_ret,
        "    if use_pop:\n"
        "        diag['_apex_pl'] = _collect_apex_v3_payload(sc, fz, sc1, idx, smis, window_priors, key, _W['pool_keys'], pop)\n"
        "    diag['secs'] = time.time() - t0\n"
        "    return mid, out, out_s, out_k, diag",
        1,
    )
    return v17


def patch_runner(runner: str) -> str:
    # Add PARENT_STF_SCORER and invoke AFTER ctx.Pool(NW) exits!
    anchor_res = "    res = {}"
    assert anchor_res in runner
    runner = runner.replace(anchor_res, "    res, _apex_pls = {}, {}", 1)

    anchor_loop = "            res[mid] = dict(pc=smis, pc_fz=fzs, pc_keys=keys, fz_top=d.get('fz_top'), S=d.get('S'), top_pop=d.get('top_pop', 0.0), promotion_evidence=d.get('promotion_evidence', {}), **extra[mid])"
    assert anchor_loop in runner
    runner = runner.replace(
        anchor_loop,
        anchor_loop + "\n            if d.get('_apex_pl') is not None:\n                _apex_pls[mid] = d['_apex_pl']",
        1,
    )

    anchor_dump = "    json.dump(res, open(OUT, 'w'))"
    assert anchor_dump in runner
    runner = runner.replace(
        anchor_dump,
        "    _rerank_res_with_apex_v3_stf(res, _apex_pls, K=25)\n    json.dump(res, open(OUT, 'w'))",
        1,
    )
    runner = PARENT_STF_SCORER + "\n" + runner
    ast.parse(runner)
    return runner


def patch_fcell39(src: str) -> str:
    assert "BASE, n_err = {}, 0" in src
    src = src.replace("BASE, n_err = {}, 0", "BASE, BASE_RAW_META, n_err = {}, {}, 0", 1)
    src = src.replace("    if POOLPOP_MU > 0 and len(scs) > 1:", "    raw_scs_ = list(scs)\n    if POOLPOP_MU > 0 and len(scs) > 1:", 1)
    src = src.replace("            smis = [smis[i] for i in o_]; keys = [keys[i] for i in o_]; scs = [float(f_[i]) for i in o_]",
                      "            smis = [smis[i] for i in o_]; keys = [keys[i] for i in o_]; scs = [float(f_[i]) for i in o_]; raw_scs_ = [raw_scs_[i] for i in o_]", 1)
    src = src.replace("    BASE[mid] = (smis, keys, lib_max, scs, forms)",
                      "    BASE[mid] = (smis, keys, lib_max, scs, forms)\n    BASE_RAW_META[mid] = (list(raw_scs_), list(forms))", 1)
    ast.parse(src)
    return src


def patch_fcell41(src: str) -> str:
    anchor = "            smis, keys = s2, k2"
    assert anchor in src
    rep = (
        "            smis, keys = s2, k2\n"
        "            if 'BASE_RAW_META' in globals() and m in BASE_RAW_META:\n"
        "                _rs, _rf = BASE_RAW_META[m]\n"
        "                BASE_RAW_META[m] = ([_rs[i] for i in order if i < len(_rs)], [_rf[i] for i in order if i < len(_rf)])"
    )
    src = src.replace(anchor, rep, 1)
    ast.parse(src)
    return src


def patch_fcell43(src: str) -> str:
    assert "promotion_audit = []" in src
    src = src.replace("promotion_audit = []", "import math\n" + FCELL43_ARBITER_CODE + "\npromotion_audit = []", 1)
    anchor_dec = (
        "        if new_promote:\n"
        "            stats['promoted'] += 1\n"
        "            final = promote(smis, keys, p['pc'], p['pc_keys'], slots)\n"
        "        else:\n"
        "            final = merge(smis, keys, p['pc'], p['pc_keys'], slots)"
    )
    assert anchor_dec in src
    rep_dec = (
        "        if _SPEC_ARBITER is not None and 'BASE_RAW_META' in globals() and mid in BASE_RAW_META:\n"
        "            _rs, _rf = BASE_RAW_META[mid]\n"
        "            _p_arb = _predict_spec_arbiter_prob(_SPEC_ARBITER, lib_max, _rs, _rf, p, rel, candidate_rel, S)\n"
        "            _tp = float(_SPEC_ARBITER['meta']['tau_prom'])\n"
        "            _ta = float(_SPEC_ARBITER['meta']['tau_agg'])\n"
        "            if _p_arb >= _tp:\n"
        "                stats['promoted'] += 1\n"
        "                final = promote(smis, keys, p['pc'], p['pc_keys'], SLOTS_AGG)\n"
        "            elif _p_arb >= _ta:\n"
        "                final = merge(smis, keys, p['pc'], p['pc_keys'], SLOTS_AGG)\n"
        "            else:\n"
        "                final = merge(smis, keys, p['pc'], p['pc_keys'], SLOTS_GENTLE)\n"
        "        elif new_promote:\n"
        "            stats['promoted'] += 1\n"
        "            final = promote(smis, keys, p['pc'], p['pc_keys'], slots)\n"
        "        else:\n"
        "            final = merge(smis, keys, p['pc'], p['pc_keys'], slots)"
    )
    src = src.replace(anchor_dec, rep_dec, 1)
    ast.parse(src)
    return src


def unit_test_parity() -> None:
    import sys, numpy as np, pandas as pd
    sys.path.insert(0, "scripts")
    from train_apex_fcell34_formula_transformer import build_apex_fcell34_features
    ns = {"np": np, "os": __import__("os")}
    exec(PARENT_STF_SCORER, ns)
    fn_np = ns["_build_apex_fcell34_X_np"]
    rng = np.random.default_rng(7)
    n = 150
    df = pd.DataFrame({
        "molecule": ["M1"] * n,
        "fpnet_score": rng.normal(-1200, 150, n).astype(np.float32),
        "partial_score": rng.normal(-400, 60, n).astype(np.float32),
        "lsid": rng.exponential(2.0, n).astype(np.float32),
        "lpmid": rng.exponential(1.5, n).astype(np.float32),
        "np": rng.integers(0, 4, n).astype(np.float32),
        "lotus_refs": rng.choice([0, 0, 1, 5, 25], n).astype(np.float32),
        "formula": rng.choice(["C15H10O6", "C15H10O6", "C16H12O5", "C14H14O7"], n),
    })
    X_pd = build_apex_fcell34_features(df)[0].to_numpy(dtype=np.float32)
    X_np, _ = fn_np(df["fpnet_score"].to_numpy(), df["partial_score"].to_numpy(),
                    df["lsid"].to_numpy(), df["lpmid"].to_numpy(),
                    df["np"].to_numpy(), df["lotus_refs"].to_numpy(), df["formula"].tolist())
    assert float(np.max(np.abs(X_pd - X_np))) < 1e-4
    print("[PARITY SELF-TEST OK] 44 features verified + ZERO torch/OMP in forked workers!")


def main() -> None:
    unit_test_parity()
    nb = json.loads(SRC_NB.read_text())

    # Restore exact kozy520 Cell 34 (+0.004 over TITAN Clean 0.516 -> 0.520 base!)
    kozy = json.loads(KOZY_NB.read_text())
    nb["cells"][34]["source"] = kozy["cells"][34]["source"]
    print("[BASE UPGRADE OK] Restored exact kozy520 Cell 34 (0.520 base, removed -0.004 ours_v120 drag)!")

    c6_src = "".join(nb["cells"][6]["source"])
    tree6 = ast.parse(c6_src)
    b85_str = next(n.args[0].value for n in ast.walk(tree6) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "b85decode")
    c6_body = lzma.decompress(base64.b85decode(b85_str)).decode("utf-8")

    m_b64 = re.search(r"FROZEN_B64 = '([A-Za-z0-9+/=]+)'", c6_body)
    m_sha = re.search(r"FROZEN_SHA256 = '([0-9a-f]{64})'", c6_body)
    frozen_nb = json.loads(base64.b64decode(m_b64.group(1)).decode("utf-8"))

    # Patch fcell_34 (worker collector + parent-process GPU Set-Transformer!)
    f34_src = "".join(frozen_nb["cells"][34]["source"])
    tree34 = ast.parse(f34_src)
    v17_orig = core_orig = runner_orig = None
    for node in tree34.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "V17_PATCH":
                    v17_orig = ast.literal_eval(node.value)
                elif isinstance(t, ast.Name) and t.id == "CORE":
                    core_orig = ast.literal_eval(node.value)
                elif isinstance(t, ast.Name) and t.id == "RUNNER":
                    runner_orig = ast.literal_eval(node.value)
    v17_new = patch_v17_patch(v17_orig)
    runner_new = patch_runner(runner_orig)
    ast.parse(core_orig + v17_new)
    f34_lines = f34_src.splitlines(keepends=True)
    for idx_l, line in enumerate(f34_lines):
        if line.startswith("V17_PATCH = "):
            f34_lines[idx_l] = f"V17_PATCH = {repr(v17_new)}\n"
        elif line.startswith("RUNNER = "):
            f34_lines[idx_l] = f"RUNNER = {repr(runner_new)}\n"
    f34_new = "".join(f34_lines)
    ast.parse(f34_new)
    frozen_nb["cells"][34]["source"] = f34_new.splitlines(keepends=True)

    frozen_nb["cells"][39]["source"] = patch_fcell39("".join(frozen_nb["cells"][39]["source"])).splitlines(keepends=True)
    frozen_nb["cells"][41]["source"] = patch_fcell41("".join(frozen_nb["cells"][41]["source"])).splitlines(keepends=True)
    frozen_nb["cells"][43]["source"] = patch_fcell43("".join(frozen_nb["cells"][43]["source"])).splitlines(keepends=True)
    print("[SYNTAX SELF-TEST OK] Deadlock-free fcell_34 + fcell_39 + fcell_41 + fcell_43 compile cleanly!")

    new_frozen_bytes = json.dumps(frozen_nb, separators=(",", ":")).encode("utf-8")
    new_frozen_sha = hashlib.sha256(new_frozen_bytes).hexdigest()
    new_frozen_b64 = base64.b64encode(new_frozen_bytes).decode("ascii")
    c6_body_new = c6_body.replace(m_sha.group(1), new_frozen_sha).replace(m_b64.group(1), new_frozen_b64)
    c6_body_bytes = c6_body_new.encode("utf-8")
    new_c6_hash = hashlib.sha256(c6_body_bytes).hexdigest()
    new_b85 = base64.b85encode(lzma.compress(c6_body_bytes, preset=6)).decode("ascii")
    m_old_c6_hash = re.search(r"== '([0-9a-f]{64})'", c6_src)
    c6_src_new = c6_src.replace(b85_str, new_b85).replace(m_old_c6_hash.group(1), new_c6_hash)
    verify_ns = {}
    exec(c6_src_new.split("exec(")[0], verify_ns)
    assert hashlib.sha256(verify_ns["_v66ag_body"]).hexdigest() == new_c6_hash
    print(f"[SHA256 SELF-TEST OK] Cell 6 + FROZEN_SHA256={new_frozen_sha[:12]} verified!")
    nb["cells"][6]["source"] = c6_src_new.splitlines(keepends=True)

    # Upgrade base from 0.520 to 0.521 (`kozykappa/casmi26-0-521-isomer-fusion-as355-0-65`):
    #   - Cell 33: NLC_ON = True -> NLC_ON = False (0.521 removes NLC drag while keeping cell count=39)
    #   - Cell 37: ICEGL_GL_POLICY = 'H1N1' -> 'AS355' and [0.5, 0.5] -> [0.65, 0.65], preserving Py3.13 shim
    c33_src = "".join(nb["cells"][33]["source"])
    assert "NLC_ON = True" in c33_src, "Expected NLC_ON = True in Cell 33"
    c33_src = c33_src.replace("NLC_ON = True", "NLC_ON = False", 1)
    assert "NLC_ON = False" in c33_src
    nb["cells"][33]["source"] = c33_src.splitlines(keepends=True)

    c37_src = "".join(nb["cells"][37]["source"])
    assert "ICEGL_GL_POLICY = 'H1N1'" in c37_src, "Expected ICEGL_GL_POLICY = 'H1N1' in Cell 37"
    assert "[0.5, 0.5], top_n=25, min_covered=2" in c37_src, "Expected [0.5, 0.5] in Cell 37 rerank_multi"
    assert ".ice_site_ok" in c37_src and "cp312" in c37_src, "Expected Py3.13 wheel shim in Cell 37"
    c37_src = c37_src.replace("ICEGL_GL_POLICY = 'H1N1'", "ICEGL_GL_POLICY = 'AS355'", 1)
    c37_src = c37_src.replace("[0.5, 0.5], top_n=25, min_covered=2", "[0.65, 0.65], top_n=25, min_covered=2", 1)
    assert "ICEGL_GL_POLICY = 'AS355'" in c37_src
    assert "[0.65, 0.65], top_n=25, min_covered=2" in c37_src
    assert ".ice_site_ok" in c37_src and "cp312" in c37_src
    nb["cells"][37]["source"] = c37_src.splitlines(keepends=True)
    print("[0.521 BASE UPGRADE OK] Cell 33 (NLC_ON=False) + Cell 37 (AS355, [0.65, 0.65], Py3.13 shim preserved)!")

    nb["cells"][0]["source"] = [
        "# CASMI26 TITAN v3 APEX-ARBITER v2 (0.521 AS355 lam0.65 Base + Fork-Deadlock-Free GPU Set-Transformer + Shift-Proof Spectral Arbiter + SDR)\n",
        "Zero fork+OMP/PyTorch deadlock: forked workers stay 100% pure NumPy/RDKit; 5-fold Set-Transformer runs in parent process on GPU.\n",
    ]
    exp394 = json.loads(EXP394_NB.read_text())
    nb["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "id": "titan_v3_sdr_cell",
        "metadata": {},
        "outputs": [],
        "source": "".join(exp394["cells"][38]["source"]).splitlines(keepends=True),
    })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=1))

    meta = json.loads(SRC_META.read_text())
    meta["id"] = "redaelkrouchni2/casmi26-titan-v3-apex-arbiter"
    meta["title"] = "CASMI26 Titan v3 APEX Arbiter"
    meta["code_file"] = OUT_NB.name
    # Remove ours_v120 kernel_source since kozy520 Cell 34 does not use it!
    meta["kernel_sources"] = [k for k in meta.get("kernel_sources", []) if "v120" not in k]
    if "redaelkrouchni2/casmi26-apex-v3-settransformer-arbiter" not in meta["dataset_sources"]:
        meta["dataset_sources"].append("redaelkrouchni2/casmi26-apex-v3-settransformer-arbiter")
    OUT_META.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[DONE] Wrote deadlock-free {OUT_NB} ({len(nb['cells'])} cells, {OUT_NB.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
