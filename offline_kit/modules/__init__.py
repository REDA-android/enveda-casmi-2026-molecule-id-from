"""Standalone offline skill modules (zero network calls)."""
from .adduct_physics import (
    adduct_ppm_error,
    formula_exact_mass,
    load_adduct_catalogue,
    neutral_mass_from_adduct,
    normalize_adduct_name,
    precursor_mz_from_neutral,
)
from .analogue_transfer import scan_extlib_exact_and_analogues, score_candidates_by_analogues
from .intrinsic_chemistry import (
    ertl_np_and_sa,
    formula_rdbe_and_np_elem,
    ionizable_polarity_score,
    score_candidate_intrinsic,
)
from .magma_scorer import init_magma_engine, score_mol_magma_asymmetric
from .neutral_loss import load_neutral_loss_atlas, score_neutral_loss_specificity
from .smiles_validation import canonicalize_and_key, validate_and_dedup_top25
from .spectral_coverage import compute_asymmetric_coverage
from .spectrum_prep import greedy_modified_cosine, preprocess_ms2_peaks
from .tanimoto_consensus import calibrate_intra_query, compute_intra_query_features, tanimoto_consensus_rerank

__all__ = [
    "adduct_ppm_error",
    "calibrate_intra_query",
    "canonicalize_and_key",
    "compute_asymmetric_coverage",
    "compute_intra_query_features",
    "ertl_np_and_sa",
    "formula_exact_mass",
    "formula_rdbe_and_np_elem",
    "greedy_modified_cosine",
    "init_magma_engine",
    "ionizable_polarity_score",
    "load_adduct_catalogue",
    "load_neutral_loss_atlas",
    "neutral_mass_from_adduct",
    "normalize_adduct_name",
    "precursor_mz_from_neutral",
    "preprocess_ms2_peaks",
    "scan_extlib_exact_and_analogues",
    "score_candidate_intrinsic",
    "score_candidates_by_analogues",
    "score_mol_magma_asymmetric",
    "score_neutral_loss_specificity",
    "tanimoto_consensus_rerank",
    "validate_and_dedup_top25",
]
