"""Standalone offline skill modules (zero network calls)."""
from .adduct_physics import (
    adduct_ppm_error,
    formula_exact_mass,
    load_adduct_catalogue,
    neutral_mass_from_adduct,
    normalize_adduct_name,
    precursor_mz_from_neutral,
    score_adduct_chemical_prior,
)
from .analogue_transfer import (
    scan_extlib_exact_and_analogues,
    score_candidates_by_analogues,
    score_candidates_by_analogues_n12,
    score_candidates_core_tversky,
)
from .biochem_derivative import score_candidates_by_biochem_derivatives
from .contrastive_isomer_judge import score_contrastive_isomers
from .frag_evidence import compute_isotope_m2_match, score_bond_cleavage_evidence
from .intrinsic_chemistry import (
    coconut_lotus_membership,
    ertl_np_and_sa,
    formula_rdbe_and_np_elem,
    ionizable_polarity_score,
    load_coconut_lotus_lookup,
    score_candidate_intrinsic,
)
from .magma_scorer import init_magma_engine, score_mol_magma_asymmetric
from .neutral_loss import load_neutral_loss_atlas, score_neutral_loss_specificity
from .peak_diff_nl import extract_p2p_nl_obs, score_p2p_nl_diffs
from .rank_stability import (
    compute_family_rank_product,
    compute_rank_stability_features,
    compute_same_formula_isomer_consensus,
    support_gated_rerank,
)
from .smiles_validation import canonicalize_and_key, tautomer_metric_key, validate_and_dedup_top25
from .spectral_coverage import compute_asymmetric_coverage
from .spectrum_prep import (
    deisotope_ms2_peaks,
    detect_isotope_m2_signature,
    greedy_modified_cosine,
    merge_multi_ce_spectra,
    merge_multi_ce_with_repro,
    preprocess_ms2_peaks,
    spectral_entropy,
    spectral_entropy_similarity,
)
from .subformula_feasibility import (
    compute_formula_posterior,
    compute_multi_adduct_ppm_gauss,
    score_multi_ce_consistency,
    score_subformula_feasibility,
)
from .tanimoto_consensus import calibrate_intra_query, compute_intra_query_features, tanimoto_consensus_rerank
from .transductive_network import build_test_molecular_network, propagate_network_consensus

__all__ = [
    "adduct_ppm_error",
    "build_test_molecular_network",
    "calibrate_intra_query",
    "canonicalize_and_key",
    "coconut_lotus_membership",
    "compute_asymmetric_coverage",
    "compute_family_rank_product",
    "compute_formula_posterior",
    "compute_intra_query_features",
    "compute_isotope_m2_match",
    "compute_multi_adduct_ppm_gauss",
    "compute_rank_stability_features",
    "compute_same_formula_isomer_consensus",
    "deisotope_ms2_peaks",
    "detect_isotope_m2_signature",
    "ertl_np_and_sa",
    "extract_p2p_nl_obs",
    "formula_exact_mass",
    "formula_rdbe_and_np_elem",
    "greedy_modified_cosine",
    "init_magma_engine",
    "ionizable_polarity_score",
    "load_adduct_catalogue",
    "load_coconut_lotus_lookup",
    "load_neutral_loss_atlas",
    "merge_multi_ce_spectra",
    "merge_multi_ce_with_repro",
    "neutral_mass_from_adduct",
    "normalize_adduct_name",
    "precursor_mz_from_neutral",
    "preprocess_ms2_peaks",
    "propagate_network_consensus",
    "scan_extlib_exact_and_analogues",
    "score_adduct_chemical_prior",
    "score_bond_cleavage_evidence",
    "score_candidate_intrinsic",
    "score_candidates_by_analogues",
    "score_candidates_by_analogues_n12",
    "score_candidates_core_tversky",
    "score_candidates_by_biochem_derivatives",
    "score_contrastive_isomers",
    "score_mol_magma_asymmetric",
    "score_multi_ce_consistency",
    "score_neutral_loss_specificity",
    "score_p2p_nl_diffs",
    "score_subformula_feasibility",
    "spectral_entropy",
    "spectral_entropy_similarity",
    "support_gated_rerank",
    "tanimoto_consensus_rerank",
    "tautomer_metric_key",
    "validate_and_dedup_top25",
]
