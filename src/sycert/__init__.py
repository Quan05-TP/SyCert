"""SyCert & Frozen QIP-SR: Certified symbolic regression and Quotient-Invariant Pullback SR."""

from .baselines import run_gplearn, run_omp_elem, run_pyoperon, run_pyoperon_scaled
from .blind_suite import (
    load_blind_suite,
    load_scale_intervention_suite,
    sample_blind_task,
    sample_scale_intervention,
)
from .certified_search import CertifiedSymbolicSolver
from .proof_replay import sample_data, verify_certificate
from .qip_sr import compute_scale_equivariance, engine_sha256, solve_qip_sr
from .scip_policy import (
    DefaultPolicy,
    GBDTProofPolicy,
    HeuristicTypePolicy,
    LLMBranchOnlyPolicy,
    LLMJointProofController,
    MockBackend,
    ProofActionValidator,
    ShuffledPlaceboPolicy,
    policy_replay,
)
from .sr_metrics import (
    calc_official_acc_tau,
    calc_official_nmse,
    calc_pointwise_coverage_tau,
    normalized_edit_distance,
    srsd_official_ned,
    srsd_official_ned_detail,
    symbolic_equivalence_check,
)
from .structural_decomp import StructuralDecompOracle, solve_structural_decomp
from .typed_grammar import GrammarDAG, canonicalize_ast, reachable_typed_states
from .weak_qip_ode import (
    build_disjoint_weak_matrices,
    evaluate_ode_generalization,
    solve_ode_pysindy,
    solve_ode_weak_qip,
)

__all__ = [
    "CertifiedSymbolicSolver",
    "DefaultPolicy",
    "GBDTProofPolicy",
    "GrammarDAG",
    "HeuristicTypePolicy",
    "LLMBranchOnlyPolicy",
    "LLMJointProofController",
    "MockBackend",
    "ProofActionValidator",
    "ShuffledPlaceboPolicy",
    "StructuralDecompOracle",
    "build_disjoint_weak_matrices",
    "calc_official_acc_tau",
    "calc_official_nmse",
    "canonicalize_ast",
    "engine_sha256",
    "evaluate_ode_generalization",
    "load_blind_suite",
    "normalized_edit_distance",
    "policy_replay",
    "reachable_typed_states",
    "run_gplearn",
    "run_omp_elem",
    "run_pyoperon",
    "run_pyoperon_scaled",
    "sample_blind_task",
    "sample_data",
    "solve_ode_pysindy",
    "solve_ode_weak_qip",
    "solve_qip_sr",
    "solve_structural_decomp",
    "srsd_official_ned",
    "symbolic_equivalence_check",
    "verify_certificate",
]

__version__ = "2.1.0"
