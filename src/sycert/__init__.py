"""SyCert: Certified minimum depth and cross-sample loss bounds for symbolic regression."""

from .certified_search import CertifiedSymbolicSolver
from .proof_replay import sample_data, verify_certificate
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
from .qip_sycert import solve_qip_sycert
from .sr_metrics import normalized_edit_distance, symbolic_equivalence_check
from .structural_decomp import StructuralDecompOracle, solve_structural_decomp
from .typed_grammar import GrammarDAG, canonicalize_ast, reachable_typed_states
from .weak_sindy import (
    evaluate_ode_trajectory_r2,
    solve_ode_trajectory_fd_sindy,
    solve_ode_trajectory_weak_qip,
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
    "canonicalize_ast",
    "evaluate_ode_trajectory_r2",
    "normalized_edit_distance",
    "policy_replay",
    "reachable_typed_states",
    "sample_data",
    "solve_ode_trajectory_fd_sindy",
    "solve_ode_trajectory_weak_qip",
    "solve_qip_sycert",
    "solve_structural_decomp",
    "symbolic_equivalence_check",
    "verify_certificate",
]

__version__ = "2.0.0"
