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
from .typed_grammar import GrammarDAG, reachable_typed_states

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
    "policy_replay",
    "reachable_typed_states",
    "sample_data",
    "verify_certificate",
]

__version__ = "1.0.0"
