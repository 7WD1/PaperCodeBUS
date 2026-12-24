"""PaperCodeBUS: Dual-Duty Electric Bus Planning and DAG-MOEA Reference Implementation.

Accompanying code for:
"Idle layovers, active chargers: Coordinating passenger service and mobile energy delivery
with dual-duty electric buses"
(Transportation Research Part C: Emerging Technologies, TRC-26-03361).
"""

from .allocator import (
    ActiveClaim,
    AllocatorMode,
    PriorityKeyMode,
    PriorityMode,
    allocate_site_slot,
    jain_fairness_index,
    priority_key,
)
from .city_baselines import (
    ALNSBaseline,
    CITY_BASELINE_REGISTRY,
    DDQNBaseline,
    GARPBaseline,
    MOEADBaseline,
    MOPSOBaseline,
    NSGA3Baseline,
    SPEA2SDEBaseline,
)
from .evaluator import ChronologicalEvaluator, EvaluationResult
from .instances import (
    ChargingRequest,
    ProblemInstance,
    generate_city_instance,
    generate_exact_instance,
    generate_ningbo_measured_instance,
    generate_synthetic_instance,
)
from .metrics import hypervolume_3d, igd, nondominated_mask, pooled_normalize
from .operators import deduplicate_proposal, power_mutation
from .scalarization import (
    compute_neighborhoods,
    das_dennis_directions,
    recenter_interior_directions,
    scalarize_tchebycheff,
)
from .selector import BaseOperatorSelector, DuelingNeuralSelector, SelectorConfig, build_selector
from .solver import DAGMOEA, DAGMOEAConfig

__all__ = [
    "ActiveClaim",
    "AllocatorMode",
    "PriorityKeyMode",
    "PriorityMode",
    "allocate_site_slot",
    "jain_fairness_index",
    "priority_key",
    "ChargingRequest",
    "ProblemInstance",
    "generate_synthetic_instance",
    "generate_city_instance",
    "generate_ningbo_measured_instance",
    "generate_exact_instance",
    "hypervolume_3d",
    "igd",
    "nondominated_mask",
    "pooled_normalize",
    "power_mutation",
    "deduplicate_proposal",
    "ChronologicalEvaluator",
    "EvaluationResult",
    "compute_neighborhoods",
    "das_dennis_directions",
    "recenter_interior_directions",
    "scalarize_tchebycheff",
    "BaseOperatorSelector",
    "DuelingNeuralSelector",
    "SelectorConfig",
    "build_selector",
    "DAGMOEA",
    "DAGMOEAConfig",
    "NSGA3Baseline",
    "MOEADBaseline",
    "SPEA2SDEBaseline",
    "MOPSOBaseline",
    "ALNSBaseline",
    "DDQNBaseline",
    "GARPBaseline",
    "CITY_BASELINE_REGISTRY",
]
