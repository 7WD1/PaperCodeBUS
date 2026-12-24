"""PaperCodeBUS: Dual-Duty Electric Bus Planning and DAG-MOEA Reference Implementation.

Accompanying code for:
"Coordinating passenger service and mobile energy delivery with dual-duty electric buses"
(Transportation Research Part C: Emerging Technologies, TRC-26-03361).
"""

from .allocator import (
    AllocatorMode,
    PriorityMode,
    priority_key,
    allocate_slot_energy,
    jain_fairness_index,
)
from .instances import ScenarioInstance, generate_synthetic_instance, generate_exact_instance
from .evaluator import ChronologicalEvaluator, EvalResult, project_offsets
from .scalarization import (
    SignedTchebycheff,
    das_dennis_directions,
    recenter_interior_directions,
)
from .selector import DuelingNeuralSelector, create_selector
from .solver import DAGMOEA, DAGMOEAConfig

__all__ = [
    "AllocatorMode",
    "PriorityMode",
    "priority_key",
    "allocate_slot_energy",
    "jain_fairness_index",
    "ScenarioInstance",
    "generate_synthetic_instance",
    "generate_exact_instance",
    "ChronologicalEvaluator",
    "EvalResult",
    "project_offsets",
    "SignedTchebycheff",
    "das_dennis_directions",
    "recenter_interior_directions",
    "DuelingNeuralSelector",
    "create_selector",
    "DAGMOEA",
    "DAGMOEAConfig",
]
