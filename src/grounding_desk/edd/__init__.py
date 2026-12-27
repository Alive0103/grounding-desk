"""Public exports for Grounding-Desk Evaluation-Driven Development (EDD) suite."""

from grounding_desk.edd.evaluator import (
    EDDEvaluationReport,
    EDDEvaluator,
    RoundEvaluationMetrics,
    ScenarioMultiTrialSummary,
    TrialVerdict,
    compute_pass_power_k,
)
from grounding_desk.edd.scenarios import (
    ALL_105_SCENARIOS,
    AdversarialScenario,
    InitialDBSetup,
    PersonaId,
    ScenarioTurn,
    TerminalDBAssertion,
    TurnModality,
    build_all_105_scenarios,
    get_scenario_by_id,
    get_scenarios_by_round,
)
from grounding_desk.edd.user_simulator import (
    AdversarialUserSimulator,
    PERSONA_PROFILES,
    PersonaProfile,
    ScenarioRunTrace,
    SimulatedTurnRecord,
)

__all__ = [
    "ALL_105_SCENARIOS",
    "AdversarialScenario",
    "AdversarialUserSimulator",
    "EDDEvaluationReport",
    "EDDEvaluator",
    "InitialDBSetup",
    "PERSONA_PROFILES",
    "PersonaId",
    "PersonaProfile",
    "RoundEvaluationMetrics",
    "ScenarioMultiTrialSummary",
    "ScenarioRunTrace",
    "ScenarioTurn",
    "SimulatedTurnRecord",
    "TerminalDBAssertion",
    "TrialVerdict",
    "TurnModality",
    "build_all_105_scenarios",
    "compute_pass_power_k",
    "get_scenario_by_id",
    "get_scenarios_by_round",
]
