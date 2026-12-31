"""Sprix SAGE: progress-aware routing for open agent-to-agent networks.

The module intentionally has no third-party runtime dependencies.  It combines
hard authorization constraints with contextual online learning, task-DAG role
assignment, and bounded beam search over candidate teams.
"""

from __future__ import annotations

import math
import random
from dataclasses import replace
from itertools import combinations
from typing import Iterable, Mapping

from sprix_learning import BetaBelief, OnlineSuccessModel
from sprix_types import (
    Agent,
    Bid,
    ExecutionOutcome,
    ExecutionState,
    Mode,
    Requirement,
    RouteDecision,
    RouterWeights,
    RoutingTrace,
    Task,
)
from sprix_types import DirectionEvidence as DirectionEvidence
from sprix_types import HumanDirection as HumanDirection


def _clip(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


class SAGERouter:
    """Contextual, progress-aware agent router with bounded team search."""

    STATE_SCHEMA_VERSION = 1

    def __init__(
        self,
        agents: Iterable[Agent],
        incumbent_id: str,
        *,
        weights: RouterWeights | None = None,
        max_collaborators: int = 2,
        beam_width: int = 8,
        assignment_beam_width: int = 4,
        candidate_limit: int | None = 12,
        cost_activation_fraction: float = 0.15,
        allow_degraded: bool = True,
        exploration: bool = False,
        seed: int = 7,
        success_model: OnlineSuccessModel | None = None,
    ) -> None:
        self.agents: dict[str, Agent] = {}
        duplicate_ids: set[str] = set()
        for agent in agents:
            if agent.agent_id in self.agents:
                duplicate_ids.add(agent.agent_id)
            self.agents[agent.agent_id] = agent
        if duplicate_ids:
            names = ", ".join(sorted(duplicate_ids))
            raise ValueError(f"agent IDs must be unique: {names}")
        if incumbent_id not in self.agents:
            raise ValueError("incumbent_id must identify a registered agent")
        if max_collaborators < 0 or beam_width <= 0 or assignment_beam_width <= 0:
            raise ValueError(
                "max_collaborators must be non-negative and beam widths positive"
            )
        if candidate_limit is not None and candidate_limit <= 0:
            raise ValueError("candidate_limit must be positive or None")
        if not 0 <= cost_activation_fraction <= 1:
            raise ValueError("cost_activation_fraction must be in [0, 1]")
        self.incumbent_id = incumbent_id
        self.weights = weights or RouterWeights()
        self.max_collaborators = max_collaborators
        self.beam_width = beam_width
        self.assignment_beam_width = assignment_beam_width
        self.candidate_limit = candidate_limit
        self.cost_activation_fraction = cost_activation_fraction
        self.allow_degraded = allow_degraded
        self.exploration = exploration
        self.rng = random.Random(seed)
        self.reliability = {agent_id: BetaBelief() for agent_id in self.agents}
        self.skill_reliability: dict[tuple[str, str], BetaBelief] = {}
        self.synergy: dict[tuple[str, str], BetaBelief] = {}
        self.cost_fidelity = {agent_id: BetaBelief() for agent_id in self.agents}
        self.latency_fidelity = {agent_id: BetaBelief() for agent_id in self.agents}
        self.success_model = success_model or OnlineSuccessModel()
        self._draw_cache: dict[tuple[str, ...], float] = {}
        self._effective_skill_cache: dict[tuple[str, str], float] = {}
        self._cost_cache: dict[str, float] = {}
        self._latency_cache: dict[str, float] = {}

    def route(
        self,
        task: Task,
        bids: Iterable[Bid] | None = None,
        state: ExecutionState | None = None,
    ) -> RouteDecision:
        """Select the highest-utility feasible route."""

        return self.route_with_trace(task, bids, state).selected

    def route_with_trace(
        self,
        task: Task,
        bids: Iterable[Bid] | None = None,
        state: ExecutionState | None = None,
    ) -> RoutingTrace:
        """Route a task and retain feasible alternatives and exclusion reasons."""

        state = state or ExecutionState()
        self._validate_state(task, state)
        self._draw_cache = {}
        self._effective_skill_cache = {}
        self._cost_cache = {}
        self._latency_cache = {}
        bid_map = self._prepare_bids(task, bids)
        hard_exclusions = {
            agent_id: self._hard_exclusion_reasons(agent, task, state)
            for agent_id, agent in self.agents.items()
        }
        hard_eligible = [
            agent_id for agent_id, reasons in hard_exclusions.items() if not reasons
        ]
        if not hard_eligible:
            if task.direction is not None and any(
                len(reasons) == 1 and reasons[0].startswith("direction_")
                for reasons in hard_exclusions.values()
            ):
                raise RuntimeError("no eligible plan matches the current human direction")
            raise RuntimeError("no authorized and available agent can execute the task")
        eligible = self._prefilter_candidates(task, hard_eligible, bid_map, state)
        prefiltered = tuple(sorted(set(hard_eligible) - set(eligible)))

        candidates: list[RouteDecision] = []
        if self.incumbent_id in eligible:
            self_decision = self._evaluate(Mode.SELF, (self.incumbent_id,), task, bid_map, state)
            candidates.append(self_decision)
            candidates.extend(
                self._beam_collaboration_decisions(task, eligible, bid_map, state)
            )

        for agent_id in eligible:
            if agent_id == self.incumbent_id:
                continue
            decision = self._evaluate(Mode.HANDOFF, (agent_id,), task, bid_map, state)
            candidates.append(decision)

        decisions = [decision for decision in candidates if decision.feasible]
        if not decisions and not self.allow_degraded:
            raise RuntimeError("no feasible route satisfies team-level budget and deadline constraints")
        if decisions:
            best = max(decisions, key=lambda decision: decision.utility)
        else:
            best = min(
                candidates,
                key=lambda decision: (
                    decision.diagnostics.get("constraint_violation", math.inf),
                    -decision.utility,
                ),
            )
        active = tuple(state.active_agents)
        switched = bool(active) and (best.mode != state.active_mode or set(best.agents) != set(active))
        selected = replace(best, switch_recommended=switched)
        alternatives = tuple(
            sorted(
                (selected if decision is best else decision for decision in candidates),
                key=lambda decision: (
                    not decision.feasible,
                    decision.diagnostics.get("constraint_violation", 0.0),
                    -decision.utility,
                ),
            )
        )
        return RoutingTrace(
            selected=selected,
            alternatives=alternatives,
            eligible_agents=tuple(eligible),
            excluded_agents={
                agent_id: reasons
                for agent_id, reasons in hard_exclusions.items()
                if reasons
            },
            prefiltered_agents=prefiltered,
        )

    def record_outcome(
        self,
        decision: RouteDecision,
        outcome: ExecutionOutcome | float | bool,
        *,
        task: Task | None = None,
        observed_direction: DirectionEvidence | None = None,
    ) -> None:
        evidence = outcome if isinstance(outcome, ExecutionOutcome) else ExecutionOutcome(outcome)
        if decision.direction_id is not None or (task is not None and task.direction is not None):
            if task is None:
                raise ValueError("pass the current task to verify human direction")
            # A failed run may have no artifact. Never grant positive credit
            # without a separate check of the combined result.
            if (
                evidence.success
                or any(evidence.agent_scores.values())
                or any(evidence.requirement_scores.values())
                or any(evidence.pair_scores.values())
                or evidence.actual_cost is not None
                or evidence.actual_latency_ms is not None
            ):
                decision.validate_result(task, observed_direction)
            elif decision.direction_id != task.direction_id:
                raise ValueError("direction changed since routing")
        unknown_agents = set(evidence.agent_scores) - set(decision.agents)
        unknown_requirements = set(evidence.requirement_scores) - set(decision.assignments)
        selected_pairs = {
            tuple(sorted(pair)) for pair in combinations(sorted(decision.agents), 2)
        }
        normalized_pair_scores: dict[tuple[str, str], float] = {}
        for pair, score in evidence.pair_scores.items():
            left, right = sorted(pair)
            normalized = (left, right)
            if normalized in normalized_pair_scores:
                raise ValueError(f"duplicate pair evidence: {normalized}")
            normalized_pair_scores[normalized] = score
        evidence_pairs = set(normalized_pair_scores)
        if unknown_agents:
            raise ValueError(f"outcome contains unselected agents: {sorted(unknown_agents)}")
        if unknown_requirements:
            raise ValueError(f"outcome contains unknown requirements: {sorted(unknown_requirements)}")
        if evidence_pairs - selected_pairs:
            raise ValueError(
                f"outcome contains unselected agent pairs: {sorted(evidence_pairs - selected_pairs)}"
            )
        overall = _clip(float(evidence.success))
        self.success_model.update(decision.model_features, overall)

        assigned_by_agent: dict[str, list[str]] = {agent_id: [] for agent_id in decision.agents}
        for requirement, agent_id in decision.assignments.items():
            assigned_by_agent.setdefault(agent_id, []).append(requirement)

        attributed_scores: dict[str, float] = {}
        for agent_id in decision.agents:
            explicit = evidence.agent_scores.get(agent_id)
            assigned_scores = [
                evidence.requirement_scores[name]
                for name in assigned_by_agent.get(agent_id, [])
                if name in evidence.requirement_scores
            ]
            if explicit is not None:
                credit, weight = explicit, 1.0
            elif assigned_scores:
                credit, weight = sum(assigned_scores) / len(assigned_scores), 0.85
            else:
                credit, weight = overall, 0.35
            attributed_scores[agent_id] = _clip(credit)
            self.reliability[agent_id].update(credit, weight)

            for requirement in assigned_by_agent.get(agent_id, []):
                skill_score = evidence.requirement_scores.get(requirement, credit)
                skill_weight = 1.0 if requirement in evidence.requirement_scores else weight
                self._skill_belief(agent_id, requirement).update(skill_score, skill_weight)

        for (left, right), pair_credit in normalized_pair_scores.items():
            self._synergy_belief(left, right).update(pair_credit)

        quoted_cost = decision.cost
        if evidence.actual_cost is not None and quoted_cost > 0:
            fidelity = _clip(1.0 - max(0.0, evidence.actual_cost / quoted_cost - 1.0))
            for agent_id in decision.agents:
                self.cost_fidelity[agent_id].update(fidelity)
        if evidence.actual_latency_ms is not None and decision.latency_ms > 0:
            fidelity = _clip(1.0 - max(0.0, evidence.actual_latency_ms / decision.latency_ms - 1.0))
            for agent_id in decision.agents:
                self.latency_fidelity[agent_id].update(fidelity)

    @staticmethod
    def _belief_payload(belief: BetaBelief) -> dict[str, float]:
        return {"alpha": belief.alpha, "beta": belief.beta}

    @staticmethod
    def _belief_from_payload(payload: object, label: str) -> BetaBelief:
        if not isinstance(payload, Mapping):
            raise ValueError(f"{label} must be an object")
        try:
            alpha = float(payload["alpha"])
            beta = float(payload["beta"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{label} must contain numeric alpha and beta") from error
        if not math.isfinite(alpha) or not math.isfinite(beta) or alpha <= 0 or beta <= 0:
            raise ValueError(f"{label} alpha and beta must be finite and positive")
        return BetaBelief(alpha=alpha, beta=beta)

    def export_state(self) -> dict[str, object]:
        """Export learned state as a versioned, JSON-serializable snapshot."""

        return {
            "schema_version": self.STATE_SCHEMA_VERSION,
            "agent_ids": sorted(self.agents),
            "reliability": {
                agent_id: self._belief_payload(belief)
                for agent_id, belief in sorted(self.reliability.items())
            },
            "skill_reliability": [
                {
                    "agent_id": agent_id,
                    "requirement": requirement,
                    **self._belief_payload(belief),
                }
                for (agent_id, requirement), belief in sorted(self.skill_reliability.items())
            ],
            "synergy": [
                {"agents": list(pair), **self._belief_payload(belief)}
                for pair, belief in sorted(self.synergy.items())
            ],
            "cost_fidelity": {
                agent_id: self._belief_payload(belief)
                for agent_id, belief in sorted(self.cost_fidelity.items())
            },
            "latency_fidelity": {
                agent_id: self._belief_payload(belief)
                for agent_id, belief in sorted(self.latency_fidelity.items())
            },
            "success_model": {
                "learning_rate": self.success_model.learning_rate,
                "l2": self.success_model.l2,
                "updates": self.success_model.updates,
                "bias": self.success_model.bias,
                "weights": dict(sorted(self.success_model.weights.items())),
            },
        }

    def restore_state(self, snapshot: Mapping[str, object]) -> None:
        """Restore a snapshot after validating its schema and agent roster."""

        if snapshot.get("schema_version") != self.STATE_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported state schema version: {snapshot.get('schema_version')!r}"
            )
        agent_ids = snapshot.get("agent_ids")
        if not isinstance(agent_ids, list) or set(agent_ids) != set(self.agents):
            raise ValueError("state agent_ids must exactly match the registered agents")

        def restore_agent_beliefs(name: str) -> dict[str, BetaBelief]:
            raw = snapshot.get(name)
            if not isinstance(raw, Mapping) or set(raw) != set(self.agents):
                raise ValueError(f"state {name} must contain every registered agent")
            return {
                agent_id: self._belief_from_payload(raw[agent_id], f"{name}.{agent_id}")
                for agent_id in self.agents
            }

        reliability = restore_agent_beliefs("reliability")
        cost_fidelity = restore_agent_beliefs("cost_fidelity")
        latency_fidelity = restore_agent_beliefs("latency_fidelity")

        raw_skills = snapshot.get("skill_reliability")
        if not isinstance(raw_skills, list):
            raise ValueError("state skill_reliability must be a list")
        skill_reliability: dict[tuple[str, str], BetaBelief] = {}
        for index, item in enumerate(raw_skills):
            if not isinstance(item, Mapping):
                raise ValueError(f"skill_reliability[{index}] must be an object")
            agent_id = item.get("agent_id")
            requirement = item.get("requirement")
            if agent_id not in self.agents or not isinstance(requirement, str) or not requirement:
                raise ValueError(f"skill_reliability[{index}] has an invalid key")
            key = (str(agent_id), requirement)
            if key in skill_reliability:
                raise ValueError(f"duplicate skill reliability entry: {key}")
            skill_reliability[key] = self._belief_from_payload(
                item, f"skill_reliability[{index}]"
            )

        raw_synergy = snapshot.get("synergy")
        if not isinstance(raw_synergy, list):
            raise ValueError("state synergy must be a list")
        synergy: dict[tuple[str, str], BetaBelief] = {}
        for index, item in enumerate(raw_synergy):
            if not isinstance(item, Mapping):
                raise ValueError(f"synergy[{index}] must be an object")
            agents = item.get("agents")
            if (
                not isinstance(agents, list)
                or len(agents) != 2
                or any(agent_id not in self.agents for agent_id in agents)
                or agents[0] == agents[1]
            ):
                raise ValueError(f"synergy[{index}] must identify two registered agents")
            left, right = sorted((str(agents[0]), str(agents[1])))
            pair = (left, right)
            if pair in synergy:
                raise ValueError(f"duplicate synergy entry: {pair}")
            synergy[pair] = self._belief_from_payload(item, f"synergy[{index}]")

        raw_model = snapshot.get("success_model")
        if not isinstance(raw_model, Mapping) or not isinstance(raw_model.get("weights"), Mapping):
            raise ValueError("state success_model must contain a weights object")
        try:
            learning_rate = float(raw_model["learning_rate"])
            l2 = float(raw_model["l2"])
            updates = int(raw_model["updates"])
            bias = float(raw_model["bias"])
            weights = {
                str(name): float(value) for name, value in raw_model["weights"].items()
            }
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("state success_model contains invalid numeric values") from error
        model_values = [learning_rate, l2, bias, *weights.values()]
        if (
            learning_rate <= 0
            or l2 < 0
            or updates < 0
            or not weights
            or any(not math.isfinite(value) for value in model_values)
        ):
            raise ValueError("state success_model values are outside the valid range")

        self.reliability = reliability
        self.skill_reliability = skill_reliability
        self.synergy = synergy
        self.cost_fidelity = cost_fidelity
        self.latency_fidelity = latency_fidelity
        self.success_model = OnlineSuccessModel(
            learning_rate=learning_rate,
            l2=l2,
            updates=updates,
            bias=bias,
            weights=weights,
        )
        self._draw_cache = {}

    def _validate_state(self, task: Task, state: ExecutionState) -> None:
        if state.direction_evidence and task.direction is None:
            raise ValueError("direction evidence requires a task with human direction")
        requirement_names = {item.name for item in task.requirements}
        referenced_requirements = (
            set(state.completed_requirements)
            | set(state.active_assignments)
            | set(state.artifact_transferability)
        )
        if state.inflight_requirement is not None:
            referenced_requirements.add(state.inflight_requirement)
        unknown_requirements = referenced_requirements - requirement_names
        unknown_agents = (
            set(state.active_agents)
            | set(state.failed_agents)
            | set(state.active_assignments.values())
            | set(state.direction_evidence)
        ) - set(self.agents)
        if unknown_requirements:
            raise ValueError(f"unknown requirements in execution state: {sorted(unknown_requirements)}")
        if unknown_agents:
            raise ValueError(f"unknown agents in execution state: {sorted(unknown_agents)}")
        if state.inflight_requirement in state.completed_requirements:
            raise ValueError("inflight requirement cannot already be complete")
        if state.completed_requirements == requirement_names:
            raise RuntimeError("task is already complete")
        # Check every completed node too, so a missing ancestor cannot be
        # hidden when we remove completed work from the remaining DAG.
        for item in task.requirements:
            if item.name not in state.completed_requirements and item.name != state.inflight_requirement:
                continue
            missing = set(item.depends_on) - state.completed_requirements
            if missing:
                raise ValueError(
                    f"checkpoint requirement {item.name!r} has incomplete dependencies: {sorted(missing)}"
                )

    def _prepare_bids(self, task: Task, bids: Iterable[Bid] | None) -> dict[str, Bid]:
        supplied: dict[str, Bid] = {}
        for bid in bids or ():
            if bid.task_id != task.task_id:
                raise ValueError(
                    f"bid for agent {bid.agent_id!r} targets task {bid.task_id!r}, "
                    f"expected {task.task_id!r}"
                )
            if bid.agent_id not in self.agents:
                raise ValueError(f"bid references unknown agent: {bid.agent_id!r}")
            if bid.agent_id in supplied:
                raise ValueError(f"duplicate bid for agent: {bid.agent_id!r}")
            supplied[bid.agent_id] = bid
        return {
            agent_id: supplied.get(
                agent_id,
                Bid(agent_id, task.task_id, agent.cost, agent.latency_ms, confidence=0.7),
            )
            for agent_id, agent in self.agents.items()
        }

    def _risk_adjusted_cost(self, agent_id: str, bid: Bid) -> float:
        if agent_id not in self._cost_cache:
            self._cost_cache[agent_id] = bid.quoted_cost * (
                1.0 + 0.20 * (1.0 - self.cost_fidelity[agent_id].mean)
            )
        return self._cost_cache[agent_id]

    def _risk_adjusted_latency(self, agent_id: str, bid: Bid) -> float:
        if agent_id not in self._latency_cache:
            agent = self.agents[agent_id]
            quote = bid.promised_latency_ms * (
                1.0 + 0.20 * (1.0 - self.latency_fidelity[agent_id].mean)
            )
            self._latency_cache[agent_id] = (
                quote * (1.0 + 0.50 * agent.load) / max(agent.availability, 0.10)
            )
        return self._latency_cache[agent_id]

    def _eligible(self, agent: Agent, task: Task, bid: Bid) -> bool:
        return not self._exclusion_reasons(agent, task, bid, ExecutionState())

    @staticmethod
    def _hard_exclusion_reasons(
        agent: Agent,
        task: Task,
        state: ExecutionState,
    ) -> tuple[str, ...]:
        reasons: list[str] = []
        if agent.agent_id in state.failed_agents:
            reasons.append("failed")
        if agent.availability <= 0:
            reasons.append("unavailable")
        missing = sorted(task.required_permissions - agent.permissions)
        if missing:
            reasons.append(f"missing_permissions:{','.join(missing)}")
        issue = task.direction_issue(state.direction_evidence.get(agent.agent_id))
        if issue:
            reasons.append(issue)
        return tuple(reasons)

    def _exclusion_reasons(
        self,
        agent: Agent,
        task: Task,
        bid: Bid,
        state: ExecutionState,
    ) -> tuple[str, ...]:
        reasons = list(self._hard_exclusion_reasons(agent, task, state))
        adjusted_cost = self._risk_adjusted_cost(agent.agent_id, bid)
        if adjusted_cost > task.budget:
            reasons.append(f"cost:{adjusted_cost:.6g}>{task.budget:.6g}")
        adjusted_latency = self._risk_adjusted_latency(agent.agent_id, bid)
        if adjusted_latency > task.deadline_ms:
            reasons.append(f"latency_ms:{adjusted_latency:.6g}>{task.deadline_ms:.6g}")
        return tuple(reasons)

    def _prefilter_candidates(
        self,
        task: Task,
        eligible: list[str],
        bids: Mapping[str, Bid],
        state: ExecutionState,
    ) -> list[str]:
        """Keep a bounded high-recall candidate set before combinatorial search.

        Ranking deliberately uses declared skills and quoted resources only. It
        is cheap, deterministic, and separate from the learned route objective.
        Active agents and the incumbent are retained whenever they pass hard
        authorization and availability checks.
        """

        if self.candidate_limit is None or len(eligible) <= self.candidate_limit:
            return sorted(eligible)
        requirements = self._remaining_requirements(task, state)
        total_weight = sum(item.weight for item in requirements)

        def relevance(agent_id: str) -> tuple[float, str]:
            agent = self.agents[agent_id]
            skill = sum(
                item.weight * agent.skills.get(item.name, 0.0)
                for item in requirements
            ) / total_weight
            cost_scale = task.budget if math.isfinite(task.budget) else task.value
            latency_scale = (
                task.deadline_ms if math.isfinite(task.deadline_ms) else 10_000.0
            )
            score = (
                skill
                - 0.04 * bids[agent_id].quoted_cost / max(cost_scale, 1e-9)
                - 0.02 * bids[agent_id].promised_latency_ms / max(latency_scale, 1e-9)
            )
            return score, agent_id

        required = set(state.active_agents) & set(eligible)
        if self.incumbent_id in eligible:
            required.add(self.incumbent_id)
        def rank_key(agent_id: str) -> tuple[bool, float, str]:
            individually_feasible = not self._exclusion_reasons(
                self.agents[agent_id], task, bids[agent_id], state
            )
            score, name = relevance(agent_id)
            return individually_feasible, score, name

        ranked = sorted(
            (agent_id for agent_id in eligible if agent_id not in required),
            key=rank_key,
            reverse=True,
        )
        remaining_slots = max(0, self.candidate_limit - len(required))
        return sorted(required | set(ranked[:remaining_slots]))

    def _belief_value(self, key: tuple[str, ...], belief: BetaBelief) -> float:
        if not self.exploration:
            return belief.mean
        if key not in self._draw_cache:
            self._draw_cache[key] = belief.draw(self.rng)
        return self._draw_cache[key]

    def _skill_belief(self, agent_id: str, requirement: str) -> BetaBelief:
        return self.skill_reliability.setdefault((agent_id, requirement), BetaBelief())

    def _synergy_belief(self, left: str, right: str) -> BetaBelief:
        first, second = sorted((left, right))
        pair = (first, second)
        return self.synergy.setdefault(pair, BetaBelief())

    def _contextual_trust(self, agent_id: str, requirement: str) -> tuple[float, float]:
        global_belief = self.reliability[agent_id]
        skill_belief = self._skill_belief(agent_id, requirement)
        global_value = self._belief_value(("global", agent_id), global_belief)
        skill_value = self._belief_value(("skill", agent_id, requirement), skill_belief)
        trust = 0.35 * global_value + 0.65 * skill_value
        uncertainty = 0.35 * global_belief.uncertainty + 0.65 * skill_belief.uncertainty
        return trust, uncertainty

    def _effective_skill(self, agent_id: str, requirement: str, bid: Bid) -> float:
        key = (agent_id, requirement)
        if key not in self._effective_skill_cache:
            agent = self.agents[agent_id]
            declared = agent.skills.get(requirement, 0.0)
            trust, _ = self._contextual_trust(agent_id, requirement)
            calibrated_bid = trust * bid.confidence + (1.0 - trust) * 0.5
            self._effective_skill_cache[key] = (
                declared
                * (0.65 + 0.35 * trust)
                * (0.70 + 0.30 * calibrated_bid)
            )
        return self._effective_skill_cache[key]

    def _remaining_requirements(self, task: Task, state: ExecutionState) -> tuple[Requirement, ...]:
        return tuple(item for item in task.requirements if item.name not in state.completed_requirements)

    @staticmethod
    def _active_owner(requirement: str, state: ExecutionState) -> str | None:
        owner = state.active_assignments.get(requirement)
        if owner is not None:
            return owner
        if requirement == state.inflight_requirement and len(state.active_agents) == 1:
            return state.active_agents[0]
        return None

    @staticmethod
    def _artifact_transferability(
        requirement: str,
        task: Task,
        state: ExecutionState,
    ) -> float:
        if requirement in state.artifact_transferability:
            return state.artifact_transferability[requirement]
        if state.transferable_context is not None:
            return state.transferable_context
        return task.context_transferability

    def _reused_fraction(
        self,
        requirement: str,
        assigned_agent: str,
        task: Task,
        state: ExecutionState,
    ) -> float:
        if requirement != state.inflight_requirement:
            return 0.0
        owner = self._active_owner(requirement, state)
        if owner == assigned_agent and owner not in state.failed_agents:
            return state.inflight_progress
        transferability = self._artifact_transferability(requirement, task, state)
        return state.inflight_progress * transferability

    def _remaining_fraction(
        self,
        requirement: str,
        assigned_agent: str,
        task: Task,
        state: ExecutionState,
    ) -> float:
        return 1.0 - self._reused_fraction(
            requirement,
            assigned_agent,
            task,
            state,
        )

    def _coverage_and_assignment(
        self,
        team: tuple[str, ...],
        task: Task,
        bids: Mapping[str, Bid],
        state: ExecutionState,
        assignments: Mapping[str, str] | None = None,
    ) -> tuple[float, float, dict[str, str], float, float]:
        requirements = self._remaining_requirements(task, state)
        total_weight = sum(item.weight for item in requirements)
        weighted = 0.0
        bottlenecks: list[float] = []
        resolved_assignments: dict[str, str] = {}
        trust_total = uncertainty_total = 0.0
        for requirement in requirements:
            owner = self._active_owner(requirement.name, state)
            owner_skill = (
                state.inflight_quality
                if (
                    requirement.name == state.inflight_requirement
                    and state.inflight_quality is not None
                )
                else self._effective_skill(owner, requirement.name, bids[owner])
                if owner is not None and owner in bids
                else 0.0
            )
            skills: dict[str, float] = {}
            for agent_id in team:
                new_skill = self._effective_skill(
                    agent_id,
                    requirement.name,
                    bids[agent_id],
                )
                reused = self._reused_fraction(
                    requirement.name,
                    agent_id,
                    task,
                    state,
                )
                skills[agent_id] = reused * owner_skill + (1.0 - reused) * new_skill
            assigned_agent = (
                assignments[requirement.name]
                if assignments is not None
                else max(skills, key=lambda agent_id: skills[agent_id])
            )
            assigned_skill = skills[assigned_agent]
            coverage = assigned_skill
            resolved_assignments[requirement.name] = assigned_agent
            weighted += requirement.weight * coverage
            bottlenecks.append(
                min(1.0, assigned_skill / max(requirement.minimum, 1e-9))
            )
            trust, uncertainty = self._contextual_trust(
                assigned_agent, requirement.name
            )
            trust_total += requirement.weight * trust
            uncertainty_total += requirement.weight * uncertainty
        return (
            weighted / total_weight,
            min(bottlenecks),
            resolved_assignments,
            trust_total / total_weight,
            uncertainty_total / total_weight,
        )

    def _partial_assignment_score(
        self,
        assignments: Mapping[str, str],
        ordered: list[Requirement],
        task: Task,
        bids: Mapping[str, Bid],
        state: ExecutionState,
    ) -> float:
        """Rank a topological assignment prefix for bounded beam retention."""

        requirements = self._remaining_requirements(task, state)
        total_weight = sum(item.weight for item in requirements)
        finish: dict[str, float] = {
            name: 0.0 for name in state.completed_requirements
        }
        agent_ready = {agent_id: 0.0 for agent_id in set(assignments.values())}
        topology: set[tuple[str, str]] = set()
        weighted_skill = trust_total = uncertainty_total = processed_weight = 0.0
        bottleneck = 1.0

        for item in ordered:
            if item.name not in assignments:
                break
            agent_id = assignments[item.name]
            skill = self._effective_skill(agent_id, item.name, bids[agent_id])
            trust, uncertainty = self._contextual_trust(agent_id, item.name)
            weighted_skill += item.weight * skill
            trust_total += item.weight * trust
            uncertainty_total += item.weight * uncertainty
            processed_weight += item.weight
            bottleneck = min(
                bottleneck, min(1.0, skill / max(item.minimum, 1e-9))
            )

            dependency_ready = max(
                (finish[name] for name in item.depends_on), default=0.0
            )
            start = max(dependency_ready, agent_ready.get(agent_id, 0.0))
            duration = (
                self._risk_adjusted_latency(agent_id, bids[agent_id])
                * item.weight
                / total_weight
                * self._remaining_fraction(item.name, agent_id, task, state)
            )
            finish[item.name] = start + duration
            agent_ready[agent_id] = finish[item.name]
            for dependency in item.depends_on:
                dependency_agent = assignments.get(dependency) or state.active_assignments.get(
                    dependency
                )
                if (
                    dependency_agent is not None
                    and dependency_agent in assignments.values()
                    and dependency_agent != agent_id
                ):
                    topology.add((dependency_agent, agent_id))

        if not processed_weight:
            return 0.0
        latency = max(finish.values(), default=0.0)
        latency_scale = task.deadline_ms if math.isfinite(task.deadline_ms) else 10_000
        return (
            weighted_skill / processed_weight
            + 0.50 * bottleneck
            + 0.25 * trust_total / processed_weight
            - self.weights.latency * latency / latency_scale
            - self.weights.coordination
            * task.coordination_overhead
            * len(topology)
            - self.weights.uncertainty * uncertainty_total / processed_weight
        )

    def _assignment_candidates(
        self,
        team: tuple[str, ...],
        task: Task,
        bids: Mapping[str, Bid],
        state: ExecutionState,
    ) -> list[dict[str, str]]:
        """Search capability- and latency-aware role assignments for a team."""

        ordered = self._topological_requirements(task, state)
        greedy = {
            item.name: max(
                team,
                key=lambda agent_id: self._effective_skill(
                    agent_id, item.name, bids[agent_id]
                ),
            )
            for item in ordered
        }
        if len(team) == 1:
            return [greedy]

        frontier: list[dict[str, str]] = [{}]
        assigned_names: list[str] = []
        for item in ordered:
            assigned_names.append(item.name)
            expanded: list[dict[str, str]] = []
            for partial in frontier:
                for agent_id in team:
                    candidate = dict(partial)
                    candidate[item.name] = agent_id
                    expanded.append(candidate)
            expanded.sort(
                key=lambda candidate: (
                    -self._partial_assignment_score(
                        candidate, ordered, task, bids, state
                    ),
                    tuple(candidate[name] for name in assigned_names),
                )
            )
            frontier = expanded[: self.assignment_beam_width]

        greedy_key = tuple(greedy[item.name] for item in ordered)
        candidate_keys = {
            tuple(candidate[item.name] for item in ordered) for candidate in frontier
        }
        if greedy_key not in candidate_keys:
            frontier.append(greedy)
        return frontier

    def _cosine(self, left: str, right: str, requirements: tuple[Requirement, ...]) -> float:
        a = [self.agents[left].skills.get(item.name, 0.0) for item in requirements]
        b = [self.agents[right].skills.get(item.name, 0.0) for item in requirements]
        dot = sum(x * y for x, y in zip(a, b))
        norm = math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
        return dot / norm if norm else 0.0

    def _team_terms(
        self,
        team: tuple[str, ...],
        requirements: tuple[Requirement, ...],
    ) -> tuple[float, float]:
        pairs = list(combinations(sorted(team), 2))
        if not pairs:
            return 0.0, 0.0
        synergy = sum(
            2 * self._belief_value(("pair", *pair), self._synergy_belief(*pair)) - 1 for pair in pairs
        )
        redundancy = sum(self._cosine(left, right, requirements) for left, right in pairs)
        return synergy / len(pairs), redundancy / len(pairs)

    def _topological_requirements(self, task: Task, state: ExecutionState) -> list[Requirement]:
        remaining = {item.name: item for item in self._remaining_requirements(task, state)}
        completed = set(state.completed_requirements)
        ordered: list[Requirement] = []
        emitted = set(completed)
        while remaining:
            ready = sorted(
                (item for item in remaining.values() if set(item.depends_on).issubset(emitted)),
                key=lambda item: item.name,
            )
            if not ready:
                raise RuntimeError("no executable requirement remains in task DAG")
            for item in ready:
                ordered.append(item)
                emitted.add(item.name)
                remaining.pop(item.name)
        return ordered

    def _schedule(
        self,
        team: tuple[str, ...],
        assignments: Mapping[str, str],
        task: Task,
        bids: Mapping[str, Bid],
        state: ExecutionState,
    ) -> tuple[float, tuple[tuple[str, str], ...]]:
        requirements = self._remaining_requirements(task, state)
        total_weight = sum(item.weight for item in requirements)
        finish: dict[str, float] = {name: 0.0 for name in state.completed_requirements}
        agent_ready = {agent_id: 0.0 for agent_id in set(assignments.values())}
        topology: set[tuple[str, str]] = set()

        for item in self._topological_requirements(task, state):
            agent_id = assignments[item.name]
            dependency_ready = max((finish[name] for name in item.depends_on), default=0.0)
            start = max(dependency_ready, agent_ready[agent_id])
            duration = (
                self._risk_adjusted_latency(agent_id, bids[agent_id])
                * item.weight
                / total_weight
                * self._remaining_fraction(item.name, agent_id, task, state)
            )
            finish[item.name] = start + duration
            agent_ready[agent_id] = finish[item.name]
            for dependency in item.depends_on:
                dependency_agent = assignments.get(dependency) or state.active_assignments.get(
                    dependency
                )
                if (
                    dependency_agent in team
                    and dependency_agent != agent_id
                ):
                    topology.add((dependency_agent, agent_id))

        used_agents = set(team)
        coordinator = self.incumbent_id if self.incumbent_id in used_agents else min(used_agents)

        adjacency: dict[str, set[str]] = {
            agent_id: set() for agent_id in used_agents
        }
        for left, right in topology:
            adjacency[left].add(right)
            adjacency[right].add(left)

        def component(start: str) -> set[str]:
            found: set[str] = set()
            pending = [start]
            while pending:
                agent_id = pending.pop()
                if agent_id in found:
                    continue
                found.add(agent_id)
                pending.extend(adjacency[agent_id] - found)
            return found

        disconnected = used_agents - component(coordinator)
        while disconnected:
            peer_component = component(min(disconnected))
            destinations = {
                right
                for left, right in topology
                if left in peer_component and right in peer_component
            }
            roots = peer_component - destinations
            representative = min(roots or peer_component)
            topology.add((coordinator, representative))
            disconnected -= peer_component

        latency = max(finish.values(), default=0.0)
        cross_agent_edges = len(topology)
        latency *= 1.0 + task.coordination_overhead * cross_agent_edges
        return latency, tuple(sorted(topology))

    def _switch_loss(
        self,
        mode: Mode,
        team: tuple[str, ...],
        assignments: Mapping[str, str],
        task: Task,
        state: ExecutionState,
    ) -> float:
        if not state.active_agents:
            if mode is Mode.HANDOFF:
                progress = task.progress if state.progress is None else state.progress
                transferability = (
                    task.context_transferability
                    if state.transferable_context is None
                    else state.transferable_context
                )
                return progress * task.handoff_friction * (1.0 - 0.65 * transferability)
            return 0.0
        if mode == state.active_mode and set(team) == set(state.active_agents):
            return 0.0
        if (
            state.inflight_requirement is not None
            and state.inflight_requirement in assignments
        ):
            # Lost in-flight work is already reflected in projected coverage,
            # remaining cost, and remaining latency.  Keep only the fixed
            # reconfiguration overhead here to avoid charging it twice.
            recovery_discount = 1.0 / (1.0 + state.failure_count)
            return task.replan_friction * recovery_discount
        union = set(team) | set(state.active_agents)
        retained = len(set(team) & set(state.active_agents)) / max(1, len(union))
        progress = task.progress if state.progress is None else state.progress
        transferability = task.context_transferability if state.transferable_context is None else state.transferable_context
        context_loss = progress * (1.0 - transferability) * (1.0 - retained)
        recovery_discount = 1.0 / (1.0 + state.failure_count)
        return (task.replan_friction + task.handoff_friction * context_loss) * recovery_discount

    def _evaluate(
        self,
        mode: Mode,
        team: tuple[str, ...],
        task: Task,
        bids: Mapping[str, Bid],
        state: ExecutionState,
    ) -> RouteDecision:
        assignment_candidates = self._assignment_candidates(team, task, bids, state)
        decisions = [
            self._evaluate_assignment(
                mode,
                team,
                task,
                bids,
                state,
                assignments,
                len(assignment_candidates),
            )
            for assignments in assignment_candidates
        ]
        feasible = [
            decision for decision in decisions if self._team_feasible(decision, task)
        ]
        if feasible:
            return max(feasible, key=lambda decision: decision.utility)
        return min(
            decisions,
            key=lambda decision: (
                decision.diagnostics.get("constraint_violation", math.inf),
                -decision.utility,
            ),
        )

    def _evaluate_assignment(
        self,
        mode: Mode,
        team: tuple[str, ...],
        task: Task,
        bids: Mapping[str, Bid],
        state: ExecutionState,
        assignments: Mapping[str, str],
        assignment_candidate_count: int,
    ) -> RouteDecision:
        requirements = self._remaining_requirements(task, state)
        coverage, bottleneck, assignments, trust, uncertainty = self._coverage_and_assignment(
            team, task, bids, state, assignments
        )
        synergy, redundancy = self._team_terms(team, requirements)
        latency, topology = self._schedule(team, assignments, task, bids, state)
        cost = self._assignment_cost(team, assignments, task, bids, state)
        coordination_loss = task.coordination_overhead * len(topology) if mode is Mode.COLLABORATE else 0.0
        switch_loss = self._switch_loss(mode, team, assignments, task, state)
        handoff_loss = switch_loss if mode is Mode.HANDOFF else 0.0
        mean_load = sum(self.agents[agent_id].load for agent_id in team) / len(team)
        features = {
            "coverage": coverage,
            "bottleneck": bottleneck,
            "trust": trust,
            "synergy": synergy,
            "redundancy": redundancy,
            "coordination_loss": coordination_loss,
            "switch_loss": switch_loss,
            "load": mean_load,
        }
        probability = self.success_model.predict(features)
        risk = 1.0 - trust
        normalized_cost = cost / task.budget if math.isfinite(task.budget) else cost / task.value
        normalized_latency = latency / task.deadline_ms if math.isfinite(task.deadline_ms) else latency / 10_000
        exploration_bonus = self.weights.exploration * uncertainty if self.exploration else 0.0
        violations, violation_score = self._constraint_violations(cost, latency, task)
        utility = (
            task.value * probability
            - self.weights.cost * normalized_cost
            - self.weights.latency * normalized_latency
            - self.weights.risk * risk * (1.0 - task.risk_tolerance / 2.0)
            - self.weights.handoff * handoff_loss
            - self.weights.coordination * coordination_loss
            - self.weights.uncertainty * uncertainty
            + exploration_bonus
        )
        explanation = self._explain(mode, team, probability, coverage, switch_loss, assignments)
        return RouteDecision(
            mode=mode,
            agents=team,
            direction_id=task.direction_id,
            utility=utility,
            success_probability=probability,
            coverage=coverage,
            cost=cost,
            latency_ms=latency,
            risk=risk,
            explanation=explanation,
            assignments=assignments,
            topology=topology,
            feasible=not violations,
            constraint_violations=violations,
            diagnostics={
                "bottleneck": bottleneck,
                "synergy": synergy,
                "redundancy": redundancy,
                "handoff_loss": handoff_loss,
                "coordination_loss": coordination_loss,
                "switch_loss": switch_loss,
                "uncertainty": uncertainty,
                "exploration_bonus": exploration_bonus,
                "assignment_search_candidates": float(assignment_candidate_count),
                "model_updates": float(self.success_model.updates),
                "constraint_violation": violation_score,
            },
            model_features=features,
        )

    def _assignment_cost(
        self,
        team: tuple[str, ...],
        assignments: Mapping[str, str],
        task: Task,
        bids: Mapping[str, Bid],
        state: ExecutionState,
    ) -> float:
        """Charge a small activation fee plus work-proportional execution cost."""

        requirements = self._remaining_requirements(task, state)
        total_weight = sum(item.weight for item in requirements)
        assigned_weight = {agent_id: 0.0 for agent_id in team}
        for item in requirements:
            agent_id = assignments[item.name]
            assigned_weight[agent_id] += item.weight * self._remaining_fraction(
                item.name,
                agent_id,
                task,
                state,
            )
        return sum(
            self._risk_adjusted_cost(agent_id, bids[agent_id])
            * (
                (
                    0.25 * self.cost_activation_fraction
                    if agent_id in state.active_agents
                    else self.cost_activation_fraction
                )
                + (1.0 - self.cost_activation_fraction)
                * assigned_weight[agent_id]
                / total_weight
            )
            for agent_id in team
        )

    @staticmethod
    def _constraint_violations(
        cost: float,
        latency_ms: float,
        task: Task,
    ) -> tuple[tuple[str, ...], float]:
        violations: list[str] = []
        score = 0.0
        if cost > task.budget:
            violations.append(f"budget:{cost:.6g}>{task.budget:.6g}")
            score += cost / task.budget - 1.0
        if latency_ms > task.deadline_ms:
            violations.append(f"deadline_ms:{latency_ms:.6g}>{task.deadline_ms:.6g}")
            score += latency_ms / task.deadline_ms - 1.0
        return tuple(violations), score

    @staticmethod
    def _team_feasible(decision: RouteDecision, task: Task) -> bool:
        del task
        return decision.feasible

    def _beam_collaboration_decisions(
        self,
        task: Task,
        eligible: list[str],
        bids: Mapping[str, Bid],
        state: ExecutionState,
    ) -> list[RouteDecision]:
        pool = sorted(agent_id for agent_id in eligible if agent_id != self.incumbent_id)
        frontier: list[tuple[str, ...]] = [(self.incumbent_id,)]
        decisions: dict[frozenset[str], RouteDecision] = {}
        for _ in range(self.max_collaborators):
            expanded: dict[frozenset[str], RouteDecision] = {}
            for team in frontier:
                for agent_id in pool:
                    if agent_id in team:
                        continue
                    candidate = team + (agent_id,)
                    key = frozenset(candidate)
                    if key in expanded:
                        continue
                    decision = self._evaluate(Mode.COLLABORATE, candidate, task, bids, state)
                    expanded[key] = decision
                    if self._team_feasible(decision, task):
                        decisions[key] = decision
            ranked = sorted(expanded.values(), key=lambda item: item.utility, reverse=True)
            frontier = [item.agents for item in ranked[: self.beam_width]]
            if not frontier:
                break
        return list(decisions.values())

    @staticmethod
    def _explain(
        mode: Mode,
        team: tuple[str, ...],
        probability: float,
        coverage: float,
        switch_loss: float,
        assignments: Mapping[str, str],
    ) -> str:
        names = ", ".join(team)
        role_summary = ", ".join(f"{requirement}->{agent}" for requirement, agent in assignments.items())
        if mode is Mode.SELF:
            reason = "the incumbent has the highest constrained expected utility"
        elif mode is Mode.HANDOFF:
            reason = f"specialist gain exceeds context-transfer and switching loss ({switch_loss:.3f})"
        else:
            reason = "the selected team improves task-DAG coverage after coordination cost"
        return (
            f"{mode.value.upper()} via [{names}]: {reason}; estimated success={probability:.3f}, "
            f"coverage={coverage:.3f}; assignments: {role_summary}."
        )
