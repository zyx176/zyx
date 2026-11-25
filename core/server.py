"""Server-side optimal-transport alignment of prototype probability measures."""

import copy
import numpy as np
import torch
from scipy.optimize import linprog
from scipy.special import logsumexp


STATE_FALLBACK = "__state__"


def _normalise_rows(values, eps=1e-12):
    values = np.maximum(np.asarray(values, dtype=np.float64), eps)
    return values / values.sum(axis=1, keepdims=True)


def jeffreys_cost(first, second, eps=1e-12):
    """Pairwise Jeffreys divergence between two sets of simplex locations."""
    first, second = _normalise_rows(first, eps), _normalise_rows(second, eps)
    log_first, log_second = np.log(first), np.log(second)
    kl_first_second = (
        np.sum(first * log_first, axis=1, keepdims=True)
        - first @ log_second.T
    )
    kl_second_first = (
        np.sum(second * log_second, axis=1)[None, :]
        - log_first @ second.T
    )
    return np.maximum(kl_first_second + kl_second_first, 0.0)


def squared_euclidean_cost(first, second):
    """Pairwise squared Euclidean control cost on simplex coordinates."""
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    if first.ndim != 2 or second.ndim != 2 or first.shape[1] != second.shape[1]:
        raise ValueError("Simplex inputs must have compatible [batch, dim] shapes")
    differences = first[:, None, :] - second[None, :, :]
    return np.maximum(np.sum(differences * differences, axis=-1), 0.0)


def sinkhorn_transport(source_mass, target_mass, cost, regularization=0.05,
                       max_iter=200, tolerance=1e-8):
    """Compute an entropy-regularised OT coupling in the log domain.

    The log-domain updates remain stable when Jeffreys costs are much larger
    than the entropy regularisation coefficient.
    """
    eps = 1e-12
    source_mass = np.maximum(np.asarray(source_mass, dtype=np.float64), eps)
    target_mass = np.maximum(np.asarray(target_mass, dtype=np.float64), eps)
    source_mass /= source_mass.sum()
    target_mass /= target_mass.sum()
    log_kernel = -np.asarray(cost, dtype=np.float64) / max(float(regularization), eps)
    log_source, log_target = np.log(source_mass), np.log(target_mass)
    log_u = np.zeros_like(source_mass)
    log_v = np.zeros_like(target_mass)
    for _ in range(max_iter):
        previous = log_u.copy()
        log_u = log_source - logsumexp(log_kernel + log_v[None, :], axis=1)
        log_v = log_target - logsumexp(log_kernel + log_u[:, None], axis=0)
        if np.max(np.abs(log_u - previous)) < tolerance:
            break
    # Keep a tiny positive floor. Exact zeros make marginal balancing impossible
    # for strongly separated prototype supports at small regularisation values.
    plan = np.exp(np.clip(
        log_u[:, None] + log_kernel + log_v[None, :], -20, 20
    ))
    # Iterative proportional fitting corrects accumulated floating-point error.
    for _ in range(max_iter):
        plan *= (source_mass / np.maximum(plan.sum(axis=1), eps))[:, None]
        plan *= (target_mass / np.maximum(plan.sum(axis=0), eps))[None, :]
        marginal_error = max(
            np.max(np.abs(plan.sum(axis=1) - source_mass)),
            np.max(np.abs(plan.sum(axis=0) - target_mass)),
        )
        if marginal_error < tolerance:
            break
    # Near-disconnected kernels can make Sinkhorn converge very slowly. Move only
    # the residual mass within columns (thus preserving target marginals), choosing
    # the least additional-cost moves first, to make the coupling exactly feasible.
    residual = source_mass - plan.sum(axis=1)
    if np.max(np.abs(residual)) >= tolerance:
        deficit_rows = np.flatnonzero(residual > tolerance)
        surplus_rows = np.flatnonzero(residual < -tolerance)
        for deficit_row in deficit_rows:
            needed = residual[deficit_row]
            candidates = sorted(
                (
                    (cost[deficit_row, column] - cost[surplus_row, column],
                     surplus_row, column)
                    for surplus_row in surplus_rows
                    for column in range(plan.shape[1])
                    if plan[surplus_row, column] > eps
                ),
                key=lambda item: item[0],
            )
            for _, surplus_row, column in candidates:
                available = min(-residual[surplus_row], plan[surplus_row, column])
                moved = min(needed, max(available, 0.0))
                if moved <= 0:
                    continue
                plan[surplus_row, column] -= moved
                plan[deficit_row, column] += moved
                residual[surplus_row] += moved
                needed -= moved
                if needed < tolerance:
                    break
    return plan


def partial_transport(source_mass, target_mass, cost, max_cost=0.5):
    """Solve a rejectable partial-OT problem.

    Row and column marginals are upper bounds rather than equalities.  Moving a
    unit of mass receives the unmatched-mass reward ``max_cost``; consequently
    an edge is used only when its transport cost is cheaper than rejecting it.
    The result is a valid sub-coupling and can contain exactly zero transported
    mass, unlike balanced OT.
    """
    source = np.maximum(np.asarray(source_mass, dtype=np.float64), 0.0)
    target = np.maximum(np.asarray(target_mass, dtype=np.float64), 0.0)
    source /= max(source.sum(), 1e-12)
    target /= max(target.sum(), 1e-12)
    costs = np.asarray(cost, dtype=np.float64)
    rows, columns = costs.shape
    constraints, upper = [], []
    for row in range(rows):
        constraint = np.zeros((rows, columns), dtype=np.float64)
        constraint[row, :] = 1.0
        constraints.append(constraint.ravel())
        upper.append(source[row])
    for column in range(columns):
        constraint = np.zeros((rows, columns), dtype=np.float64)
        constraint[:, column] = 1.0
        constraints.append(constraint.ravel())
        upper.append(target[column])
    result = linprog(
        (costs - float(max_cost)).ravel(),
        A_ub=np.asarray(constraints), b_ub=np.asarray(upper),
        bounds=(0.0, None), method="highs",
    )
    if not result.success:
        raise RuntimeError(f"Partial OT failed: {result.message}")
    plan = np.maximum(result.x.reshape(rows, columns), 0.0)
    plan[costs >= float(max_cost)] = 0.0
    return plan


class CloudServer:
    """Maintain an order-independent global semantic OT barycenter."""

    def __init__(self, regularization=0.05, momentum=0.5, barycenter_steps=5,
                 reliability_gating=True, min_group_clients=2,
                 reliability_mode="learned",
                 min_prototype_support=4, max_transport_cost=0.5,
                 reliability_cost_scale=0.25,
                 min_alignment_reliability=0.05, entropy_power=1.0,
                 phase_hierarchy_gating=True, phase_temporal_warmup=2,
                 distance="jeffreys"):
        self.regularization = regularization
        self.momentum = momentum
        self.barycenter_steps = int(barycenter_steps)
        self.reliability_gating = bool(reliability_gating)
        self.reliability_mode = str(reliability_mode).lower()
        self.min_group_clients = int(min_group_clients)
        self.min_prototype_support = int(min_prototype_support)
        self.max_transport_cost = float(max_transport_cost)
        self.reliability_cost_scale = float(reliability_cost_scale)
        self.min_alignment_reliability = float(min_alignment_reliability)
        self.entropy_power = float(entropy_power)
        self.phase_hierarchy_gating = bool(phase_hierarchy_gating)
        self.phase_temporal_warmup = int(phase_temporal_warmup)
        self.distance = str(distance).lower()
        if self.min_group_clients < 1 or self.min_prototype_support < 1:
            raise ValueError("OT support thresholds must be positive")
        if self.max_transport_cost <= 0 or self.reliability_cost_scale <= 0:
            raise ValueError("OT cost threshold and reliability scale must be positive")
        if not 0 <= self.min_alignment_reliability <= 1:
            raise ValueError("min_alignment_reliability must be in [0, 1]")
        if self.entropy_power < 0:
            raise ValueError("entropy_power must be non-negative")
        if self.phase_temporal_warmup < 2:
            raise ValueError("phase_temporal_warmup must be at least 2")
        if self.distance not in {"jeffreys", "euclidean"}:
            raise ValueError("distance must be 'jeffreys' or 'euclidean'")
        if self.reliability_mode not in {"learned", "support_constant"}:
            raise ValueError(
                "reliability_mode must be 'learned' or 'support_constant'"
            )
        self.global_measure = None
        self.last_transport_plans = []
        self.last_transport_cost = float("nan")
        self.last_transport_entropy = float("nan")
        self.last_alignment_reliability = float("nan")
        self.last_unmatched_mass = float("nan")
        self.last_rejected_groups = 0
        self.last_group_acceptance = float("nan")
        self.last_phase_gate = float("nan")
        self.last_phase_cost_gain = float("nan")
        self.last_phase_consistency = float("nan")
        self.last_phase_temporal_persistence = float("nan")
        self.last_phase_zero_gate_rate = float("nan")
        self.client_alignments = {}
        # Development-only secondary targets.  They are populated only by the
        # explicit dual-target admission branch and never replace the primary
        # OT alignment used by the frozen FedReST core.
        self.client_alternative_alignments = {}
        self.shared_state = None
        self.scaffold_control = {}

    @property
    def global_prototypes(self):
        if self.global_measure is None:
            return None
        if self.global_measure.get("kind") in {
                "task_conditional", "task_phase_conditional"}:
            chunks = []
            phase_conditional = (
                self.global_measure.get("kind") == "task_phase_conditional"
            )
            for task in self.global_measure.get("tasks", {}).values():
                for state_measure in task.values():
                    if phase_conditional:
                        chunks.extend(measure["locations"]
                                      for measure in state_measure.values())
                    else:
                        chunks.append(state_measure["locations"])
            return np.concatenate(chunks, axis=0) if chunks else None
        return self.global_measure["locations"]

    def _validate_measure(self, measure):
        if not isinstance(measure, dict) or "locations" not in measure:
            # Backward-compatible conversion from an unweighted prototype array.
            locations = np.asarray(measure, dtype=np.float64)
            weights = np.ones(len(locations), dtype=np.float64)
            sample_count = len(locations)
            effective_sample_count = float(sample_count)
        else:
            locations = np.asarray(measure["locations"], dtype=np.float64)
            weights = np.asarray(measure.get("weights", np.ones(len(locations))),
                                 dtype=np.float64)
            sample_count = int(measure.get("sample_count", len(locations)))
            effective_sample_count = float(measure.get(
                "effective_sample_count", sample_count
            ))
        client_id = measure.get("client_id") if isinstance(measure, dict) else None
        if locations.ndim != 2 or len(locations) == 0:
            raise ValueError("A prototype measure needs non-empty [K, D] locations")
        if weights.shape != (len(locations),):
            raise ValueError("Prototype weights must have shape [K]")
        weights = np.maximum(weights, 1e-12)
        weights /= weights.sum()
        return {
            "locations": _normalise_rows(locations).astype(np.float32),
            "weights": weights.astype(np.float64),
            "sample_count": sample_count,
            "effective_sample_count": effective_sample_count,
            "client_id": client_id,
        }

    def _cost(self, first, second):
        if self.distance == "euclidean":
            return squared_euclidean_cost(first, second)
        return jeffreys_cost(first, second)

    def _initial_support(self, measures, client_weights):
        """Choose a deterministic pooled support, independent of client order."""
        locations = np.concatenate([item["locations"] for item in measures], axis=0)
        masses = np.concatenate([
            client_weight * item["weights"]
            for client_weight, item in zip(client_weights, measures)
        ])
        # Lexicographic sorting makes all subsequent tie-breaking deterministic.
        keys = tuple(locations[:, index] for index in reversed(range(locations.shape[1])))
        order = np.lexsort(keys)
        locations, masses = locations[order], masses[order]
        support_size = max(len(item["locations"]) for item in measures)
        first = int(np.argmax(masses))
        selected = [first]
        nearest = self._cost(locations, locations[[first]]).ravel()
        for _ in range(1, min(support_size, len(locations))):
            score = nearest * np.sqrt(np.maximum(masses, 1e-12))
            score[selected] = -1.0
            chosen = int(np.argmax(score))
            selected.append(chosen)
            nearest = np.minimum(
                nearest, self._cost(locations, locations[[chosen]]).ravel()
            )
        support = locations[selected]
        weights = np.full(len(support), 1.0 / len(support), dtype=np.float64)
        return _normalise_rows(support), weights

    def aggregate_shared_states(self, states, sample_counts=None,
                                weighting="equal"):
        """FedAvg only the shared representation; personalised heads are absent.

        ``equal`` is the default because REFIT recording duration should not be
        mistaken for client reliability.  ``sample`` remains available as an
        explicit ablation.
        """
        if not states:
            return self.shared_state
        keys = tuple(states[0])
        if any(tuple(state) != keys for state in states):
            raise ValueError("All shared model states must have identical keys")
        if weighting not in {"equal", "sample"}:
            raise ValueError("weighting must be 'equal' or 'sample'")
        if weighting == "sample":
            if sample_counts is None or len(sample_counts) != len(states):
                raise ValueError("sample weighting requires one count per state")
            weights = np.asarray(sample_counts, dtype=np.float64)
        else:
            weights = np.ones(len(states), dtype=np.float64)
        weights = weights / weights.sum()

        averaged = {}
        for key in keys:
            reference = states[0][key].detach().cpu()
            if reference.is_floating_point():
                value = sum(
                    float(weight) * state[key].detach().cpu().to(torch.float64)
                    for weight, state in zip(weights, states)
                )
                averaged[key] = value.to(dtype=reference.dtype)
            else:
                value = sum(
                    float(weight) * state[key].detach().cpu().to(torch.float64)
                    for weight, state in zip(weights, states)
                )
                averaged[key] = value.round().to(dtype=reference.dtype)
        self.shared_state = averaged
        return self.shared_state

    def initialise_scaffold(self, parameter_names=None):
        """Create the server control variate for the current shared model."""
        if self.shared_state is None:
            raise ValueError("shared_state must be initialised before SCAFFOLD")
        selected = set(parameter_names) if parameter_names is not None else None
        self.scaffold_control = {
            name: torch.zeros_like(value.detach().cpu())
            for name, value in self.shared_state.items()
            if value.is_floating_point() and (selected is None or name in selected)
        }
        return self.scaffold_control

    def aggregate_scaffold_controls(self, deltas, total_clients=None):
        """Apply the SCAFFOLD server-control update from participating clients."""
        nonempty = [item for item in deltas if item]
        if not nonempty:
            return self.scaffold_control
        denominator = int(total_clients or len(nonempty))
        if denominator < len(nonempty):
            raise ValueError("total_clients cannot be smaller than participants")
        if not self.scaffold_control:
            keys = tuple(nonempty[0])
            self.scaffold_control = {
                name: torch.zeros_like(nonempty[0][name]) for name in keys
            }
        for delta in nonempty:
            if set(delta) != set(self.scaffold_control):
                raise ValueError("SCAFFOLD control keys must match shared state")
        for name in self.scaffold_control:
            increment = sum(
                item[name].detach().cpu().to(torch.float64)
                for item in nonempty
            ) / denominator
            self.scaffold_control[name] = (
                self.scaffold_control[name].to(torch.float64) + increment
            ).to(self.scaffold_control[name].dtype)
        return self.scaffold_control

    @staticmethod
    def _mean_measure(measures):
        """Support-weighted arithmetic prototype used by ProtoAvg/FedProto."""
        centroids, supports = [], []
        for measure in measures:
            locations = _normalise_rows(measure["locations"])
            weights = np.maximum(
                np.asarray(measure.get("weights", np.ones(len(locations))),
                           dtype=np.float64),
                1e-12,
            )
            weights /= weights.sum()
            centroids.append((weights[:, None] * locations).sum(axis=0))
            supports.append(float(measure.get(
                "effective_sample_count", measure.get("sample_count", 1)
            )))
        supports = np.maximum(np.asarray(supports, dtype=np.float64), 1e-12)
        supports /= supports.sum()
        location = np.sum(
            supports[:, None] * np.asarray(centroids), axis=0, keepdims=True
        )
        return {
            "locations": _normalise_rows(location).astype(np.float32),
            "weights": np.ones(1, dtype=np.float64),
            "sample_count": int(sum(float(item.get("sample_count", 0))
                                    for item in measures)),
            "effective_sample_count": float(sum(
                float(item.get("effective_sample_count",
                               item.get("sample_count", 0)))
                for item in measures
            )),
            "reliability": 1.0,
        }

    def mean_prototype_aggregation(self, client_measures):
        """Aggregate class prototypes without OT for a FedProto-style control.

        This intentionally performs no matching, rejection, entropy gating or
        barycenter optimisation.  It is the controlled arithmetic alternative
        needed to isolate the contribution of OT alignment.
        """
        if not client_measures:
            return self.global_measure
        kinds = {item.get("kind") for item in client_measures}
        if kinds == {"task_conditional"}:
            keys = sorted({
                (task_name, state)
                for item in client_measures
                for task_name, states in item.get("tasks", {}).items()
                for state in states
            })
            global_tasks = {}
            alignments = {
                item.get("client_id"): {
                    "kind": "task_conditional", "tasks": {},
                    "client_id": item.get("client_id"),
                    "candidate_group_count": sum(
                        len(states) for states in item.get("tasks", {}).values()
                    ),
                    "aligned_group_count": 0,
                }
                for item in client_measures if item.get("client_id") is not None
            }
            for task_name, state in keys:
                grouped = [
                    item["tasks"][task_name][state]
                    for item in client_measures
                    if state in item.get("tasks", {}).get(task_name, {})
                ]
                mean_measure = self._mean_measure(grouped)
                global_tasks.setdefault(task_name, {})[state] = mean_measure
                for item in client_measures:
                    client_id = item.get("client_id")
                    if (client_id in alignments and state in item.get(
                            "tasks", {}).get(task_name, {})):
                        alignments[client_id]["tasks"].setdefault(
                            task_name, {}
                        )[state] = dict(mean_measure)
                        alignments[client_id]["aligned_group_count"] += 1
            for alignment in alignments.values():
                candidate = alignment["candidate_group_count"]
                alignment["group_coverage"] = (
                    alignment["aligned_group_count"] / candidate
                    if candidate else 0.0
                )
            self.global_measure = {
                "kind": "task_conditional", "tasks": global_tasks,
                "sample_count": sum(int(item.get("sample_count", 0))
                                    for item in client_measures),
                "aggregation": "support_weighted_arithmetic_mean",
            }
            self.client_alignments = alignments
        elif all("locations" in item for item in client_measures):
            self.global_measure = self._mean_measure(client_measures)
            self.global_measure["aggregation"] = (
                "support_weighted_arithmetic_mean"
            )
            self.client_alignments = {
                item.get("client_id"): dict(self.global_measure)
                for item in client_measures if item.get("client_id") is not None
            }
        else:
            raise ValueError(
                "Mean prototype aggregation supports task_state or generic "
                "measures, not hierarchical phase measures"
            )
        self.last_transport_plans = []
        self.last_transport_cost = float("nan")
        self.last_transport_entropy = float("nan")
        self.last_alignment_reliability = 1.0
        self.last_unmatched_mass = 0.0
        self.last_rejected_groups = 0
        self.last_group_acceptance = 1.0
        return self.global_measure

    def alignment_for(self, client_id):
        """Return the most recent client-specific target induced by its OT plan."""
        return self.client_alignments.get(client_id, self.global_measure)

    def alternative_alignment_for(self, client_id):
        """Return the development-only same-support arithmetic target, if any."""
        return self.client_alternative_alignments.get(client_id)

    def dual_target_prototype_aggregation(self, client_measures):
        """Prepare OT and arithmetic targets over exactly the same support.

        This is deliberately a development-only operation for FedReST-E.  OT
        first establishes eligible client/task/state groups.  The arithmetic
        alternative is then computed only from those already eligible local
        measures; it cannot reintroduce an unsupported group rejected by OT.
        The primary alignment remains the ordinary OT target, while the
        alternative is retained separately for a receiver-side comparison.
        """
        if not client_measures:
            return self.global_measure
        if {item.get("kind") for item in client_measures} != {"task_conditional"}:
            raise ValueError(
                "dual-target aggregation supports task_state measures only"
            )

        ot_global = self.ot_prototype_aggregation(client_measures)
        ot_alignments = copy.deepcopy(self.client_alignments)
        alternatives = {
            client_id: {
                **copy.deepcopy(alignment),
                "tasks": {},
                "semantic_target_mode": "same_support_mean_candidate",
            }
            for client_id, alignment in ot_alignments.items()
        }
        by_client = {
            item.get("client_id"): item for item in client_measures
            if item.get("client_id") is not None
        }
        group_keys = sorted({
            (task_name, state)
            for alignment in ot_alignments.values()
            for task_name, states in alignment.get("tasks", {}).items()
            for state in states
        })
        for task_name, state in group_keys:
            eligible_ids = [
                client_id for client_id, alignment in ot_alignments.items()
                if state in alignment.get("tasks", {}).get(task_name, {})
                and client_id in by_client
            ]
            grouped = [
                by_client[client_id]["tasks"][task_name][state]
                for client_id in eligible_ids
                if state in by_client[client_id].get("tasks", {}).get(task_name, {})
            ]
            if not grouped:
                continue
            mean_measure = self._mean_measure(grouped)
            for client_id in eligible_ids:
                ot_measure = ot_alignments[client_id]["tasks"][task_name][state]
                candidate = dict(mean_measure)
                # Keep the first admission's step-size evidence.  The two
                # directions differ only in their semantic target, not in
                # support eligibility or client-level reliability.
                candidate.update({
                    "reliability": float(ot_measure.get("reliability", 0.0)),
                    "prototype_reliability": np.ones(1, dtype=np.float32),
                    "ot_alignment_reliability": float(
                        ot_measure.get("reliability", 0.0)
                    ),
                    "semantic_target_mode": "same_support_mean_candidate",
                    "same_support_client_count": len(grouped),
                })
                alternatives[client_id]["tasks"].setdefault(task_name, {})[
                    state
                ] = candidate

        self.client_alignments = ot_alignments
        self.client_alternative_alignments = alternatives
        self.global_measure = {
            **ot_global,
            "aggregation": "dual_target_ot_with_same_support_mean",
        }
        return self.global_measure

    def reliability_blended_prototype_aggregation(self, client_measures):
        """Blend an OT target with a support-weighted semantic fallback.

        Partial OT is informative about *which* local modes are safely
        corresponded, but a low correspondence reliability must not erase the
        entire semantic objective.  This parameter-free alternative preserves
        the OT target in proportion to its observed reliability and otherwise
        uses the support-weighted group centroid.  The latter is a generic
        shared semantic reference, not an asserted one-to-one match.  The
        client-side FPR remains responsible for deciding whether the resulting
        direction is acceptable for its anchor function.

        The routine is deliberately restricted to the task/state representation
        used by the corrected core.  It first obtains exactly the same OT plans
        and eligibility decisions as ``aggregate`` and then changes only the
        receiver target.  No new threshold or mixing hyperparameter is added:
        the already computed alignment reliability is the mixing coefficient.
        """
        if not client_measures:
            return self.global_measure
        kinds = {item.get("kind") for item in client_measures}
        if kinds != {"task_conditional"}:
            raise ValueError(
                "reliability-blended aggregation supports task_state measures"
            )

        # Preserve the complete OT computation and its diagnostics before
        # constructing the fallback target for each already accepted group.
        self.ot_prototype_aggregation(client_measures)
        ot_global = self.global_measure
        blended_tasks = {}
        fallback_weights = []

        keys = sorted({
            (task_name, state)
            for item in client_measures
            for task_name, states in item.get("tasks", {}).items()
            for state in states
        })
        for task_name, state in keys:
            grouped = []
            for item in client_measures:
                measure = item.get("tasks", {}).get(task_name, {}).get(state)
                if measure is None:
                    continue
                candidate = {**measure, "client_id": item.get("client_id")}
                if (self.reliability_gating and float(candidate.get(
                        "effective_sample_count",
                        candidate.get("sample_count", 0)))
                        < self.min_prototype_support):
                    continue
                grouped.append(candidate)
            if (not grouped or (self.reliability_gating
                                and len(grouped) < self.min_group_clients)):
                continue

            fallback = self._mean_measure(grouped)
            blended_group_locations = []
            for local in grouped:
                client_id = local.get("client_id")
                alignment = self.client_alignments.get(client_id)
                if alignment is None:
                    continue
                ot_measure = alignment.get("tasks", {}).get(
                    task_name, {}
                ).get(state)
                if ot_measure is None:
                    continue
                ot_reliability = float(np.clip(
                    ot_measure.get("reliability", 0.0), 0.0, 1.0
                ))
                ot_locations = _normalise_rows(ot_measure["locations"])
                fallback_locations = np.repeat(
                    fallback["locations"], len(ot_locations), axis=0
                )
                locations = _normalise_rows(
                    ot_reliability * ot_locations
                    + (1.0 - ot_reliability) * fallback_locations
                ).astype(np.float32)
                blended = dict(ot_measure)
                blended.update({
                    "locations": locations,
                    # Reliability chooses both the interpolation target and
                    # the shareable step size.  The fallback only changes the
                    # *directional reference*; it must not bypass the first
                    # admission decision by turning an unreliable semantic
                    # residual into a full-strength update.
                    "prototype_reliability": np.ones(
                        len(locations), dtype=np.float32
                    ),
                    "reliability": ot_reliability,
                    "ot_alignment_reliability": ot_reliability,
                    "semantic_fallback_weight": 1.0 - ot_reliability,
                    "semantic_target_mode": "reliability_blended",
                })
                alignment["tasks"].setdefault(task_name, {})[state] = blended
                blended_group_locations.append(locations)
                fallback_weights.append(1.0 - ot_reliability)
            if blended_group_locations:
                # This global entry is recorded for provenance only; clients
                # receive their own target above.
                blended_tasks.setdefault(task_name, {})[state] = {
                    **fallback,
                    "locations": _normalise_rows(np.mean(
                        np.concatenate(blended_group_locations, axis=0), axis=0,
                        keepdims=True,
                    )).astype(np.float32),
                    "aggregation": "reliability_blended_ot_mean",
                }

        self.global_measure = {
            "kind": "task_conditional",
            "tasks": blended_tasks,
            "sample_count": int(ot_global.get("sample_count", 0)),
            "aggregation": "reliability_blended_ot_mean",
        }
        self.last_semantic_fallback_weight = (
            float(np.mean(fallback_weights)) if fallback_weights else float("nan")
        )
        return self.global_measure

    def ot_prototype_aggregation(self, client_measures):
        """Align all client measures jointly and update their OT barycenter.

        Client sample counts determine client-level reliability, while cluster
        frequencies are the marginals of each local probability measure.
        """
        conditional_kinds = {
            item.get("kind") for item in client_measures
            if isinstance(item, dict) and item.get("kind") in {
                "task_conditional", "task_phase_conditional"
            }
        }
        if conditional_kinds:
            if len(conditional_kinds) != 1 or not all(
                    isinstance(item, dict)
                    and item.get("kind") in conditional_kinds
                    for item in client_measures):
                raise ValueError("Cannot mix generic and task-conditional measures")
            kind = next(iter(conditional_kinds))
            return self._aggregate_task_conditional(
                client_measures,
                phase_conditional=(kind == "task_phase_conditional"),
            )

        measures = [self._validate_measure(item) for item in client_measures]
        if not measures:
            return self.global_measure
        total_count = sum(item["sample_count"] for item in measures)
        client_weights = np.asarray(
            [item["sample_count"] for item in measures], dtype=np.float64
        )
        client_weights /= client_weights.sum()

        if self.global_measure is None:
            initial_locations, initial_weights = self._initial_support(
                measures, client_weights
            )
            self.global_measure = {
                "locations": initial_locations.astype(np.float32),
                "weights": initial_weights,
                "sample_count": total_count,
            }

        self.last_transport_plans = []
        old_locations = self.global_measure["locations"].astype(np.float64)
        locations = old_locations.copy()
        global_weights = self.global_measure["weights"].astype(np.float64)
        final_plans = []
        for _ in range(max(self.barycenter_steps, 1)):
            aligned_clients, plans = [], []
            for local in measures:
                cost = self._cost(locations, local["locations"])
                plan = sinkhorn_transport(
                    global_weights, local["weights"], cost, self.regularization
                )
                aligned = plan @ local["locations"]
                aligned /= np.maximum(plan.sum(axis=1, keepdims=True), 1e-12)
                aligned_clients.append(aligned)
                plans.append(plan)
            locations = sum(
                weight * aligned
                for weight, aligned in zip(client_weights, aligned_clients)
            )
            locations = _normalise_rows(locations)
            final_plans = plans

        blend = float(np.clip(self.momentum, 0.0, 1.0))
        locations = _normalise_rows(
            (1.0 - blend) * old_locations + blend * locations
        )
        self.last_transport_plans = final_plans
        self.global_measure = {
            "locations": locations.astype(np.float32),
            "weights": global_weights / global_weights.sum(),
            "sample_count": total_count,
        }
        # Convert each global-to-local coupling into one matched global target
        # per local prototype.  The next client round uses these targets rather
        # than discarding the semantic correspondence found by OT.
        self.client_alignments = {}
        refreshed_plans = []
        transport_costs, transport_entropies = [], []
        alignment_reliabilities, unmatched_masses = [], []
        for local in measures:
            cost = self._cost(
                self.global_measure["locations"], local["locations"]
            )
            balanced_plan = sinkhorn_transport(
                self.global_measure["weights"], local["weights"],
                cost, self.regularization,
            )
            plan = (
                partial_transport(
                    self.global_measure["weights"], local["weights"], cost,
                    self.max_transport_cost,
                )
                if self.reliability_gating else balanced_plan
            )
            refreshed_plans.append(plan)
            transported_mass = float(plan.sum())
            transport_costs.append(
                float((plan * cost).sum()) / max(transported_mass, 1e-12)
                if transported_mass > 0 else float("nan")
            )
            transport_entropies.append(float(
                -(balanced_plan * np.log(np.maximum(balanced_plan, 1e-12))).sum()
            ))
            local_mass = plan.sum(axis=0)
            matched = plan.T @ self.global_measure["locations"]
            matched /= np.maximum(local_mass[:, None], 1e-12)
            unmatched_columns = local_mass <= 1e-12
            matched[unmatched_columns] = local["locations"][unmatched_columns]
            if self.reliability_gating:
                accepted_fraction = np.clip(
                    local_mass / np.maximum(local["weights"], 1e-12), 0.0, 1.0
                )
                conditional = balanced_plan / np.maximum(
                    balanced_plan.sum(axis=0, keepdims=True), 1e-12
                )
                entropy_is_informative = (
                    balanced_plan.shape[0] > 1
                    and balanced_plan.shape[1] > 1
                )
                if entropy_is_informative:
                    entropy = -np.sum(
                        conditional * np.log(np.maximum(conditional, 1e-12)), axis=0
                    ) / np.log(balanced_plan.shape[0])
                    entropy_confidence = np.power(
                        np.clip(1.0 - entropy, 0.0, 1.0), self.entropy_power
                    )
                else:
                    # A singleton plan has zero mathematical entropy but does
                    # not provide evidence of an unambiguous correspondence.
                    # Keep entropy neutral and apply an explicit structural
                    # confidence penalty instead of treating zero as certainty.
                    entropy = np.zeros(balanced_plan.shape[1], dtype=np.float64)
                    entropy_confidence = np.ones(
                        balanced_plan.shape[1], dtype=np.float64
                    )
                structural_confidence = (
                    1.0 if entropy_is_informative else 0.5
                )
                displacement = np.diag(self._cost(local["locations"], matched))
                cost_reliability = np.exp(
                    -displacement / max(self.reliability_cost_scale, 1e-12)
                )
                effective_support = float(local.get(
                    "effective_sample_count", local["sample_count"]
                ))
                support_reliability = min(
                    effective_support
                    / max(float(self.min_prototype_support), 1.0), 1.0
                )
                coverage = int(getattr(self, "_active_group_clients", len(measures)))
                coverage_reliability = min(
                    float(coverage) / max(float(self.min_group_clients), 1.0), 1.0
                )
                if self.reliability_mode == "support_constant":
                    # Isomorphic reliability-only control: retain exactly the
                    # same supported groups and partial transport plan, but
                    # remove prototype-wise cost/entropy/support weighting.
                    prototype_reliability = np.ones(
                        len(local["locations"]), dtype=np.float64
                    )
                else:
                    prototype_reliability = (
                        accepted_fraction * entropy_confidence * cost_reliability
                        * support_reliability * coverage_reliability
                        * structural_confidence
                    )
                    prototype_reliability[
                        prototype_reliability < self.min_alignment_reliability
                    ] = 0.0
            else:
                prototype_reliability = np.ones(len(local["locations"]), dtype=np.float64)
                displacement = np.diag(self._cost(local["locations"], matched))
                entropy = np.zeros(len(local["locations"]), dtype=np.float64)
                accepted_fraction = np.ones(len(local["locations"]), dtype=np.float64)
                entropy_is_informative = False
            reliability = float(np.sum(
                local["weights"] * prototype_reliability
            ))
            unmatched_mass = float(np.clip(1.0 - transported_mass, 0.0, 1.0))
            alignment_reliabilities.append(reliability)
            unmatched_masses.append(unmatched_mass)
            alignment = {
                "locations": _normalise_rows(matched).astype(np.float32),
                "weights": local["weights"].copy(),
                "local_locations": local["locations"].copy(),
                # Preserve receiver-side evidence provenance.  These values
                # are diagnostics only; copying them into the returned
                # alignment does not change the transport plan or objective.
                "prototype_count": int(len(local["locations"])),
                "sample_count": int(local.get("sample_count", 0)),
                "effective_sample_count": float(local.get(
                    "effective_sample_count", local.get("sample_count", 0)
                )),
                "visible_sample_count": int(local.get(
                    "visible_sample_count", local.get("sample_count", 0)
                )),
                "pseudo_sample_count": int(local.get(
                    "pseudo_sample_count", 0
                )),
                "transport_plan": plan.copy(),
                "balanced_transport_plan": balanced_plan.copy(),
                "prototype_reliability": prototype_reliability.astype(np.float32),
                "reliability": reliability,
                "accepted_fraction": accepted_fraction.astype(np.float32),
                "prototype_displacement": displacement.astype(np.float32),
                "prototype_match_entropy": entropy.astype(np.float32),
                "entropy_is_informative": bool(entropy_is_informative),
                "unmatched_mass": unmatched_mass,
                "matched_mass": transported_mass,
                "transport_cost": transport_costs[-1],
            }
            if local["client_id"] is not None:
                self.client_alignments[local["client_id"]] = alignment
        self.last_transport_plans = refreshed_plans
        finite_costs = [value for value in transport_costs if np.isfinite(value)]
        self.last_transport_cost = (
            float(np.mean(finite_costs)) if finite_costs else float("nan")
        )
        self.last_transport_entropy = float(np.mean(transport_entropies))
        self.last_alignment_reliability = float(np.mean(alignment_reliabilities))
        self.last_unmatched_mass = float(np.mean(unmatched_masses))
        self.last_group_acceptance = 1.0
        return self.global_measure

    @staticmethod
    def _measure_centroid(measure):
        locations = _normalise_rows(measure["locations"])
        weights = np.maximum(
            np.asarray(measure.get("weights", np.ones(len(locations))),
                       dtype=np.float64),
            1e-12,
        )
        weights /= weights.sum()
        centroid = weights @ locations
        return centroid / max(float(centroid.sum()), 1e-12)

    def _cross_client_dispersion(self, measures):
        """Mean pairwise distance between client centroids."""
        if len(measures) < 2:
            return float("nan")
        centroids = np.asarray([
            self._measure_centroid(measure) for measure in measures
        ])
        distances = self._cost(centroids, centroids)
        upper = distances[np.triu_indices(len(centroids), k=1)]
        return float(upper.mean()) if len(upper) else float("nan")

    def _apply_phase_hierarchy(self, global_tasks, alignments,
                               grouped_by_key, previous_tasks):
        """Attach client-specific soft phase gates and state fallbacks.

        A phase is identifiable only when it improves on its parent state in
        three independent ways: lower client-specific OT cost, lower
        cross-client dispersion, and persistence across communication rounds.
        Positive-part relative gains make the phase coefficient exactly zero
        whenever the finer semantic partition adds no evidence.
        """
        diagnostics = []
        phase_keys = [
            key for key in grouped_by_key if key[2] != STATE_FALLBACK
        ]
        for task_name, state, phase in phase_keys:
            phase_group = grouped_by_key[(task_name, state, phase)]
            state_group = grouped_by_key.get(
                (task_name, state, STATE_FALLBACK), []
            )
            phase_by_client = {
                item.get("client_id"): item for item in phase_group
                if item.get("client_id") is not None
            }
            state_by_client = {
                item.get("client_id"): item for item in state_group
                if item.get("client_id") is not None
            }
            common_clients = sorted(set(phase_by_client) & set(state_by_client))
            phase_common = [phase_by_client[item] for item in common_clients]
            state_common = [state_by_client[item] for item in common_clients]
            phase_dispersion = self._cross_client_dispersion(phase_common)
            state_dispersion = self._cross_client_dispersion(state_common)
            if (len(common_clients) >= self.min_group_clients
                    and np.isfinite(phase_dispersion)
                    and np.isfinite(state_dispersion)
                    and state_dispersion > 1e-12):
                consistency = float(np.clip(
                    1.0 - phase_dispersion / state_dispersion, 0.0, 1.0
                ))
            else:
                consistency = 0.0
            client_coverage = float(
                len(common_clients) / max(len(state_by_client), 1)
            )

            phase_global = global_tasks.get(task_name, {}).get(
                state, {}
            ).get(phase)
            previous_state = previous_tasks.get(task_name, {}).get(state, {})
            previous_phase = (
                previous_state.get(phase)
                if isinstance(previous_state, dict) else None
            )
            if phase_global is not None and previous_phase is not None:
                current_centroid = self._measure_centroid(phase_global)
                previous_centroid = self._measure_centroid(previous_phase)
                drift = float(self._cost(
                    current_centroid[None, :], previous_centroid[None, :]
                )[0, 0])
                streak = int(previous_phase.get("temporal_streak", 1)) + 1
                maturity = min(
                    (streak - 1) / max(self.phase_temporal_warmup - 1, 1),
                    1.0,
                )
                temporal_persistence = float(
                    maturity * np.exp(
                        -drift / max(self.reliability_cost_scale, 1e-12)
                    )
                )
            else:
                drift = float("nan")
                streak = 1
                temporal_persistence = 0.0
            if phase_global is not None:
                phase_global.update({
                    "cross_client_consistency": consistency,
                    "phase_client_coverage": client_coverage,
                    "phase_dispersion": phase_dispersion,
                    "state_dispersion": state_dispersion,
                    "temporal_streak": streak,
                    "temporal_drift": drift,
                    "temporal_persistence": temporal_persistence,
                })

            group_gates = []
            for client_id in phase_by_client:
                client_tasks = alignments.get(client_id, {}).get("tasks", {})
                state_alignments = client_tasks.get(task_name, {}).get(state, {})
                phase_alignment = state_alignments.get(phase)
                fallback_alignment = state_alignments.get(STATE_FALLBACK)
                if phase_alignment is None:
                    continue
                phase_cost = float(phase_alignment.get(
                    "transport_cost", float("nan")
                ))
                state_cost = float(
                    fallback_alignment.get("transport_cost", float("nan"))
                    if fallback_alignment is not None else float("nan")
                )
                cost_gain = (
                    state_cost - phase_cost
                    if np.isfinite(state_cost) and np.isfinite(phase_cost)
                    else float("nan")
                )
                cost_score = (
                    float(np.clip(
                        cost_gain / max(abs(state_cost), 1e-12), 0.0, 1.0
                    ))
                    if np.isfinite(cost_gain) else 0.0
                )
                reliable_pair = bool(
                    fallback_alignment is not None
                    and float(fallback_alignment.get("reliability", 1.0)) > 0
                    and float(phase_alignment.get("reliability", 1.0)) > 0
                )
                evidence_product = (
                    cost_score * consistency * temporal_persistence
                    * client_coverage
                    if reliable_pair else 0.0
                )
                # A raw product is logically correct for conjunctive evidence
                # but numerically collapses several moderate confidences toward
                # zero.  Their geometric mean retains the exact abstention
                # property while keeping an interpretable [0, 1] soft gate.
                gate = (
                    float(evidence_product ** 0.25)
                    if evidence_product > 0 else 0.0
                )
                if not self.phase_hierarchy_gating:
                    gate = 1.0
                gate = float(np.clip(gate, 0.0, 1.0))
                phase_alignment.update({
                    "hierarchical_gate": gate,
                    "phase_cost_gain": cost_gain,
                    "phase_cost_score": cost_score,
                    "cross_client_consistency": consistency,
                    "phase_client_coverage": client_coverage,
                    "phase_dispersion": phase_dispersion,
                    "state_dispersion": state_dispersion,
                    "temporal_streak": streak,
                    "temporal_drift": drift,
                    "temporal_persistence": temporal_persistence,
                })
                group_gates.append(gate)
                diagnostics.append(phase_alignment)
            if phase_global is not None:
                phase_global["hierarchical_gate"] = (
                    float(np.mean(group_gates)) if group_gates else 0.0
                )
        return diagnostics

    def _aggregate_task_conditional(self, client_measures,
                                    phase_conditional=False):
        """Apply partial OT inside each appliance/state[/phase] group.

        Missing client states are absent from that group's marginal instead of
        being force-matched to a semantically different prototype.
        """
        previous_tasks = (
            self.global_measure.get("tasks", {})
            if isinstance(self.global_measure, dict)
            and self.global_measure.get("kind") == (
                "task_phase_conditional" if phase_conditional
                else "task_conditional"
            )
            else {}
        )
        if phase_conditional:
            keys = sorted({
                (task_name, state, phase)
                for item in client_measures
                for task_name, states in item.get("tasks", {}).items()
                for state, phases in states.items()
                for phase in phases
            })
        else:
            keys = sorted({
                (task_name, state, None)
                for item in client_measures
                for task_name, states in item.get("tasks", {}).items()
                for state in states
            })
        global_tasks = {}
        alignments = {
            item.get("client_id"): {
                "kind": ("task_phase_conditional" if phase_conditional
                         else "task_conditional"), "tasks": {},
                "client_id": item.get("client_id"),
                "candidate_group_count": int(sum(
                    len(phases) if phase_conditional else 1
                    for states in item.get("tasks", {}).values()
                    for phases in states.values()
                )),
                "aligned_group_count": 0,
            }
            for item in client_measures if item.get("client_id") is not None
        }
        plans, costs, entropies, reliabilities, unmatched = [], [], [], [], []
        grouped_by_key = {}
        rejected_groups = 0
        total_count = sum(int(item.get("sample_count", 0))
                          for item in client_measures)
        for task_name, state, phase in keys:
            grouped = []
            for item in client_measures:
                state_measure = item.get("tasks", {}).get(
                    task_name, {}
                ).get(state)
                if phase_conditional and state_measure is not None:
                    state_measure = state_measure.get(phase)
                if state_measure is None:
                    continue
                grouped.append({
                    **state_measure,
                    "client_id": item.get("client_id"),
                })
            if self.reliability_gating:
                grouped = [item for item in grouped if float(
                    item.get(
                        "effective_sample_count", item.get("sample_count", 0)
                    )
                ) >= self.min_prototype_support]
            if (not grouped or (self.reliability_gating
                                and len(grouped) < self.min_group_clients)):
                rejected_groups += 1
                continue
            grouped_by_key[(task_name, state, phase)] = grouped
            worker = CloudServer(
                regularization=self.regularization,
                momentum=self.momentum,
                barycenter_steps=self.barycenter_steps,
                reliability_gating=self.reliability_gating,
                reliability_mode=self.reliability_mode,
                min_group_clients=self.min_group_clients,
                min_prototype_support=self.min_prototype_support,
                max_transport_cost=self.max_transport_cost,
                reliability_cost_scale=self.reliability_cost_scale,
                min_alignment_reliability=self.min_alignment_reliability,
                entropy_power=self.entropy_power,
                phase_hierarchy_gating=self.phase_hierarchy_gating,
                phase_temporal_warmup=self.phase_temporal_warmup,
                distance=self.distance,
            )
            worker._active_group_clients = len(grouped)
            previous_state = previous_tasks.get(task_name, {}).get(state)
            worker.global_measure = (
                previous_state.get(phase)
                if phase_conditional and previous_state is not None
                else previous_state
            )
            group_global = worker.ot_prototype_aggregation(grouped)
            if phase_conditional:
                global_tasks.setdefault(task_name, {}).setdefault(
                    state, {}
                )[phase] = group_global
            else:
                global_tasks.setdefault(task_name, {})[state] = group_global
            plans.extend(worker.last_transport_plans)
            if np.isfinite(worker.last_transport_cost):
                costs.append(worker.last_transport_cost)
            if np.isfinite(worker.last_transport_entropy):
                entropies.append(worker.last_transport_entropy)
            if np.isfinite(worker.last_alignment_reliability):
                reliabilities.append(worker.last_alignment_reliability)
            if np.isfinite(worker.last_unmatched_mass):
                unmatched.append(worker.last_unmatched_mass)
            for client_id, alignment in worker.client_alignments.items():
                alignments[client_id]["aligned_group_count"] += 1
                if phase_conditional:
                    alignments[client_id]["tasks"].setdefault(
                        task_name, {}
                    ).setdefault(state, {})[phase] = alignment
                else:
                    alignments[client_id]["tasks"].setdefault(
                        task_name, {}
                    )[state] = alignment

        phase_diagnostics = (
            self._apply_phase_hierarchy(
                global_tasks, alignments, grouped_by_key, previous_tasks
            ) if phase_conditional else []
        )
        for alignment in alignments.values():
            candidate_count = int(alignment["candidate_group_count"])
            alignment["group_coverage"] = (
                float(alignment["aligned_group_count"] / candidate_count)
                if candidate_count else 0.0
            )
        self.global_measure = {
            "kind": ("task_phase_conditional" if phase_conditional
                     else "task_conditional"),
            "tasks": global_tasks,
            "sample_count": total_count,
        }
        self.client_alignments = alignments
        self.last_transport_plans = plans
        self.last_transport_cost = (
            float(np.mean(costs)) if costs else float("nan")
        )
        self.last_transport_entropy = (
            float(np.mean(entropies)) if entropies else float("nan")
        )
        self.last_alignment_reliability = (
            float(np.mean(reliabilities)) if reliabilities else 0.0
        )
        self.last_unmatched_mass = (
            float(np.mean(unmatched)) if unmatched else 1.0
        )
        self.last_rejected_groups = rejected_groups
        self.last_group_acceptance = (
            float((len(keys) - rejected_groups) / len(keys)) if keys else 0.0
        )
        if phase_diagnostics:
            self.last_phase_gate = float(np.mean([
                item["hierarchical_gate"] for item in phase_diagnostics
            ]))
            finite_gains = [
                item["phase_cost_gain"] for item in phase_diagnostics
                if np.isfinite(item["phase_cost_gain"])
            ]
            self.last_phase_cost_gain = (
                float(np.mean(finite_gains)) if finite_gains else float("nan")
            )
            self.last_phase_consistency = float(np.mean([
                item["cross_client_consistency"] for item in phase_diagnostics
            ]))
            self.last_phase_temporal_persistence = float(np.mean([
                item["temporal_persistence"] for item in phase_diagnostics
            ]))
            self.last_phase_zero_gate_rate = float(np.mean([
                item["hierarchical_gate"] <= 1e-12
                for item in phase_diagnostics
            ]))
        else:
            self.last_phase_gate = float("nan")
            self.last_phase_cost_gain = float("nan")
            self.last_phase_consistency = float("nan")
            self.last_phase_temporal_persistence = float("nan")
            self.last_phase_zero_gate_rate = float("nan")
        return self.global_measure

    aggregate = ot_prototype_aggregation
