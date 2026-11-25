"""Client-side training for self-supervised, semantic and personalised NILM."""

from __future__ import annotations

import copy
from collections import defaultdict
from typing import Dict, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from utils.jeffreys_loss import (
    pairwise_jeffreys,
    pairwise_simplex_distance,
    contrastive_loss_simplex,
    state_aware_contrastive_loss_simplex,
)
from utils.calibration import binary_metrics, select_macro_f1_threshold
from utils.event_metrics import event_detection_counts, event_metrics_from_counts


PHASE_NAMES = ("background", "startup", "stable", "pause", "shutdown")
STATE_FALLBACK = "__state__"


def infer_operating_phases(waveforms, labels, delta_threshold=0.01):
    """Infer deterministic load-shape phases without hidden appliance labels.

    The only task-specific information used is the already-visible centre
    state.  Startup/shutdown and pause cues come from the aggregate waveform,
    so phase prototypes do not consume labels from the unlabelled subset.
    """
    waveforms = np.asarray(waveforms, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    if waveforms.ndim == 3:
        waveforms = waveforms[:, 0, :]
    if waveforms.ndim != 2:
        raise ValueError("waveforms must have shape [N, L] or [N, 1, L]")
    if labels.ndim == 1:
        labels = labels[:, None]
    if labels.shape[0] != waveforms.shape[0]:
        raise ValueError("waveforms and labels must contain the same samples")
    if float(delta_threshold) <= 0:
        raise ValueError("delta_threshold must be positive")
    width = waveforms.shape[1]
    quarter = max(1, width // 4)
    centre_start = max(0, width // 2 - quarter // 2)
    centre_stop = min(width, centre_start + quarter)
    first = waveforms[:, :quarter].mean(axis=1)
    centre = waveforms[:, centre_start:centre_stop].mean(axis=1)
    last = waveforms[:, -quarter:].mean(axis=1)
    delta = last - first
    phases = np.full(labels.shape, -1, dtype=np.int8)
    threshold = float(delta_threshold)
    for task_index in range(labels.shape[1]):
        state = labels[:, task_index]
        off = state == 0
        on = state == 1
        phases[off, task_index] = PHASE_NAMES.index("background")
        pause = off & ((np.minimum(first, last) - centre) >= threshold)
        phases[pause, task_index] = PHASE_NAMES.index("pause")
        phases[on, task_index] = PHASE_NAMES.index("stable")
        phases[on & (delta >= threshold), task_index] = PHASE_NAMES.index("startup")
        phases[on & (delta <= -threshold), task_index] = PHASE_NAMES.index("shutdown")
    return phases


class ActivationSubspace:
    """Estimate layer-wise locally sensitive input subspaces from activations.

    For a layer ``y = Wx``, directions of ``W`` acting on the dominant span of
    local activations are function-sensitive.  FPR removes that component from
    the *global* gradient while leaving the local gradient unchanged.
    """

    def __init__(self, model: nn.Module, energy: float = 0.95,
                 max_rank: int = 32, max_samples: int = 512):
        self.energy = float(energy)
        self.max_rank = int(max_rank)
        self.max_samples = int(max_samples)
        self.samples: Dict[str, list[torch.Tensor]] = defaultdict(list)
        self.bases: Dict[str, torch.Tensor] = {}
        self.capture_enabled = True
        self.handles = []
        for name, module in model.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv1d)):
                self.handles.append(
                    module.register_forward_pre_hook(self._capture_hook(name, module))
                )

    def _capture_hook(self, name: str, module: nn.Module):
        def hook(_module, inputs):
            if not self.capture_enabled or not inputs:
                return
            activation = inputs[0].detach()
            if isinstance(module, nn.Conv1d):
                activation = F.pad(
                    activation,
                    (module.padding[0], module.padding[0]),
                    mode="constant",
                    value=0.0,
                )
                activation = activation.unfold(2, module.kernel_size[0], module.stride[0])
                # [B, C, L, K] -> one input patch per row.
                activation = activation.permute(0, 2, 1, 3).reshape(
                    -1, module.in_channels * module.kernel_size[0]
                )
            else:
                activation = activation.reshape(-1, activation.shape[-1])
            if activation.shape[0] > self.max_samples:
                indices = torch.linspace(
                    0, activation.shape[0] - 1, self.max_samples,
                    device=activation.device,
                ).long()
                activation = activation.index_select(0, indices)
            self.samples[name].append(activation.float().cpu())
        return hook

    def enable_capture(self):
        self.capture_enabled = True

    def disable_capture(self, clear=False):
        self.capture_enabled = False
        if clear:
            self.samples.clear()

    def update(self):
        """Turn the most recently captured activation samples into SVD bases."""
        for name, chunks in self.samples.items():
            if not chunks:
                continue
            values = torch.cat(chunks, dim=0)
            if values.shape[0] > self.max_samples:
                # Cover the complete capture stream instead of retaining only
                # the earliest forward pass in a batch.
                indices = torch.linspace(
                    0, values.shape[0] - 1, self.max_samples
                ).long()
                values = values.index_select(0, indices)
            # The uncentred second moment preserves high-response directions.
            try:
                _, singular_values, right_vectors = torch.linalg.svd(
                    values, full_matrices=False
                )
            except RuntimeError:
                continue
            energy = singular_values.square()
            if energy.sum() <= 0:
                continue
            cumulative = energy.cumsum(0) / energy.sum()
            rank = int(torch.searchsorted(
                cumulative, torch.tensor(self.energy)
            ).item()) + 1
            rank = min(rank, self.max_rank, right_vectors.shape[0])
            self.bases[name] = right_vectors[:rank].T.contiguous()
        self.samples.clear()

    def project(self, parameter_name: str, gradient: torch.Tensor,
                strength: float = 1.0) -> torch.Tensor:
        """Remove the locally sensitive component of a global weight gradient."""
        strength = float(np.clip(strength, 0.0, 1.0))
        if strength == 0.0:
            return gradient
        if parameter_name != "weight" and not parameter_name.endswith(".weight"):
            # The activation basis lives in a weight matrix's input space.  It
            # cannot justify suppressing biases or normalisation parameters.
            return gradient
        module_name = parameter_name.rsplit(".", 1)[0] if "." in parameter_name else ""
        basis = self.bases.get(module_name)
        if basis is None:
            return gradient
        matrix = gradient.reshape(gradient.shape[0], -1)
        basis = basis.to(device=matrix.device, dtype=matrix.dtype)
        if matrix.shape[1] != basis.shape[0]:
            return gradient
        sensitive = (matrix @ basis) @ basis.T
        projected = matrix - strength * sensitive
        return projected.reshape_as(gradient)

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


class TaskFisherSubspace:
    """Low-rank task-sensitive subspace built from balanced anchor scores.

    Unlike an activation-only basis, these directions are gradients of local
    class log-probabilities with respect to the shared parameters.  They
    therefore include downstream task sensitivity and can be used to project
    an *actual parameter update* after optimiser preconditioning.
    """

    def __init__(self, energy=0.95, max_rank=16):
        self.energy = float(energy)
        self.max_rank = int(max_rank)
        self.basis = None
        self.names = ()
        self.sizes = ()
        self.shapes = ()

    def update(self, model, anchor_inputs, anchor_labels, named_parameters):
        named_parameters = list(named_parameters)
        self.names = tuple(name for name, _ in named_parameters)
        self.sizes = tuple(parameter.numel() for _, parameter in named_parameters)
        self.shapes = tuple(parameter.shape for _, parameter in named_parameters)
        self.basis = None
        if anchor_inputs is None or anchor_labels is None or not named_parameters:
            return

        parameters = [parameter for _, parameter in named_parameters]
        was_training = model.training
        model.eval()
        directions = []
        labels = anchor_labels
        task_count = labels.shape[1] if labels.ndim > 1 else 1
        for task_index in range(task_count):
            task_labels = labels[:, task_index] if labels.ndim > 1 else labels
            for state in (0, 1):
                valid = task_labels.eq(state)
                if not valid.any():
                    continue
                logits = model(anchor_inputs)
                task_logits = logits[:, task_index] if logits.ndim == 3 else logits
                score = -F.log_softmax(task_logits[valid], dim=-1)[:, state].mean()
                gradients = torch.autograd.grad(
                    score, parameters, allow_unused=True, retain_graph=False
                )
                vector = torch.cat([
                    torch.zeros_like(parameter).reshape(-1)
                    if gradient is None else gradient.detach().reshape(-1)
                    for parameter, gradient in zip(parameters, gradients)
                ])
                norm = vector.norm()
                if torch.isfinite(norm) and norm > 1e-12:
                    directions.append(vector / norm)
        model.train(was_training)
        if not directions:
            return
        matrix = torch.stack(directions)
        try:
            _, singular_values, right_vectors = torch.linalg.svd(
                matrix, full_matrices=False
            )
        except RuntimeError:
            return
        energy = singular_values.square()
        if energy.sum() <= 0:
            return
        cumulative = energy.cumsum(0) / energy.sum()
        rank = int(torch.searchsorted(
            cumulative, torch.tensor(self.energy, device=cumulative.device)
        ).item()) + 1
        rank = min(rank, self.max_rank, right_vectors.shape[0])
        self.basis = right_vectors[:rank].T.contiguous().detach()

    def project(self, updates, strength=1.0):
        """Project a named parameter-update mapping outside the Fisher span."""
        if self.basis is None:
            return {name: value.clone() for name, value in updates.items()}
        strength = float(np.clip(strength, 0.0, 1.0))
        if strength == 0:
            return {name: value.clone() for name, value in updates.items()}
        reference = next(iter(updates.values()))
        pieces = []
        for name, size in zip(self.names, self.sizes):
            value = updates.get(name)
            pieces.append(
                torch.zeros(size, device=reference.device, dtype=reference.dtype)
                if value is None else value.reshape(-1)
            )
        vector = torch.cat(pieces)
        basis = self.basis.to(device=vector.device, dtype=vector.dtype)
        projected = vector - strength * basis @ (basis.T @ vector)
        result = {}
        offset = 0
        for name, size, shape in zip(self.names, self.sizes, self.shapes):
            result[name] = projected[offset:offset + size].reshape(shape)
            offset += size
        return result


class LocalClient:
    """A federated client combining local SSL, supervision, global OT and FPR."""

    def __init__(self, client_id, model, train_loader, test_loader=None,
                 device="cpu", learning_rate=1e-3, global_learning_rate=0.025,
                 mask_ratio=0.25,
                 mask_mode="block",
                 temperature=0.5, reconstruction_weight=0.1,
                 contrastive_weight=0.1, supervised_weight=1.0,
                 contrastive_mode="state_aware",
                 semantic_weight=0.1, labelled_fraction=1.0,
                 fpr_energy=0.95, fpr_strength=0.5,
                 fpr_projection_mode="projected",
                 fpr_norm_ratio=0.5, fpr_drift_budget=1e-4,
                 fpr_relative_drift_ratio=0.01,
                 fpr_loss_tolerance=0.0, fpr_backtrack_factor=0.5,
                 fpr_backtrack_steps=6, fpr_anchor_per_group=8,
                 class_balance=True, personalization_mode="fedbn",
                 calibration_loader=None, fpr_calibration_audit=False,
                 phase_delta_threshold=0.01,
                 phase_clusters=2, phase_min_support=8,
                 phase_min_visible_support=2,
                 prototype_dense_stride=30,
                 prototype_max_dense_windows=2000,
                 prototype_pseudo_confidence=0.85,
                 prototype_pseudo_weight=0.5,
                 prototype_pseudo_ratio_cap=4.0,
                 crossfit_pseudo_reliability=False,
                 weight_task_state_pseudo_support=True,
                 phase_submeter_anchors=True,
                 phase_functional_gating=True,
                 phase_utility_holdout_fraction=0.2,
                 phase_utility_min_anchors=2,
                 phase_utility_momentum=0.5,
                 phase_utility_step=0.1,
                 phase_utility_batch_size=8,
                 phase_utility_history_batches=16,
                 phase_event_gating=False,
                 phase_parameter_gating=False,
                 phase_joint_update_gating=False,
                 fpr_event_guard_mode="enforce",
                 phase_residual_enabled=True, local_optimizer="adam",
                 fedprox_mu=0.0, scaffold=False,
                 semantic_distance="jeffreys",
                 contrastive_distance="jeffreys",
                 task_resolved_semantic_routing=False,
                 task_semantic_utility_mode="off",
                 dual_target_admission=False,
                 ssl_loader=None, ssl_dense_weight=1.0,
                 temporal_loader=None, temporal_consistency_weight=0.0,
                 temporal_consistency_temperature=0.02,
                 has_boundary_targets=False, boundary_weight=0.0):
        self.client_id = client_id
        self.model = model.to(device)
        self.train_loader = train_loader
        # Dense SSL windows carry only hidden labels.  They are never used for
        # supervised loss, prototype support, anchors, calibration, or tests.
        self.ssl_loader = ssl_loader
        self.ssl_dense_weight = float(ssl_dense_weight)
        # This independent stream contains only neighbouring aggregate inputs.
        # It is deliberately separate from sparse labels and semantic anchors.
        self.temporal_loader = temporal_loader
        self.temporal_consistency_weight = float(temporal_consistency_weight)
        self.temporal_consistency_temperature = float(
            temporal_consistency_temperature
        )
        self.has_boundary_targets = bool(has_boundary_targets)
        self.boundary_weight = float(boundary_weight)
        self.test_loader = test_loader
        self.calibration_loader = calibration_loader
        self.fpr_calibration_audit = bool(fpr_calibration_audit)
        self.device = torch.device(device)
        self.mask_ratio = float(mask_ratio)
        self.mask_mode = str(mask_mode).lower()
        self.temperature = float(temperature)
        self.reconstruction_weight = float(reconstruction_weight)
        self.contrastive_weight = float(contrastive_weight)
        self.contrastive_mode = str(contrastive_mode).lower()
        self.supervised_weight = float(supervised_weight)
        self.semantic_weight = float(semantic_weight)
        self.labelled_fraction = float(labelled_fraction)
        self.fpr_strength = float(fpr_strength)
        self.fpr_projection_mode = str(fpr_projection_mode).lower()
        if self.fpr_projection_mode not in {"projected", "audit_unprojected"}:
            raise ValueError(
                "fpr_projection_mode must be 'projected' or 'audit_unprojected'"
            )
        self.global_learning_rate = float(global_learning_rate)
        self.fpr_norm_ratio = float(fpr_norm_ratio)
        self.fpr_drift_budget = float(fpr_drift_budget)
        self.fpr_relative_drift_ratio = float(fpr_relative_drift_ratio)
        self.fpr_loss_tolerance = float(fpr_loss_tolerance)
        self.fpr_backtrack_factor = float(fpr_backtrack_factor)
        self.fpr_backtrack_steps = int(fpr_backtrack_steps)
        self.personalization_mode = str(personalization_mode).lower()
        self.phase_delta_threshold = float(phase_delta_threshold)
        self.phase_clusters = int(phase_clusters)
        self.phase_min_support = float(phase_min_support)
        self.phase_min_visible_support = int(phase_min_visible_support)
        self.prototype_dense_stride = int(prototype_dense_stride)
        self.prototype_max_dense_windows = int(prototype_max_dense_windows)
        self.prototype_pseudo_confidence = float(prototype_pseudo_confidence)
        self.prototype_pseudo_weight = float(prototype_pseudo_weight)
        self.prototype_pseudo_ratio_cap = float(prototype_pseudo_ratio_cap)
        # Opt-in: derive pseudo-state evidence from visible anchors only.
        # The frozen core keeps its historical confidence-weighted behaviour.
        self.crossfit_pseudo_reliability = bool(crossfit_pseudo_reliability)
        self.weight_task_state_pseudo_support = bool(
            weight_task_state_pseudo_support
        )
        self.phase_submeter_anchors = bool(phase_submeter_anchors)
        self.phase_functional_gating = bool(phase_functional_gating)
        self.phase_utility_holdout_fraction = float(
            phase_utility_holdout_fraction
        )
        self.phase_utility_min_anchors = int(phase_utility_min_anchors)
        self.phase_utility_momentum = float(phase_utility_momentum)
        self.phase_utility_step = float(phase_utility_step)
        self.phase_utility_batch_size = int(phase_utility_batch_size)
        self.phase_utility_history_batches = int(
            phase_utility_history_batches
        )
        self.phase_event_gating = bool(phase_event_gating)
        self.phase_parameter_gating = bool(phase_parameter_gating)
        self.phase_joint_update_gating = bool(phase_joint_update_gating)
        self.fpr_event_guard_mode = str(fpr_event_guard_mode).lower()
        self.phase_residual_enabled = bool(phase_residual_enabled)
        self.learning_rate = float(learning_rate)
        self.local_optimizer = str(local_optimizer).lower()
        self.fedprox_mu = float(fedprox_mu)
        self.scaffold_enabled = bool(scaffold)
        self.semantic_distance = str(semantic_distance).lower()
        self.contrastive_distance = str(contrastive_distance).lower()
        # Optional J16 task-resolved residual.  The default preserves the
        # previously registered scalar client-level routing exactly.
        self.task_resolved_semantic_routing = bool(
            task_resolved_semantic_routing
        )
        self.task_semantic_utility_mode = str(
            task_semantic_utility_mode
        ).lower()
        # FedReST-E development branch: retain a separately constructed,
        # training-only gate panel for comparing two server-supplied semantic
        # directions.  This is opt-in and leaves the frozen FedReST path
        # unchanged.
        self.dual_target_admission = bool(dual_target_admission)
        if sum((self.phase_event_gating, self.phase_parameter_gating,
                self.phase_joint_update_gating)) > 1:
            raise ValueError(
                "phase event, parameter and joint-update gates are mutually exclusive"
            )
        if self.fpr_event_guard_mode not in {"off", "audit", "enforce"}:
            raise ValueError(
                "fpr_event_guard_mode must be 'off', 'audit' or 'enforce'"
            )
        if not 0.0 <= self.labelled_fraction <= 1.0:
            raise ValueError("labelled_fraction must be in [0, 1]")
        if not 0.0 <= self.mask_ratio <= 1.0:
            raise ValueError("mask_ratio must be in [0, 1]")
        if self.mask_mode not in {"block", "random", "event"}:
            raise ValueError("mask_mode must be 'block', 'random' or 'event'")
        if self.contrastive_mode not in {"instance", "state_aware"}:
            raise ValueError("contrastive_mode must be 'instance' or 'state_aware'")
        if (self.fpr_norm_ratio < 0 or self.fpr_drift_budget < 0
                or self.fpr_relative_drift_ratio < 0):
            raise ValueError("FPR norm ratio and drift budgets must be non-negative")
        if self.global_learning_rate < 0:
            raise ValueError("global_learning_rate must be non-negative")
        if not 0 < self.fpr_backtrack_factor <= 1:
            raise ValueError("fpr_backtrack_factor must be in (0, 1]")
        if self.fpr_backtrack_steps < 0:
            raise ValueError("fpr_backtrack_steps must be non-negative")
        if self.personalization_mode not in {
                "none", "head", "bn", "head_bn", "fedbn"}:
            raise ValueError(
                "personalization_mode must be one of none, head, bn, "
                "head_bn or the legacy fedbn alias"
            )
        if self.local_optimizer not in {"adam", "sgd"}:
            raise ValueError("local_optimizer must be 'adam' or 'sgd'")
        if self.fedprox_mu < 0:
            raise ValueError("fedprox_mu must be non-negative")
        if self.ssl_dense_weight < 0:
            raise ValueError("ssl_dense_weight must be non-negative")
        if self.temporal_consistency_weight < 0:
            raise ValueError("temporal_consistency_weight must be non-negative")
        if self.temporal_consistency_temperature <= 0:
            raise ValueError(
                "temporal_consistency_temperature must be positive"
            )
        if self.boundary_weight < 0:
            raise ValueError("boundary_weight must be non-negative")
        if self.scaffold_enabled and self.local_optimizer != "sgd":
            raise ValueError("SCAFFOLD requires local_optimizer='sgd'")
        if self.semantic_distance not in {"jeffreys", "euclidean"}:
            raise ValueError(
                "semantic_distance must be 'jeffreys' or 'euclidean'"
            )
        if self.contrastive_distance not in {"jeffreys", "euclidean"}:
            raise ValueError(
                "contrastive_distance must be 'jeffreys' or 'euclidean'"
            )
        if self.task_semantic_utility_mode not in {"off", "audit", "enforce"}:
            raise ValueError(
                "task_semantic_utility_mode must be 'off', 'audit' or 'enforce'"
            )
        if self.phase_delta_threshold <= 0:
            raise ValueError("phase_delta_threshold must be positive")
        if self.phase_clusters < 2:
            raise ValueError("phase_clusters must be at least 2")
        if self.phase_min_support < 2:
            raise ValueError("phase_min_support must be at least 2")
        if self.phase_min_visible_support < 1:
            raise ValueError("phase_min_visible_support must be positive")
        if self.prototype_dense_stride <= 0:
            raise ValueError("prototype_dense_stride must be positive")
        if self.prototype_max_dense_windows < 0:
            raise ValueError("prototype_max_dense_windows must be non-negative")
        if not 0.5 <= self.prototype_pseudo_confidence <= 1.0:
            raise ValueError("prototype_pseudo_confidence must be in [0.5, 1]")
        if not 0.0 < self.prototype_pseudo_weight <= 1.0:
            raise ValueError("prototype_pseudo_weight must be in (0, 1]")
        if self.prototype_pseudo_ratio_cap < 0:
            raise ValueError("prototype_pseudo_ratio_cap must be non-negative")
        if not 0.0 <= self.phase_utility_holdout_fraction < 1.0:
            raise ValueError("phase_utility_holdout_fraction must be in [0, 1)")
        if self.phase_utility_min_anchors < 1:
            raise ValueError("phase_utility_min_anchors must be positive")
        if not 0.0 <= self.phase_utility_momentum < 1.0:
            raise ValueError("phase_utility_momentum must be in [0, 1)")
        if self.phase_utility_step <= 0:
            raise ValueError("phase_utility_step must be positive")
        if self.phase_utility_batch_size < 1:
            raise ValueError("phase_utility_batch_size must be positive")
        if self.phase_utility_history_batches < 2:
            raise ValueError("phase_utility_history_batches must be at least 2")
        optimizer_class = (
            torch.optim.Adam if self.local_optimizer == "adam"
            else torch.optim.SGD
        )
        self.optimizer = optimizer_class(
            self.model.parameters(), lr=self.learning_rate
        )
        self.scaffold_server_control = {}
        self.scaffold_client_control = {}
        self.scaffold_round_reference = {}
        self.scaffold_round_steps = 0
        self._last_scaffold_delta = {}
        self.subspace = ActivationSubspace(self.model, energy=fpr_energy)
        self.fisher_subspace = TaskFisherSubspace(energy=fpr_energy)
        # Capture is opened explicitly around local training forwards.  This
        # prevents validation/test and prototype activations from entering FPR.
        self.subspace.disable_capture(clear=True)
        self.anchor_inputs, self.anchor_labels = self._build_balanced_anchors(
            train_loader.dataset, int(fpr_anchor_per_group)
        )
        # This calibration panel is a read-only function probe. It never
        # enters Fisher-subspace construction, the semantic loss, or update
        # acceptance; it only records raw-versus-accepted update effects.
        self.fpr_calibration_audit_inputs = None
        self.fpr_calibration_audit_labels = None
        if self.fpr_calibration_audit and calibration_loader is not None:
            (
                self.fpr_calibration_audit_inputs,
                self.fpr_calibration_audit_labels,
            ) = self._build_balanced_anchors(
                calibration_loader.dataset, int(fpr_anchor_per_group)
            )
        self.class_weights = self._infer_class_weights(train_loader.dataset) \
            if class_balance else None
        self.last_metrics = {}
        dataset = train_loader.dataset
        self.task_names = tuple(getattr(dataset, "appliances", ()))
        self.available_task_names = set(getattr(
            dataset, "available_appliances", self.task_names
        ))
        (
            self.prototype_gate_holdout, self.phase_gate_inputs,
            self.phase_gate_labels, self.phase_gate_ids,
            self.phase_gate_task_mask, self.phase_gate_event_inputs,
            self.phase_gate_event_targets, self.phase_gate_event_valid,
        ) = self._build_phase_gate_anchors(dataset)
        self.last_phase_gate_diagnostics = []
        self.last_joint_phase_gate_diagnostics = []
        self.last_task_semantic_utility_diagnostics = []
        self.last_dual_target_diagnostics = []
        # This state is deliberately client-local: it tracks whether a phase
        # residual has repeatedly helped this client's own prediction
        # function, rather than turning a server-side geometric score into a
        # universal semantic truth.
        self.phase_utility_state = {}

    def _update_phase_utility_evidence(self, key, utility, prebatched=False):
        """Update fixed-batch sequential evidence without pseudo-replication.

        The held-out anchors and their deterministic mini-batch partition are
        reused each communication round.  Re-observing those same batches is
        a repeated measurement, not a new independent sample.  We therefore
        update one estimate per fixed batch and use the dispersion across
        those batch identities for the confidence bound.  Round-to-round
        variation is retained as an instability penalty, never as additional
        sample support.
        """
        values = utility.detach().float().clamp(-1.0, 1.0).cpu().numpy()
        if not len(values):
            raise ValueError("phase utility evidence cannot be empty")
        current_mean = float(values.mean())
        current_se = float(
            values.std(ddof=0) / max(len(values) ** 0.5, 1.0)
        )
        batch_means = (
            [float(value) for value in values]
            if prebatched else [
                float(values[start:start + self.phase_utility_batch_size].mean())
                for start in range(0, len(values), self.phase_utility_batch_size)
            ]
        )
        previous = self.phase_utility_state.get(key, {
            "batch_estimates": [], "round_history": [],
            "active": False, "score": 0.0,
        })
        previous_batches = list(previous.get("batch_estimates", []))
        if len(previous_batches) == len(batch_means):
            batch_estimates = [
                self.phase_utility_momentum * float(old)
                + (1.0 - self.phase_utility_momentum) * float(new)
                for old, new in zip(previous_batches, batch_means)
            ]
        else:
            # A support change gives a new deterministic partition.  Do not
            # align unrelated batches by position or inherit their certainty.
            batch_estimates = list(batch_means)
        round_history = [
            *previous.get("round_history", []), current_mean,
        ][-self.phase_utility_history_batches:]
        sequential_mean = float(np.mean(batch_estimates))
        cross_batch_se = (
            float(np.std(batch_estimates, ddof=0)
                  / len(batch_estimates) ** 0.5)
            if len(batch_estimates) > 1 else current_se
        )
        temporal_instability = (
            float(np.std(round_history, ddof=0))
            if len(round_history) > 1 else 0.0
        )
        # The maximum makes the bound conservative under both heterogeneous
        # anchors and a changing model/alignment across communication rounds.
        sequential_se = max(
            cross_batch_se, current_se, temporal_instability,
        )
        sequential_lcb = sequential_mean - sequential_se
        sequential_ucb = sequential_mean + sequential_se
        active = bool(previous["active"])
        enough_independent_batches = len(batch_estimates) >= 2
        if enough_independent_batches and sequential_lcb > 0.0:
            active = True
        elif sequential_ucb < 0.0:
            active = False
        # Hysteresis remembers the qualitative state, but ambiguous evidence
        # is not allowed to keep applying a residual.  Only the conservative
        # positive lower bound controls actual sharing strength.
        score = (
            float(np.clip(sequential_lcb, 0.0, 1.0))
            if active and enough_independent_batches else 0.0
        )
        state = {
            "batch_estimates": batch_estimates,
            "round_history": round_history,
            "active": active, "score": score,
            "mean": sequential_mean, "se": sequential_se,
            "lcb": sequential_lcb, "ucb": sequential_ucb,
        }
        self.phase_utility_state[key] = state
        return {
            "current_mean": current_mean, "current_se": current_se,
            "batch_count": len(batch_means),
            "history_count": len(round_history),
            "sequential_mean": sequential_mean,
            "sequential_se": sequential_se,
            "sequential_lcb": sequential_lcb,
            "sequential_ucb": sequential_ucb,
            "active": active, "score": score,
        }

    def _build_phase_gate_anchors(self, dataset):
        """Reserve labelled, task-specific anchors outside prototype mining."""
        required = (
            hasattr(dataset, "phase_gate_holdout_mask")
            and hasattr(dataset, "visible_submeter_phase_labels")
            and hasattr(dataset, "raw_window")
        )
        if not required:
            return (None,) * 8
        holdout = dataset.phase_gate_holdout_mask(
            fraction=self.phase_utility_holdout_fraction,
            min_gate_anchors=self.phase_utility_min_anchors,
            min_prototype_anchors=self.phase_min_visible_support,
        )
        indices = np.flatnonzero(holdout.any(axis=1))
        if not len(indices):
            return holdout, None, None, None, None, None, None, None
        phases = dataset.visible_submeter_phase_labels(indices)
        labels = np.asarray(dataset._visible_labels)[indices]
        inputs = torch.stack([
            dataset.raw_window(int(index)) for index in indices
        ])
        event_inputs = event_targets = event_valid = None
        if ((self.phase_event_gating or self.phase_parameter_gating
             or self.phase_joint_update_gating
             or self.fpr_event_guard_mode != "off"
             or self.task_semantic_utility_mode != "off"
             or self.dual_target_admission)
                and hasattr(dataset, "phase_event_windows")):
            event_views = [
                dataset.phase_event_windows(int(index)) for index in indices
            ]
            event_inputs = torch.stack([item[0] for item in event_views])
            event_valid = torch.stack([item[1] for item in event_views])
            event_targets = np.full(
                (len(indices), 3, labels.shape[1]), -1, dtype=np.int8
            )
            for row in range(len(indices)):
                for task_index in np.flatnonzero(holdout[indices[row]]):
                    state = int(labels[row, task_index])
                    phase_index = int(phases[row, task_index])
                    if state < 0 or not 0 <= phase_index < len(PHASE_NAMES):
                        continue
                    phase_name = PHASE_NAMES[phase_index]
                    left = centre = right = state
                    if phase_name == "startup":
                        left, centre, right = 0, 1, 1
                    elif phase_name == "shutdown":
                        left, centre, right = 1, 1, 0
                    elif phase_name == "pause":
                        left, centre, right = 1, 0, 1
                    event_targets[row, :, task_index] = (
                        left, centre, right
                    )
        return (
            holdout,
            inputs.to(self.device),
            torch.as_tensor(labels, dtype=torch.long, device=self.device),
            torch.as_tensor(phases, dtype=torch.long, device=self.device),
            torch.as_tensor(holdout[indices], dtype=torch.bool,
                            device=self.device),
            (event_inputs.to(self.device)
             if event_inputs is not None else None),
            (torch.as_tensor(event_targets, dtype=torch.long,
                             device=self.device)
             if event_targets is not None else None),
            (event_valid.to(self.device)
             if event_valid is not None else None),
        )

    def _build_balanced_anchors(self, dataset, per_group):
        """Build a deterministic task/state-balanced local function memory."""
        labels = getattr(dataset, "_visible_labels", None)
        if labels is None or not hasattr(dataset, "raw_window") or per_group <= 0:
            return None, None
        labels = np.asarray(labels)
        if labels.ndim == 1:
            labels = labels[:, None]
        selected = set()
        base_seed = int(getattr(dataset, "label_seed", 0)) + 7919 * self.client_id
        for task_index in range(labels.shape[1]):
            for state in (0, 1):
                candidates = np.flatnonzero(labels[:, task_index] == state)
                if not len(candidates):
                    continue
                count = min(per_group, len(candidates))
                rng = np.random.default_rng(
                    base_seed + 101 * task_index + 17 * state
                )
                selected.update(int(index) for index in rng.choice(
                    candidates, size=count, replace=False
                ))
        if not selected:
            return None, None
        indices = sorted(selected)
        inputs = torch.stack([dataset.raw_window(index) for index in indices])
        anchor_labels = torch.as_tensor(labels[indices], dtype=torch.long)
        if getattr(dataset, "_visible_labels", np.empty((0,))).ndim == 1:
            anchor_labels = anchor_labels.squeeze(1)
        return inputs.to(self.device), anchor_labels.to(self.device)

    def _is_shared_name(self, name):
        # ``fedbn`` is retained as a backward-compatible alias for the old
        # project behaviour: private classifier heads plus private BN.  The
        # explicit modes make paper baselines unambiguous: ``none`` is true
        # FedAvg, ``bn`` is standard FedBN, and ``head`` is FedPer-style.
        private_head = self.personalization_mode in {
            "head", "head_bn", "fedbn"
        }
        private_bn = self.personalization_mode in {
            "bn", "head_bn", "fedbn"
        }
        if private_head and (
                name.startswith("fc.") or name.startswith("task_fc.")):
            return False
        if private_bn:
            for module_name, module in self.model.named_modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    prefix = f"{module_name}." if module_name else ""
                    if name.startswith(prefix):
                        return False
        return True

    def configure_scaffold(self, server_control=None):
        """Start one SCAFFOLD round from the currently broadcast model.

        Control variates exist only for parameters that participate in model
        aggregation.  Keeping private heads/BN outside this map prevents an
        accidental personalization leak into the server control.
        """
        if not self.scaffold_enabled:
            return
        shared = self._shared_named_parameters()
        supplied = server_control or {}
        self.scaffold_server_control = {
            name: supplied.get(name, torch.zeros_like(parameter.detach().cpu()))
            .to(self.device, dtype=parameter.dtype)
            for name, parameter in shared
        }
        for name, parameter in shared:
            if name not in self.scaffold_client_control:
                self.scaffold_client_control[name] = torch.zeros_like(
                    parameter.detach()
                )
            else:
                self.scaffold_client_control[name] = (
                    self.scaffold_client_control[name]
                    .to(self.device, dtype=parameter.dtype)
                )
        self.scaffold_round_reference = {
            name: parameter.detach().clone() for name, parameter in shared
        }
        self.scaffold_round_steps = 0
        self._last_scaffold_delta = {}

    def scaffold_control_delta(self):
        """Finish a SCAFFOLD round and return the client-control delta."""
        if not self.scaffold_enabled or self.scaffold_round_steps <= 0:
            return {}
        denominator = self.learning_rate * self.scaffold_round_steps
        updated, delta = {}, {}
        for name, parameter in self._shared_named_parameters():
            old = self.scaffold_client_control[name]
            new = (
                old - self.scaffold_server_control[name]
                + (self.scaffold_round_reference[name] - parameter.detach())
                / max(denominator, 1e-12)
            )
            updated[name] = new.detach()
            delta[name] = (new - old).detach().cpu()
        self.scaffold_client_control.update(updated)
        self._last_scaffold_delta = delta
        return delta

    def _shared_named_parameters(self):
        return [
            (name, parameter) for name, parameter in self.model.named_parameters()
            if self._is_shared_name(name)
        ]

    def _infer_class_weights(self, dataset):
        """Compute capped inverse-frequency weights without materialising windows."""
        if hasattr(dataset, "class_counts"):
            counts = np.asarray(dataset.class_counts(visible_only=True), dtype=np.float64)
            weights = np.ones_like(counts, dtype=np.float64)
            for task_index, row in enumerate(counts):
                if row.sum() <= 0:
                    continue
                task_weights = row.sum() / (len(row) * np.maximum(row, 1.0))
                task_weights = np.minimum(task_weights, 20.0)
                weights[task_index] = task_weights / task_weights.mean()
            return torch.as_tensor(weights, dtype=torch.float32, device=self.device)
        if not hasattr(dataset, "segments"):
            return None
        counts = np.zeros(4, dtype=np.float64)
        for _, target, _ in dataset.segments:
            classes = np.digitize(target, bins=(15.0, 200.0, 1000.0))
            counts += np.bincount(classes, minlength=4)
        if not counts.any():
            return None
        weights = counts.sum() / (len(counts) * np.maximum(counts, 1.0))
        weights = np.minimum(weights, 20.0)
        weights /= weights.mean()
        return torch.as_tensor(weights, dtype=torch.float32, device=self.device)

    def _readonly_training_batches(self, max_samples=None):
        """Yield deterministic raw windows without advancing training RNG state."""
        dataset = self.train_loader.dataset
        total = len(dataset) if max_samples is None else min(
            len(dataset), int(max_samples)
        )
        batch_size = int(self.train_loader.batch_size or 1)
        labels = getattr(dataset, "_visible_labels", None)
        if hasattr(dataset, "raw_window") and labels is not None:
            for start in range(0, total, batch_size):
                stop = min(start + batch_size, total)
                indices = range(start, stop)
                inputs = torch.stack([dataset.raw_window(index) for index in indices])
                targets = torch.as_tensor(
                    np.asarray(labels[start:stop]), dtype=torch.long
                )
                yield inputs, targets
            return

        # Compatibility path for synthetic/legacy datasets.  Restore global
        # RNG state because their __getitem__ implementations may augment.
        cpu_rng = torch.random.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=False, num_workers=0
        )
        seen = 0
        try:
            for inputs, _, targets in loader:
                take = min(len(inputs), total - seen)
                if take <= 0:
                    break
                yield inputs[:take], targets[:take]
                seen += take
                if seen >= total:
                    break
        finally:
            torch.random.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)

    def _masked_input(self, x, labels=None):
        if self.mask_mode == "random":
            mask = torch.rand_like(x) < self.mask_ratio
        else:
            # Contiguous missing spans cannot be solved by point-wise local
            # interpolation as easily as independent random masks.  Use one
            # independently positioned block per sample and input channel.
            width = x.shape[-1]
            block_width = max(1, min(width, int(round(width * self.mask_ratio))))
            mask = torch.zeros_like(x, dtype=torch.bool)
            if block_width >= width:
                mask.fill_(True)
            else:
                starts = torch.randint(
                    0, width - block_width + 1,
                    (x.shape[0], x.shape[1]), device=x.device,
                )
                if self.mask_mode == "event" and labels is not None:
                    visible_labels = labels
                    if visible_labels.ndim == 1:
                        visible_labels = visible_labels.unsqueeze(1)
                    active = visible_labels.eq(1).any(dim=1)
                    if active.any() and width > 1:
                        changes = (x[:, :, 1:] - x[:, :, :-1]).abs().mean(1)
                        event_centres = changes.argmax(dim=1) + 1
                        event_starts = (event_centres - block_width // 2).clamp(
                            0, width - block_width
                        )
                        starts[active] = event_starts[active].unsqueeze(1).expand(
                            -1, x.shape[1]
                        )
                positions = torch.arange(width, device=x.device).view(1, 1, -1)
                mask = ((positions >= starts.unsqueeze(-1))
                        & (positions < (starts + block_width).unsqueeze(-1)))
        # Guarantee at least one reconstruction target per sequence.
        empty = ~mask.flatten(1).any(dim=1)
        if empty.any():
            mask[empty, :, x.shape[-1] // 2] = True
        return x.masked_fill(mask, 0.0), mask

    def _local_objective(self, x, x_aug, labels, ssl_scale=1.0):
        ssl_scale = float(np.clip(ssl_scale, 0.0, 1.0))
        if self.reconstruction_weight > 0:
            masked_x, mask = self._masked_input(x, labels)
            reconstruction = self.model.reconstruct(masked_x)
            reconstruction_loss = F.smooth_l1_loss(
                reconstruction[mask], x[mask]
            )
        else:
            reconstruction_loss = x.new_zeros(())
        if self.contrastive_weight > 0:
            simplex = self.model.get_simplex(x=x)
            augmented_simplex = self.model.get_simplex(x=x_aug)
            if self.contrastive_mode == "state_aware":
                shared_contrastive = state_aware_contrastive_loss_simplex(
                    simplex, augmented_simplex, labels,
                    temperature=self.temperature,
                    distance=self.contrastive_distance,
                )
                task_simplex = self.model.get_task_simplex(x=x)
                augmented_task_simplex = self.model.get_task_simplex(x=x_aug)
                task_labels = labels if labels.ndim > 1 else labels.unsqueeze(1)
                task_losses = [
                    state_aware_contrastive_loss_simplex(
                        task_simplex[:, task_index],
                        augmented_task_simplex[:, task_index],
                        task_labels[:, task_index],
                        temperature=self.temperature,
                        distance=self.contrastive_distance,
                    )
                    for task_index in range(task_simplex.shape[1])
                ]
                contrastive_loss = 0.5 * (
                    shared_contrastive + torch.stack(task_losses).mean()
                )
            else:
                contrastive_loss = contrastive_loss_simplex(
                    simplex, augmented_simplex, temperature=self.temperature,
                    distance=self.contrastive_distance,
                )
        else:
            contrastive_loss = x.new_zeros(())

        supervised_loss = self._supervised_objective(x, labels)
        total = (
            ssl_scale * self.reconstruction_weight * reconstruction_loss
            + ssl_scale * self.contrastive_weight * contrastive_loss
            + self.supervised_weight * supervised_loss
        )
        return total, reconstruction_loss, contrastive_loss, supervised_loss

    def _temporal_consistency_objective(self, left, right):
        """Penalise isolated probability changes on stable aggregate input.

        Adjacent windows are paired from the same local training segment.  The
        aggregate difference supplies a continuous, label-free reliability
        weight: a rapid aggregate change receives negligible consistency
        pressure, whereas a stable interval discourages a one-window flip.
        """
        left_probabilities = torch.softmax(self.model(left), dim=-1)
        right_probabilities = torch.softmax(self.model(right), dim=-1)
        per_window_change = (left - right).abs().mean(dim=(1, 2))
        stable_weight = torch.exp(
            -per_window_change / self.temporal_consistency_temperature
        ).detach()
        discrepancy = (left_probabilities - right_probabilities).square()
        while stable_weight.ndim < discrepancy.ndim:
            stable_weight = stable_weight.unsqueeze(-1)
        weighted = stable_weight * discrepancy
        return weighted.sum() / stable_weight.sum().clamp_min(1e-8) / float(
            discrepancy[0].numel()
        )

    def _boundary_objective(self, x, targets):
        """Balanced start/stop BCE over explicitly visible adjacent pairs."""
        logits = self.model.boundary_logits(x=x)
        losses = []
        for task_index in range(logits.shape[1]):
            for boundary_index in range(2):
                target = targets[:, task_index, boundary_index]
                valid = target.ge(0)
                if not valid.any():
                    continue
                values = target[valid].float()
                positives = values.sum()
                negatives = values.numel() - positives
                # The cap prevents one rare transition from dominating a
                # local update while still countering boundary imbalance.
                positive_weight = (negatives / positives.clamp_min(1.0)).clamp(
                    min=1.0, max=10.0
                )
                losses.append(F.binary_cross_entropy_with_logits(
                    logits[valid, task_index, boundary_index], values,
                    pos_weight=positive_weight,
                ))
        return torch.stack(losses).mean() if losses else x.new_zeros(())

    def _supervised_objective(self, x, labels):
        """Classification loss over the immutable, explicitly visible labels."""
        if self.supervised_weight <= 0:
            return x.new_zeros(())
        logits = self.model(x)
        if logits.ndim == 2:
            labels = labels.view(-1)
            valid = labels.ge(0)
            if not valid.any():
                return x.new_zeros(())
            weights = self.class_weights
            if weights is not None and weights.ndim > 1:
                weights = weights[0]
            return F.cross_entropy(logits[valid], labels[valid], weight=weights)

        if labels.ndim == 1:
            labels = labels.unsqueeze(1)
        task_losses = []
        for task_index in range(logits.shape[1]):
            valid = labels[:, task_index].ge(0)
            if not valid.any():
                continue
            weights = None
            if self.class_weights is not None:
                weights = self.class_weights[task_index]
            task_losses.append(F.cross_entropy(
                logits[valid, task_index], labels[valid, task_index], weight=weights
            ))
        return torch.stack(task_losses).mean() if task_losses else x.new_zeros(())

    def shared_state_dict(self):
        """Return the federated representation state; classifier heads stay private."""
        return {
            name: value.detach().cpu().clone()
            for name, value in self.model.state_dict().items()
            if self._is_shared_name(name)
        }

    def private_state_dict(self):
        """Return personalised classifier and, in FedBN mode, BN state."""
        return {
            name: value.detach().cpu().clone()
            for name, value in self.model.state_dict().items()
            if not self._is_shared_name(name)
        }

    def load_shared_state_dict(self, shared_state):
        """Broadcast a server state without overwriting the personalised head."""
        if shared_state is None:
            return
        current = self.model.state_dict()
        unknown = sorted(set(shared_state) - set(current))
        if unknown:
            raise ValueError(f"Unknown shared model keys: {unknown}")
        current.update({name: value.to(current[name].device)
                        for name, value in shared_state.items()})
        self.model.load_state_dict(current)
        # Adam moments were accumulated around the previous local point and
        # must not silently pull newly broadcast shared parameters backwards.
        shared_names = set(shared_state)
        for name, parameter in self.model.named_parameters():
            if name in shared_names:
                self.optimizer.state.pop(parameter, None)

    def _aligned_measure_loss(self, probabilities, measure):
        """Differentiable sample-to-OT-target loss for one semantic measure."""
        locations = torch.as_tensor(
            measure["locations"], device=self.device, dtype=probabilities.dtype
        )
        weights = torch.as_tensor(
            measure.get("weights", np.ones(len(locations))),
            device=self.device, dtype=probabilities.dtype,
        )
        weights = weights.clamp_min(1e-8)
        weights = weights / weights.sum()
        group_reliability = float(measure.get("reliability", 1.0))
        prototype_reliability = torch.as_tensor(
            measure.get("prototype_reliability", np.ones(len(locations))),
            device=self.device, dtype=probabilities.dtype,
        ).clamp_min(0.0)
        if "prototype_reliability" in measure:
            # The caller applies the absolute group coefficient.  Retain only
            # relative prototype confidence here so reliability is not counted
            # twice in the final semantic gradient.
            prototype_reliability = (
                prototype_reliability / max(group_reliability, 1e-8)
                if group_reliability > 0 else torch.zeros_like(prototype_reliability)
            )
        if "local_locations" in measure:
            local_locations = torch.as_tensor(
                measure["local_locations"], device=self.device,
                dtype=probabilities.dtype,
            )
            local_distances = self._semantic_distances(
                probabilities, local_locations
            )
            assignments = torch.softmax(
                -local_distances / max(self.temperature, 1e-6), dim=1
            ).detach()
            target_distances = self._semantic_distances(
                probabilities, locations
            )
            return (
                assignments * target_distances
                * prototype_reliability.unsqueeze(0)
            ).sum(1)
        distances = self._semantic_distances(probabilities, locations)
        tau = max(self.temperature, 1e-6)
        return -tau * torch.logsumexp(
            weights.log().unsqueeze(0) - distances / tau, dim=1
        )

    def _semantic_distances(self, first, second):
        """Return the configured prototype metric for controlled baselines."""
        if self.semantic_distance == "euclidean":
            return torch.cdist(first, second, p=2).square()
        return pairwise_jeffreys(first, second)

    def _semantic_objective(self, x, global_measure, labels=None,
                            phase_labels=None, phase_residual_scale=1.0,
                            task_indices=None):
        if global_measure is None:
            return x.new_zeros(())
        probabilities = self.model.get_simplex(x=x)
        conditional_kind = global_measure.get("kind")
        if conditional_kind in {"task_conditional", "task_phase_conditional"}:
            task_probabilities = self.model.get_task_simplex(x=x)
            logits = self.model(x)
            if logits.ndim != 3:
                return x.new_zeros(())
            posteriors = logits.softmax(dim=-1).detach()
            if labels is None:
                labels = torch.full(
                    logits.shape[:2], -1, dtype=torch.long, device=self.device
                )
            elif labels.ndim == 1:
                labels = labels.unsqueeze(1)
            permitted_tasks = (
                set(range(len(self.task_names))) if task_indices is None
                else {int(index) for index in task_indices}
            )
            if conditional_kind == "task_phase_conditional":
                visible = labels.ge(0)
                confidence, pseudo_state = posteriors.max(dim=-1)
                pseudo = (~visible) & confidence.ge(
                    self.prototype_pseudo_confidence
                )
                # Pseudo-labelled semantic gradients must remain subordinate
                # to visible local evidence.  Cap them separately per
                # task/state; a mini-batch with no visible anchor for a state
                # is therefore routed through no guessed state at all.
                capped_pseudo = torch.zeros_like(pseudo)
                for task_index in range(pseudo.shape[1]):
                    for state in (0, 1):
                        visible_count = int((
                            visible[:, task_index]
                            & labels[:, task_index].eq(state)
                        ).sum())
                        cap = int(np.floor(
                            self.prototype_pseudo_ratio_cap * visible_count
                        ))
                        candidates = torch.nonzero(
                            pseudo[:, task_index]
                            & pseudo_state[:, task_index].eq(state),
                            as_tuple=False,
                        ).flatten()
                        if cap <= 0 or not len(candidates):
                            continue
                        order = torch.argsort(
                            confidence[candidates, task_index],
                            descending=True, stable=True,
                        )
                        keep = candidates[order[:cap]]
                        capped_pseudo[keep, task_index] = True
                pseudo = capped_pseudo
                resolved = labels.clone()
                resolved[pseudo] = pseudo_state[pseudo]
                if phase_labels is not None:
                    phase_ids = phase_labels.to(
                        self.device, dtype=torch.long, non_blocking=True
                    )
                    if phase_ids.ndim == 1:
                        phase_ids = phase_ids.unsqueeze(1)
                    # A submeter phase is known only where the appliance state
                    # itself is visible. Unlabelled samples keep state-level
                    # sharing instead of borrowing aggregate events that may
                    # belong to a different appliance.
                    phase_ids = torch.where(
                        visible, phase_ids, torch.full_like(phase_ids, -1)
                    )
                else:
                    # Compatibility and aggregate-proxy ablation path.
                    phase_ids = torch.as_tensor(
                        infer_operating_phases(
                            x.detach().cpu().numpy(),
                            resolved.detach().cpu().numpy(),
                            delta_threshold=self.phase_delta_threshold,
                        ),
                        device=self.device, dtype=torch.long,
                    )
                evidence = torch.where(
                    visible,
                    torch.ones_like(confidence),
                    confidence * self.prototype_pseudo_weight,
                )
                evidence = evidence * resolved.ge(0).to(evidence.dtype)
                numerator = x.new_zeros(())
                denominator = x.new_zeros(())
                for task_index, task_name in enumerate(self.task_names):
                    if task_index not in permitted_tasks:
                        continue
                    if task_name not in self.available_task_names:
                        continue
                    task_measure = global_measure.get("tasks", {}).get(
                        task_name, {}
                    )
                    for state in (0, 1):
                        state_measure = task_measure.get(str(state))
                        if not state_measure:
                            continue
                        fallback = state_measure.get(STATE_FALLBACK)
                        unphased = (
                            resolved[:, task_index].eq(state)
                            & phase_ids[:, task_index].lt(0)
                        )
                        if fallback is not None and unphased.any():
                            losses = self._aligned_measure_loss(
                                task_probabilities[:, task_index], fallback
                            )
                            weights = (
                                evidence[:, task_index]
                                * unphased.to(evidence.dtype)
                                * float(fallback.get("reliability", 1.0))
                            )
                            numerator = numerator + (losses * weights).sum()
                            denominator = denominator + weights.sum()
                        for phase_index, phase_name in enumerate(PHASE_NAMES):
                            selected = (
                                resolved[:, task_index].eq(state)
                                & phase_ids[:, task_index].eq(phase_index)
                            )
                            if not selected.any():
                                continue
                            phase_measure = state_measure.get(phase_name)
                            components = []
                            if phase_measure is None:
                                if fallback is not None:
                                    components.append((
                                        fallback,
                                        float(fallback.get("reliability", 1.0)),
                                    ))
                            else:
                                # The server supplies a client-specific soft
                                # hierarchy gate.  A zero gate means the phase
                                # supplied no evidence beyond its parent state;
                                # it therefore receives exactly zero semantic
                                # gradient while the state fallback remains.
                                phase_gate = float(np.clip(
                                    phase_measure.get(
                                        "hierarchical_gate", 1.0
                                    ), 0.0, 1.0,
                                )) * float(np.clip(
                                    phase_residual_scale, 0.0, 1.0
                                ))
                                if fallback is not None:
                                    components.append((
                                        fallback,
                                        (1.0 - phase_gate) * float(
                                            fallback.get("reliability", 1.0)
                                        ),
                                    ))
                                components.append((
                                    phase_measure,
                                    phase_gate * float(
                                        phase_measure.get("reliability", 1.0)
                                    ),
                                ))
                            for measure, coefficient in components:
                                if coefficient <= 0:
                                    continue
                                losses = self._aligned_measure_loss(
                                    task_probabilities[:, task_index], measure
                                )
                                weights = (
                                    evidence[:, task_index]
                                    * selected.to(evidence.dtype)
                                    * coefficient
                                )
                                numerator = numerator + (losses * weights).sum()
                                denominator = denominator + weights.sum()
                return (
                    numerator / denominator.clamp_min(1e-8)
                    if float(denominator.detach()) > 0 else x.new_zeros(())
                )
            weighted_task_losses = []
            # Only task/state groups represented in the current mini-batch
            # may contribute to the normaliser.  Counting every measure that
            # happens to exist at the server dilutes an active group's
            # semantic gradient by unrelated, absent appliance states.
            # Besides being an optimisation error, that makes the effective
            # transport strength depend on batch composition rather than on
            # the evidence that actually generated the loss.
            active_reliabilities = []
            for task_index, task_name in enumerate(self.task_names):
                if task_index not in permitted_tasks:
                    continue
                if task_name not in self.available_task_names:
                    continue
                task_measure = global_measure.get("tasks", {}).get(task_name, {})
                if not task_measure:
                    continue
                visible = labels[:, task_index].ge(0)
                confidence, pseudo_state = posteriors[:, task_index].max(dim=-1)
                for state in (0, 1):
                    state_measure = task_measure.get(str(state))
                    if state_measure is None:
                        continue
                    measures = [state_measure]
                    measures = [measure for measure in measures
                                if float(measure.get("reliability", 1.0)) > 0]
                    if not measures:
                        continue
                    reliabilities = [float(measure.get("reliability", 1.0))
                                     for measure in measures]
                    state_reliability = float(np.mean(reliabilities))
                    sample_weight = (
                        (~visible) & confidence.ge(0.7) & pseudo_state.eq(state)
                    ).to(probabilities.dtype)
                    sample_weight = torch.where(
                        visible,
                        labels[:, task_index].eq(state).to(probabilities.dtype),
                        sample_weight,
                    )
                    if sample_weight.sum() <= 0:
                        continue
                    active_reliabilities.append(state_reliability)
                    phase_losses = torch.stack([
                        self._aligned_measure_loss(
                            task_probabilities[:, task_index], measure
                        ) for measure in measures
                    ], dim=1)
                    reliability_tensor = torch.as_tensor(
                        reliabilities, device=self.device,
                        dtype=phase_losses.dtype,
                    )
                    selected_phase = phase_losses.detach().argmin(dim=1)
                    losses = phase_losses.gather(
                        1, selected_phase.unsqueeze(1)
                    ).squeeze(1)
                    selected_reliability = reliability_tensor[selected_phase]
                    weighted_task_losses.append(
                        (losses * sample_weight * selected_reliability).sum()
                        / sample_weight.sum()
                    )
            reliability_sum = float(sum(active_reliabilities))
            return (
                torch.stack(weighted_task_losses).sum() / reliability_sum
                if weighted_task_losses and reliability_sum > 0
                else x.new_zeros(())
            )

        locations = torch.as_tensor(
            global_measure["locations"], device=self.device, dtype=x.dtype
        )
        weights = torch.as_tensor(
            global_measure.get("weights", np.ones(len(locations))),
            device=self.device,
            dtype=x.dtype,
        )
        weights = weights.clamp_min(1e-8)
        weights = weights / weights.sum()
        if "local_locations" in global_measure:
            local_locations = torch.as_tensor(
                global_measure["local_locations"], device=self.device, dtype=x.dtype
            )
            # The OT plan provides a correspondence from each local prototype
            # to its barycentric global target.  Soft local assignments retain
            # differentiability with respect to each sample representation.
            local_distances = self._semantic_distances(
                probabilities, local_locations
            )
            tau = max(self.temperature, 1e-6)
            assignments = torch.softmax(-local_distances / tau, dim=1).detach()
            target_distances = self._semantic_distances(
                probabilities, locations
            )
            return (assignments * target_distances).sum(1).mean()
        distances = self._semantic_distances(probabilities, locations)
        # Differentiable soft assignment to the OT-aligned global measure.
        tau = max(self.temperature, 1e-6)
        return -tau * torch.logsumexp(
            weights.log().unsqueeze(0) - distances / tau, dim=1
        ).mean()

    @staticmethod
    def _gradient_map(parameters: Iterable[tuple[str, nn.Parameter]]):
        return {
            name: None if parameter.grad is None else parameter.grad.detach().clone()
            for name, parameter in parameters
        }

    def _anchor_predictions(self):
        if self.anchor_inputs is None:
            return None
        was_training = self.model.training
        self.model.eval()
        with torch.no_grad():
            logits = self.model(self.anchor_inputs.to(self.device))
            probabilities = logits.softmax(dim=-1).detach()
        self.model.train(was_training)
        return probabilities

    def phase_gate_anchor_probabilities_by_task(self):
        """Return task-wise probabilities on training-only held-out anchors.

        This is an audit interface, not a training signal.  The phase-gate
        panel is created from visibly labelled training windows and reserved
        from prototype mining; calibration and evaluation windows are never
        available here.  Returned tensors retain their fixed anchor order so
        a caller can measure adjacent-round prediction drift without storing
        raw waveforms or labels.
        """
        required = (
            self.phase_gate_inputs is not None
            and self.phase_gate_labels is not None
            and self.phase_gate_task_mask is not None
        )
        if not required:
            return {}
        was_training = self.model.training
        self.model.eval()
        with torch.no_grad():
            logits = self.model(self.phase_gate_inputs)
            if logits.ndim == 2:
                logits = logits.unsqueeze(1)
            probabilities = logits.softmax(dim=-1).detach().cpu()
            labels = self.phase_gate_labels.detach().cpu()
            mask = self.phase_gate_task_mask.detach().cpu()
        self.model.train(was_training)
        if labels.ndim == 1:
            labels = labels.unsqueeze(1)
        if mask.ndim == 1:
            mask = mask.unsqueeze(1)
        result = {}
        for task_index, task_name in enumerate(self.task_names):
            if task_index >= probabilities.shape[1]:
                continue
            valid = mask[:, task_index] & labels[:, task_index].ge(0)
            if valid.any():
                result[task_name] = probabilities[valid, task_index, :].clone()
        return result

    def _anchor_metrics(self):
        """Return balanced-anchor probabilities and unweighted supervised loss."""
        return self._function_metrics(self.anchor_inputs, self.anchor_labels)

    def _function_metrics(self, inputs, labels):
        """Evaluate a labelled panel without changing optimisation state."""
        if inputs is None or labels is None:
            return None, None
        was_training = self.model.training
        self.model.eval()
        with torch.no_grad():
            logits = self.model(inputs)
            probabilities = logits.softmax(dim=-1)
            losses = []
            if logits.ndim == 2:
                labels = labels.reshape(-1)
                valid = labels.ge(0)
                if valid.any():
                    losses.append(F.cross_entropy(logits[valid], labels[valid]))
            else:
                if labels.ndim == 1:
                    labels = labels.unsqueeze(1)
                for task_index in range(logits.shape[1]):
                    valid = labels[:, task_index].ge(0)
                    if valid.any():
                        losses.append(F.cross_entropy(
                            logits[valid, task_index], labels[valid, task_index]
                        ))
            loss = float(torch.stack(losses).mean()) if losses else None
        self.model.train(was_training)
        return probabilities.detach(), loss

    def _calibration_audit_metrics(self):
        """Read-only, non-training function evidence for the FPR audit."""
        return self._function_metrics(
            self.fpr_calibration_audit_inputs,
            self.fpr_calibration_audit_labels,
        )

    @staticmethod
    def _prediction_drift(before, after):
        if before is None or after is None:
            return 0.0
        before = before.clamp_min(1e-8)
        after = after.clamp_min(1e-8)
        return float((0.5 * (
            (before * (before.log() - after.log())).sum(dim=-1)
            + (after * (after.log() - before.log())).sum(dim=-1)
        )).mean())

    @staticmethod
    def _update_norm(updates):
        return sum(float(value.square().sum()) for value in updates.values()) ** 0.5

    @staticmethod
    def _apply_updates(named_parameters, updates, scale=1.0):
        with torch.no_grad():
            for name, parameter in named_parameters:
                update = updates.get(name)
                if update is not None:
                    parameter.add_(update, alpha=float(scale))

    def _candidate_anchor_effect(self, named_parameters, updates, baseline_probs,
                                 baseline_loss, scale=1.0):
        self._apply_updates(named_parameters, updates, scale)
        probabilities, loss = self._anchor_metrics()
        self._apply_updates(named_parameters, updates, -float(scale))
        drift = self._prediction_drift(baseline_probs, probabilities)
        loss_delta = 0.0 if baseline_loss is None or loss is None else loss - baseline_loss
        return drift, float(loss_delta)

    def _candidate_calibration_audit_effect(
            self, named_parameters, updates, baseline_probs, baseline_loss,
            scale=1.0):
        """Measure candidate drift on the audit panel without using it."""
        if baseline_probs is None:
            return 0.0, 0.0
        self._apply_updates(named_parameters, updates, scale)
        probabilities, loss = self._calibration_audit_metrics()
        self._apply_updates(named_parameters, updates, -float(scale))
        drift = self._prediction_drift(baseline_probs, probabilities)
        loss_delta = (
            0.0 if baseline_loss is None or loss is None
            else float(loss - baseline_loss)
        )
        return drift, loss_delta

    def _select_dual_target_update(self, named_parameters, candidates,
                                   anchor_probabilities, anchor_loss):
        """Select an admissible OT/mean semantic update using local holdouts.

        ``candidates`` contains finite parameter-space updates, not prototype
        distances.  The comparison is therefore made at the same object that
        will be incorporated by the receiver.  All quantities are evaluated
        on the client-local phase-gate panel, which is excluded from prototype
        mining.  Test and calibration windows are never consulted here.
        """
        baseline = self._heldout_update_snapshot(named_parameters, {})
        diagnostics = []
        for index, (name, updates) in enumerate(candidates):
            drift, anchor_loss_delta = self._candidate_anchor_effect(
                named_parameters, updates, anchor_probabilities, anchor_loss,
            )
            topology = self._joint_update_counterfactual(
                named_parameters, {}, updates, state_snapshot=baseline,
            )
            classification_gain = float(topology.get(
                "classification_gain", float("nan")
            ))
            event_gain = float(topology.get("event_f1_gain", float("nan")))
            event_available = bool(
                topology.get("event_anchor_tasks", 0) > 0
                and np.isfinite(event_gain)
            )
            classification_safe = bool(
                np.isfinite(classification_gain)
                and classification_gain >= -1e-6
            )
            event_safe = bool(
                not event_available or (
                    event_gain >= -1e-12
                    and int(topology.get("false_negative_delta", 0)) <= 0
                    and float(topology.get("margin_q10_gain", 0.0)) >= -1e-6
                )
            )
            admissible = bool(classification_safe and event_safe)
            diagnostics.append({
                "candidate": name,
                "candidate_order": index,
                "admissible": admissible,
                "classification_safe": classification_safe,
                "event_available": event_available,
                "event_safe": event_safe,
                "anchor_drift": float(drift),
                "anchor_loss_delta": float(anchor_loss_delta),
                **topology,
            })

        admitted = [item for item in diagnostics if item["admissible"]]
        if not admitted:
            return {}, "zero", diagnostics
        # Event structure is the first criterion whenever the fixed panel
        # contains enough event views; classification gain breaks ties.  The
        # final negative order only makes ties deterministic and gives no
        # intrinsic preference to either transport target.
        def utility(item):
            event = item["event_f1_gain"] if item["event_available"] else 0.0
            classification = item["classification_gain"]
            return (event, classification, -int(item["candidate_order"]))

        selected = max(admitted, key=utility)
        selected_updates = next(
            updates for name, updates in candidates if name == selected["candidate"]
        )
        return selected_updates, selected["candidate"], diagnostics

    def _heldout_update_snapshot(self, named_parameters, updates):
        """Evaluate one finite shared update on all local gate anchors."""
        if self.phase_gate_inputs is None or self.phase_gate_task_mask is None:
            return None
        originals = {
            name: parameter.detach().clone()
            for name, parameter in named_parameters
        }
        self._apply_updates(named_parameters, updates)
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                logits = self.model(self.phase_gate_inputs)
                if logits.ndim == 2:
                    logits = logits.unsqueeze(1)
                labels = self.phase_gate_labels
                if labels.ndim == 1:
                    labels = labels.unsqueeze(1)
                valid = self.phase_gate_task_mask & labels.ge(0)
                losses = []
                per_task_classification_loss = {}
                per_task_anchor_count = {}
                for task_index in range(logits.shape[1]):
                    task_valid = valid[:, task_index]
                    if not task_valid.any():
                        continue
                    weight = (
                        self.class_weights[task_index]
                        if self.class_weights is not None
                        and self.class_weights.ndim > 1
                        else self.class_weights
                    )
                    task_loss = F.cross_entropy(
                        logits[task_valid, task_index],
                        labels[task_valid, task_index], weight=weight,
                    )
                    losses.append(task_loss)
                    per_task_classification_loss[task_index] = float(task_loss)
                    per_task_anchor_count[task_index] = int(task_valid.sum())
                classification_loss = (
                    float(torch.stack(losses).mean()) if losses else None
                )
                centre_scores = logits.softmax(dim=-1)[..., 1].cpu().numpy()
                event_scores = None
                if self.phase_gate_event_inputs is not None:
                    shape = self.phase_gate_event_inputs.shape
                    event_logits = self.model(
                        self.phase_gate_event_inputs.reshape(-1, *shape[2:])
                    )
                    if event_logits.ndim == 2:
                        event_logits = event_logits.unsqueeze(1)
                    event_scores = event_logits.softmax(dim=-1)[
                        ..., 1
                    ].reshape(shape[0], shape[1], -1).cpu().numpy()
        finally:
            self.model.train(was_training)
            with torch.no_grad():
                for name, parameter in named_parameters:
                    parameter.copy_(originals[name])
        return {
            "classification_loss": classification_loss,
            "per_task_classification_loss": per_task_classification_loss,
            "per_task_anchor_count": per_task_anchor_count,
            "centre_scores": centre_scores,
            "event_scores": event_scores,
        }

    def _joint_update_counterfactual(self, named_parameters, state_updates,
                                     phase_updates, state_snapshot=None,
                                     task_indices=None):
        """Compare the actual joint phase update with its state-only twin.

        Thresholds are selected once from the state candidate on training-only
        held-out anchors and then frozen for both candidates. Event sequences
        are scored separately per anchor/task, so unrelated anchors and month
        edges can never be joined into artificial events.
        """
        state = (
            state_snapshot if state_snapshot is not None
            else self._heldout_update_snapshot(named_parameters, state_updates)
        )
        phase = self._heldout_update_snapshot(named_parameters, phase_updates)
        empty = {
            "classification_gain": float("nan"),
            "event_f1_gain": float("nan"),
            "false_negative_delta": 0,
            "margin_q10_gain": float("nan"),
            "state_event_f1": float("nan"),
            "phase_event_f1": float("nan"),
            "state_false_negative_events": 0,
            "phase_false_negative_events": 0,
            "threshold_task_count": 0,
            "event_anchor_tasks": 0,
            "residual_update_norm": 0.0,
            "informative_residual": False,
            "positive_evidence": False,
            "passed": False,
        }
        if state is None or phase is None:
            return empty
        state_loss = state["classification_loss"]
        phase_loss = phase["classification_loss"]
        if state_loss is None or phase_loss is None:
            return empty
        classification_gain = (
            (state_loss - phase_loss) / max(abs(state_loss), 1e-8)
        )
        # Add task-specific measurements for observation only. The legacy
        # classification_gain remains the all-task mean and existing gating
        # logic is deliberately unchanged.
        task_loss_diagnostics = {}
        if task_indices is not None and len(task_indices) == 1:
            task_index = next(iter(task_indices))
            before = state.get("per_task_classification_loss", {}).get(task_index)
            after = phase.get("per_task_classification_loss", {}).get(task_index)
            count = state.get("per_task_anchor_count", {}).get(task_index, 0)
            task_loss_diagnostics = {
                "task_anchor_count": int(count),
                "task_anchor_loss_before": float(before) if before is not None else float("nan"),
                "task_anchor_loss_after": float(after) if after is not None else float("nan"),
                "task_anchor_loss_delta": (float(after - before)
                                           if before is not None and after is not None
                                           else float("nan")),
            }
        if (state["event_scores"] is None
                or self.phase_gate_event_targets is None
                or self.phase_gate_event_valid is None):
            return {**empty, "classification_gain": classification_gain, **task_loss_diagnostics}

        labels = self.phase_gate_labels.detach().cpu().numpy()
        if labels.ndim == 1:
            labels = labels[:, None]
        task_mask = self.phase_gate_task_mask.detach().cpu().numpy().astype(bool)
        if task_indices is not None:
            allowed = np.zeros(task_mask.shape[1], dtype=bool)
            allowed[list(task_indices)] = True
            task_mask &= allowed[None, :]
        event_targets = self.phase_gate_event_targets.detach().cpu().numpy()
        event_valid = self.phase_gate_event_valid.detach().cpu().numpy().astype(bool)
        thresholds = {}
        for task_index in range(task_mask.shape[1]):
            valid = task_mask[:, task_index] & np.isin(
                labels[:, task_index], (0, 1)
            )
            if not valid.any():
                continue
            selected = select_macro_f1_threshold(
                labels[valid, task_index],
                state["centre_scores"][valid, task_index],
                min_class_count=max(2, self.phase_utility_min_anchors),
                default=0.5,
            )
            thresholds[task_index] = float(selected["threshold"])

        keys = (
            "true_events", "predicted_events", "true_positive_events",
            "false_positive_events", "false_negative_events",
            "matched_iou_sum",
        )
        state_counts = {key: 0.0 for key in keys}
        phase_counts = {key: 0.0 for key in keys}
        state_margins, phase_margins = [], []
        anchor_tasks = 0
        for row in range(task_mask.shape[0]):
            for task_index, threshold in thresholds.items():
                if not task_mask[row, task_index]:
                    continue
                valid = (
                    event_valid[row]
                    & np.isin(event_targets[row, :, task_index], (0, 1))
                )
                if int(valid.sum()) < 2:
                    continue
                target = event_targets[row, valid, task_index].astype(np.int64)
                state_scores = state["event_scores"][row, valid, task_index]
                phase_scores = phase["event_scores"][row, valid, task_index]
                for destination, scores in (
                        (state_counts, state_scores),
                        (phase_counts, phase_scores)):
                    counts = event_detection_counts(
                        target, scores >= threshold, iou_threshold=0.1
                    )
                    for key in keys:
                        destination[key] += float(counts[key])
                signs = 2.0 * target.astype(np.float64) - 1.0
                state_margins.extend(signs * (state_scores - threshold))
                phase_margins.extend(signs * (phase_scores - threshold))
                anchor_tasks += 1
        if not anchor_tasks:
            return {**empty, "classification_gain": classification_gain, **task_loss_diagnostics}
        state_event = event_metrics_from_counts(state_counts)
        phase_event = event_metrics_from_counts(phase_counts)
        state_margin = float(np.quantile(state_margins, 0.1))
        phase_margin = float(np.quantile(phase_margins, 0.1))
        event_gain = phase_event["event_f1"] - state_event["event_f1"]
        false_negative_delta = int(
            phase_event["false_negative_events"]
            - state_event["false_negative_events"]
        )
        margin_gain = phase_margin - state_margin
        residual = {
            name: phase_updates.get(name, torch.zeros_like(value))
            - state_updates.get(name, torch.zeros_like(value))
            for name, value in phase_updates.items()
        }
        residual_norm = self._update_norm(residual)
        informative_residual = residual_norm > 1e-10
        positive_evidence = bool(
            classification_gain > 1e-6
            or event_gain > 1e-12
            or false_negative_delta < 0
            or margin_gain > 1e-6
        )
        passed = bool(
            informative_residual
            and positive_evidence
            and classification_gain >= -1e-6
            and event_gain >= -1e-12
            and false_negative_delta <= 0
            and margin_gain >= -1e-6
        )
        return {
            "classification_gain": float(classification_gain),
            **task_loss_diagnostics,
            "event_f1_gain": float(event_gain),
            "false_negative_delta": false_negative_delta,
            "margin_q10_gain": float(margin_gain),
            "state_event_f1": float(state_event["event_f1"]),
            "phase_event_f1": float(phase_event["event_f1"]),
            "state_false_negative_events": int(
                state_event["false_negative_events"]
            ),
            "phase_false_negative_events": int(
                phase_event["false_negative_events"]
            ),
            "threshold_task_count": len(thresholds),
            "event_anchor_tasks": anchor_tasks,
            "residual_update_norm": residual_norm,
            "informative_residual": informative_residual,
            "positive_evidence": positive_evidence,
            "passed": passed,
        }

    def train_with_repair(self, global_measure=None, global_prototypes=None,
                          alternative_global_measure=None, epochs=1,
                          alpha=1.0, strategy="FPR", ssl_scale=1.0):
        """Apply local Adam first, then a function-constrained global update.

        ``global_prototypes`` is retained as a compatibility alias for callers
        using the old array-only API.
        """
        if global_measure is None and global_prototypes is not None:
            if isinstance(global_prototypes, dict):
                global_measure = global_prototypes
            else:
                global_measure = {"locations": global_prototypes}

        self.last_joint_phase_gate_diagnostics = []
        self.last_task_semantic_utility_diagnostics = []
        self.last_dual_target_diagnostics = []
        totals = defaultdict(float)
        batches = 0
        proximal_reference = {
            name: parameter.detach().clone()
            for name, parameter in self._shared_named_parameters()
        }
        for _ in range(int(epochs)):
            ssl_iterator = iter(self.ssl_loader) if self.ssl_loader is not None else None
            temporal_iterator = (
                iter(self.temporal_loader)
                if self.temporal_loader is not None else None
            )
            shared_parameters = self._shared_named_parameters()
            self.fisher_subspace.update(
                self.model, self.anchor_inputs, self.anchor_labels,
                shared_parameters,
            )
            self.model.train()
            for batch in self.train_loader:
                boundary_targets = None
                if len(batch) == 5:
                    x, x_aug, labels, boundary_targets, phase_labels = batch
                    boundary_targets = boundary_targets.to(
                        self.device, non_blocking=True
                    )
                    phase_labels = phase_labels.to(
                        self.device, non_blocking=True
                    )
                elif len(batch) == 4 and self.has_boundary_targets:
                    x, x_aug, labels, boundary_targets = batch
                    boundary_targets = boundary_targets.to(
                        self.device, non_blocking=True
                    )
                    phase_labels = None
                elif len(batch) == 4:
                    x, x_aug, labels, phase_labels = batch
                    phase_labels = phase_labels.to(
                        self.device, non_blocking=True
                    )
                else:
                    x, x_aug, labels = batch
                    phase_labels = None
                x = x.to(self.device, non_blocking=True)
                x_aug = x_aug.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                named_parameters = list(self.model.named_parameters())
                shared_parameters = self._shared_named_parameters()
                shared_before = {
                    name: parameter.detach().clone()
                    for name, parameter in shared_parameters
                }
                anchor_before_local, _ = self._anchor_metrics()

                self.optimizer.zero_grad(set_to_none=True)
                dense_ssl_active = bool(
                    ssl_iterator is not None
                    and ssl_scale > 0
                    and (self.reconstruction_weight > 0
                         or self.contrastive_weight > 0)
                )
                if not dense_ssl_active:
                    local_loss, rec_loss, contrast_loss, supervised_loss = (
                        self._local_objective(
                            x, x_aug, labels, ssl_scale=ssl_scale
                        )
                    )
                else:
                    # Preserve the sparse supervised objective exactly while
                    # moving reconstruction/contrastive learning onto a
                    # denser, completely unlabelled local signal stream.
                    local_loss, _, _, supervised_loss = self._local_objective(
                        x, x_aug, labels, ssl_scale=0.0
                    )
                    try:
                        ssl_batch = next(ssl_iterator)
                    except StopIteration:
                        ssl_iterator = iter(self.ssl_loader)
                        ssl_batch = next(ssl_iterator)
                    ssl_x, ssl_aug, ssl_labels = ssl_batch[:3]
                    ssl_x = ssl_x.to(self.device, non_blocking=True)
                    ssl_aug = ssl_aug.to(self.device, non_blocking=True)
                    ssl_labels = ssl_labels.to(self.device, non_blocking=True)
                    ssl_loss, rec_loss, contrast_loss, _ = self._local_objective(
                        ssl_x, ssl_aug, ssl_labels, ssl_scale=ssl_scale
                    )
                    local_loss = (
                        local_loss + self.ssl_dense_weight * ssl_loss
                    )
                temporal_loss = x.new_zeros(())
                if (temporal_iterator is not None
                        and self.temporal_consistency_weight > 0):
                    try:
                        temporal_batch = next(temporal_iterator)
                    except StopIteration:
                        temporal_iterator = iter(self.temporal_loader)
                        temporal_batch = next(temporal_iterator)
                    temporal_left, temporal_right = temporal_batch
                    temporal_left = temporal_left.to(
                        self.device, non_blocking=True
                    )
                    temporal_right = temporal_right.to(
                        self.device, non_blocking=True
                    )
                    temporal_loss = self._temporal_consistency_objective(
                        temporal_left, temporal_right
                    )
                boundary_loss = x.new_zeros(())
                if boundary_targets is not None and self.boundary_weight > 0:
                    boundary_loss = self._boundary_objective(x, boundary_targets)
                proximal_loss = x.new_zeros(())
                if self.fedprox_mu > 0:
                    proximal_loss = 0.5 * sum(
                        (parameter - proximal_reference[name]).square().sum()
                        for name, parameter in shared_parameters
                    )
                training_objective = (
                    local_loss
                    + self.temporal_consistency_weight * temporal_loss
                    + self.boundary_weight * boundary_loss
                    + self.fedprox_mu * proximal_loss
                )
                has_objective_gradient = bool(training_objective.requires_grad)
                if has_objective_gradient:
                    training_objective.backward()
                if self.scaffold_enabled:
                    for name, parameter in shared_parameters:
                        correction = (
                            self.scaffold_server_control[name]
                            - self.scaffold_client_control[name]
                        )
                        if parameter.grad is None:
                            parameter.grad = correction.clone()
                        else:
                            parameter.grad.add_(correction)
                    self.scaffold_round_steps += 1
                local_gradients = self._gradient_map(named_parameters)
                local_norm = sum(
                    float(gradient.square().sum())
                    for gradient in local_gradients.values() if gradient is not None
                ) ** 0.5
                if has_objective_gradient or self.scaffold_enabled:
                    self.optimizer.step()
                local_updates = {
                    name: parameter.detach() - shared_before[name]
                    for name, parameter in shared_parameters
                }
                local_update_norm = self._update_norm(local_updates)
                anchor_after_local, anchor_loss = self._anchor_metrics()
                calibration_audit_after_local, calibration_audit_loss = (
                    self._calibration_audit_metrics()
                )
                local_anchor_drift = self._prediction_drift(
                    anchor_before_local, anchor_after_local
                )

                semantic_loss = x.new_zeros(())
                global_gradients = {}
                prepared_raw_updates = None
                # ``global_step_scale`` is the legacy client scalar unless
                # task-resolved routing is explicitly enabled below.
                global_step_scale = float(alpha)
                task_resolved_active = 0
                if global_measure is not None and alpha > 0:
                    # Do not let the global branch alter local BatchNorm state.
                    self.model.eval()
                    if alternative_global_measure is not None:
                        # FedReST-E: construct two actual semantic parameter
                        # directions under identical local state, step size,
                        # reliability scalar and held-out anchors.  The only
                        # varying object is the server target.
                        self.optimizer.zero_grad(set_to_none=True)
                        ot_semantic_loss = self._semantic_objective(
                            x, global_measure, labels,
                            phase_labels=phase_labels,
                        )
                        if ot_semantic_loss.requires_grad:
                            (self.semantic_weight * ot_semantic_loss).backward()
                        ot_gradients = self._gradient_map(shared_parameters)

                        self.optimizer.zero_grad(set_to_none=True)
                        mean_semantic_loss = self._semantic_objective(
                            x, alternative_global_measure, labels,
                            phase_labels=phase_labels,
                        )
                        if mean_semantic_loss.requires_grad:
                            (self.semantic_weight * mean_semantic_loss).backward()
                        mean_gradients = self._gradient_map(shared_parameters)
                        candidate_updates = []
                        for name, gradients in (
                                ("ot", ot_gradients),
                                ("mean", mean_gradients)):
                            updates = {
                                parameter_name: -self.global_learning_rate
                                * float(alpha) * gradient
                                for parameter_name, gradient in gradients.items()
                                if gradient is not None
                            }
                            candidate_updates.append((name, updates))
                        (prepared_raw_updates, selected_target,
                         dual_diagnostics) = self._select_dual_target_update(
                            shared_parameters, candidate_updates,
                            anchor_after_local, anchor_loss,
                        )
                        for diagnostic in dual_diagnostics:
                            self.last_dual_target_diagnostics.append({
                                "batch": batches + 1,
                                "selected_target": selected_target,
                                **diagnostic,
                            })
                        semantic_loss = (
                            ot_semantic_loss if selected_target == "ot"
                            else (mean_semantic_loss if selected_target == "mean"
                                  else x.new_zeros(()))
                        )
                        global_gradients = (
                            ot_gradients if selected_target == "ot"
                            else (mean_gradients if selected_target == "mean" else {})
                        )
                    elif (self.phase_joint_update_gating
                            and global_measure.get("kind")
                            == "task_phase_conditional"):
                        self.optimizer.zero_grad(set_to_none=True)
                        state_semantic_loss = self._semantic_objective(
                            x, global_measure, labels,
                            phase_labels=phase_labels,
                            phase_residual_scale=0.0,
                        )
                        if state_semantic_loss.requires_grad:
                            (self.semantic_weight
                             * state_semantic_loss).backward()
                        state_gradients = self._gradient_map(shared_parameters)

                        self.optimizer.zero_grad(set_to_none=True)
                        phase_semantic_loss = self._semantic_objective(
                            x, global_measure, labels,
                            phase_labels=phase_labels,
                            phase_residual_scale=1.0,
                        )
                        if phase_semantic_loss.requires_grad:
                            (self.semantic_weight
                             * phase_semantic_loss).backward()
                        phase_gradients = self._gradient_map(shared_parameters)
                        state_updates = {
                            name: -self.global_learning_rate
                            * float(alpha) * gradient
                            for name, gradient in state_gradients.items()
                            if gradient is not None
                        }
                        phase_updates = {
                            name: -self.global_learning_rate
                            * float(alpha) * gradient
                            for name, gradient in phase_gradients.items()
                            if gradient is not None
                        }
                        joint_diagnostic = self._joint_update_counterfactual(
                            shared_parameters, state_updates, phase_updates
                        )
                        joint_diagnostic.update({
                            "batch": batches + 1,
                            "counterfactual_passed": bool(
                                joint_diagnostic["passed"]
                            ),
                            "phase_residual_enabled": (
                                self.phase_residual_enabled
                            ),
                            "effective_phase_update": bool(
                                joint_diagnostic["passed"]
                                and self.phase_residual_enabled
                            ),
                        })
                        self.last_joint_phase_gate_diagnostics.append(
                            joint_diagnostic
                        )
                        use_phase = bool(
                            joint_diagnostic["passed"]
                            and self.phase_residual_enabled
                        )
                        semantic_loss = (
                            phase_semantic_loss if use_phase
                            else state_semantic_loss
                        )
                        global_gradients = (
                            phase_gradients if use_phase else state_gradients
                        )
                        prepared_raw_updates = (
                            phase_updates if use_phase else state_updates
                        )
                    else:
                        if (self.task_resolved_semantic_routing
                                and global_measure.get("kind")
                                == "task_conditional"):
                            # The server already has task/state-specific OT
                            # evidence.  Form a direction from only supported
                            # appliance tasks, then scale it by the strongest
                            # supported task rather than by a mean diluted by
                            # unrelated zero-reliability states.  This adds no
                            # labels, validation signal, or new tuned scalar.
                            task_gates = self.task_semantic_compatibilities(
                                global_measure
                            )
                            active = [
                                (index, task_gates.get(task_name, 0.0))
                                for index, task_name in enumerate(self.task_names)
                                if task_gates.get(task_name, 0.0) > 0
                            ]
                            if active:
                                mixed_gradients = {}
                                mixed_loss = x.new_zeros(())
                                active_gates = []
                                utility_baseline = None
                                audit_task_utility = (
                                    self.task_semantic_utility_mode != "off"
                                    and self.phase_gate_event_inputs is not None
                                )
                                if audit_task_utility:
                                    utility_baseline = self._heldout_update_snapshot(
                                        shared_parameters, {}
                                    )
                                for task_index, gate in active:
                                    self.optimizer.zero_grad(set_to_none=True)
                                    task_loss = self._semantic_objective(
                                        x, global_measure, labels,
                                        phase_labels=phase_labels,
                                        task_indices={task_index},
                                    )
                                    if not task_loss.requires_grad:
                                        continue
                                    (self.semantic_weight * task_loss).backward()
                                    task_gradients = self._gradient_map(
                                        shared_parameters
                                    )
                                    if not task_gradients:
                                        continue
                                    utility = None
                                    utility_passed = None
                                    if utility_baseline is not None:
                                        isolated_updates = {
                                            name: -self.global_learning_rate
                                            * float(gate) * gradient
                                            for name, gradient in task_gradients.items()
                                            if gradient is not None
                                        }
                                        utility = self._joint_update_counterfactual(
                                            shared_parameters, {},
                                            isolated_updates,
                                            state_snapshot=utility_baseline,
                                            task_indices={task_index},
                                        )
                                        utility_available = bool(
                                            utility["event_anchor_tasks"] > 0
                                            and np.isfinite(
                                                utility["event_f1_gain"]
                                            )
                                        )
                                        utility_passed = bool(
                                            utility_available
                                            and utility["event_f1_gain"] >= -1e-12
                                            and utility[
                                                "false_negative_delta"
                                            ] <= 0
                                            and utility[
                                                "margin_q10_gain"
                                            ] >= -1e-6
                                        )
                                        self.last_task_semantic_utility_diagnostics.append({
                                            "batch": batches + 1,
                                            "task": self.task_names[task_index],
                                            "task_index": task_index,
                                            "task_gate": float(gate),
                                            "mode": self.task_semantic_utility_mode,
                                            "available": utility_available,
                                            "passed": utility_passed,
                                            **utility,
                                        })
                                        if (self.task_semantic_utility_mode
                                                == "enforce"
                                                and not utility_passed):
                                            continue
                                    active_gates.append(float(gate))
                                    for name, gradient in task_gradients.items():
                                        if gradient is None:
                                            continue
                                        if name not in mixed_gradients:
                                            mixed_gradients[name] = (
                                                float(gate) * gradient
                                            )
                                        else:
                                            mixed_gradients[name].add_(
                                                float(gate) * gradient
                                            )
                                    mixed_loss = mixed_loss + float(gate) * task_loss
                                active_gate_sum = float(sum(active_gates))
                                if mixed_gradients and active_gate_sum > 0:
                                    global_gradients = {
                                        name: gradient / active_gate_sum
                                        for name, gradient in mixed_gradients.items()
                                    }
                                    semantic_loss = mixed_loss / active_gate_sum
                                    global_step_scale = float(max(active_gates))
                                    task_resolved_active = len(active_gates)
                        else:
                            self.optimizer.zero_grad(set_to_none=True)
                            semantic_loss = self._semantic_objective(
                                x, global_measure, labels,
                                phase_labels=phase_labels
                            )
                            if semantic_loss.requires_grad:
                                (self.semantic_weight * semantic_loss).backward()
                                global_gradients = self._gradient_map(
                                    shared_parameters
                                )
                    self.model.train()

                self.optimizer.zero_grad(set_to_none=True)
                raw_global_norm = sum(
                    float(gradient.square().sum())
                    for gradient in global_gradients.values()
                    if gradient is not None
                ) ** 0.5
                raw_updates = (
                    prepared_raw_updates if prepared_raw_updates is not None
                    else {
                        name: -self.global_learning_rate
                        * global_step_scale * gradient
                        for name, gradient in global_gradients.items()
                        if gradient is not None
                    }
                )
                raw_update_norm = self._update_norm(raw_updates)
                local_global_dot = sum(float(
                    local_updates[name].mul(update).sum()
                ) for name, update in raw_updates.items())
                denominator = max(local_update_norm * raw_update_norm, 1e-12)
                update_cosine = local_global_dot / denominator
                conflicts = bool(raw_updates) and local_global_dot < 0.0

                unrepaired_drift = 0.0
                raw_anchor_loss_delta = 0.0
                repaired_drift = 0.0
                accepted_loss_delta = 0.0
                accepted_scale = 0.0
                repair_triggered = False
                harmful_global_update = False
                harmful_conflict = False
                beneficial_conflict = False
                harmful_event_update = False
                calibration_audit_raw_drift = 0.0
                calibration_audit_raw_loss_delta = 0.0
                calibration_audit_repaired_drift = 0.0
                calibration_audit_repaired_loss_delta = 0.0
                effective_drift_budget = max(
                    self.fpr_drift_budget,
                    self.fpr_relative_drift_ratio * local_anchor_drift,
                )
                loss_guard_enabled = self.fpr_loss_tolerance >= 0.0
                accepted_updates = raw_updates
                event_baseline_snapshot = None
                if raw_updates:
                    accepted_scale = 1.0
                    unrepaired_drift, raw_anchor_loss_delta = (
                        self._candidate_anchor_effect(
                            shared_parameters, raw_updates, anchor_after_local,
                            anchor_loss,
                        )
                    )
                    (
                        calibration_audit_raw_drift,
                        calibration_audit_raw_loss_delta,
                    ) = self._candidate_calibration_audit_effect(
                        shared_parameters, raw_updates,
                        calibration_audit_after_local, calibration_audit_loss,
                    )
                    raw_topology = None
                    if (strategy.upper() == "FPR"
                            and self.fpr_event_guard_mode != "off"
                            and self.phase_gate_event_inputs is not None):
                        event_baseline_snapshot = (
                            self._heldout_update_snapshot(
                                shared_parameters, {}
                            )
                        )
                        raw_topology = self._joint_update_counterfactual(
                            shared_parameters, {}, raw_updates,
                            state_snapshot=event_baseline_snapshot,
                        )
                        harmful_event_update = bool(
                            np.isfinite(raw_topology["event_f1_gain"])
                            and (
                                raw_topology["event_f1_gain"] < -1e-12
                                or raw_topology["false_negative_delta"] > 0
                                or raw_topology["margin_q10_gain"] < -1e-6
                            )
                        )
                    if strategy.upper() == "FPR":
                        if anchor_after_local is None:
                            repair_triggered = conflicts
                        elif loss_guard_enabled:
                            harmful_global_update = bool(
                                raw_anchor_loss_delta
                                > self.fpr_loss_tolerance
                            )
                            harmful_conflict = bool(
                                conflicts and harmful_global_update
                            )
                            beneficial_conflict = bool(
                                conflicts and not harmful_conflict
                            )
                            # Prediction drift is not itself damage: a global
                            # update may change the local function while
                            # improving it. Project only conflicts with direct
                            # held-out evidence of supervised harm. The drift
                            # budget remains a trust-region acceptance check
                            # for the repaired candidate below.
                            # Direct held-out function harm is sufficient to
                            # invoke FPR even when the local/global parameter
                            # cosine is non-negative. The cosine is only a
                            # parameter-space proxy; the function test is the
                            # authoritative preservation criterion.
                            repair_triggered = bool(
                                harmful_global_update
                                or (
                                    self.fpr_event_guard_mode == "enforce"
                                    and harmful_event_update
                                )
                            )
                        else:
                            repair_triggered = bool(
                                conflicts
                                and unrepaired_drift > effective_drift_budget
                            )
                    if repair_triggered:
                        candidate = {
                            name: update.clone() for name, update in raw_updates.items()
                        }
                        candidate_norm = self._update_norm(candidate)
                        maximum = self.fpr_norm_ratio * local_update_norm
                        if maximum > 0 and candidate_norm > maximum:
                            ratio = maximum / max(candidate_norm, 1e-12)
                            candidate = {
                                name: update * ratio for name, update in candidate.items()
                            }
                        candidate = self.fisher_subspace.project(
                            candidate, self.fpr_strength
                        )
                        accepted_updates = {}
                        accepted_scale = 0.0
                        for step in range(max(self.fpr_backtrack_steps, 0) + 1):
                            scale = self.fpr_backtrack_factor ** step
                            drift, loss_delta = self._candidate_anchor_effect(
                                shared_parameters, candidate, anchor_after_local,
                                anchor_loss, scale,
                            )
                            event_safe = True
                            if (self.fpr_event_guard_mode != "off"
                                    and self.phase_gate_event_inputs is not None):
                                scaled_candidate = {
                                    name: value * scale
                                    for name, value in candidate.items()
                                }
                                topology = self._joint_update_counterfactual(
                                    shared_parameters, {}, scaled_candidate,
                                    state_snapshot=event_baseline_snapshot,
                                )
                                topology_safe = bool(
                                    not np.isfinite(topology["event_f1_gain"])
                                    or (
                                        topology["event_f1_gain"] >= -1e-12
                                        and topology[
                                            "false_negative_delta"
                                        ] <= 0
                                        and topology[
                                            "margin_q10_gain"
                                        ] >= -1e-6
                                    )
                                )
                                # ``audit`` is the isomorphic zero-protection
                                # control: it builds the same training anchors
                                # and evaluates the same counterfactual, but it
                                # never vetoes an update.  Only ``enforce`` may
                                # alter the optimisation trajectory.
                                event_safe = bool(
                                    topology_safe
                                    or self.fpr_event_guard_mode != "enforce"
                                )
                            if (drift <= effective_drift_budget
                                    and (not loss_guard_enabled or
                                         loss_delta <= self.fpr_loss_tolerance)
                                    and event_safe):
                                accepted_updates = candidate
                                accepted_scale = scale
                                repaired_drift = drift
                                accepted_loss_delta = loss_delta
                                break
                        if self.fpr_projection_mode == "audit_unprojected":
                            # Isomorphic zero-projection control: construct the
                            # same anchor subspace, projected candidate, and
                            # backtracking audit, but deliberately apply the
                            # original semantic direction.  This isolates the
                            # causal effect of the projection itself without
                            # removing its receiver-side computations.
                            accepted_updates = raw_updates
                            accepted_scale = 1.0
                            repaired_drift = unrepaired_drift
                            accepted_loss_delta = raw_anchor_loss_delta
                    else:
                        repaired_drift = unrepaired_drift
                        accepted_loss_delta = raw_anchor_loss_delta

                    (
                        calibration_audit_repaired_drift,
                        calibration_audit_repaired_loss_delta,
                    ) = self._candidate_calibration_audit_effect(
                        shared_parameters, accepted_updates,
                        calibration_audit_after_local, calibration_audit_loss,
                        accepted_scale,
                    )

                # Optional read-only development observer. It is absent in
                # ordinary training and may not choose or modify the update.
                observer = getattr(self, "training_update_observer", None)
                if observer is not None and raw_updates:
                    observer(
                        self, shared_parameters, raw_updates, accepted_updates,
                        accepted_scale, local_update_norm, batches + 1,
                        x, labels, global_measure, phase_labels, global_step_scale,
                    )
                self._apply_updates(
                    shared_parameters, accepted_updates, accepted_scale
                )
                accepted_update_norm = (
                    self._update_norm(accepted_updates) * accepted_scale
                )

                totals["loss"] += float(
                    local_loss.detach()
                    + global_step_scale * self.semantic_weight
                    * semantic_loss.detach()
                )
                totals["reconstruction"] += float(rec_loss.detach())
                totals["contrastive"] += float(contrast_loss.detach())
                totals["supervised"] += float(supervised_loss.detach())
                totals["temporal_consistency"] += float(temporal_loss.detach())
                totals["boundary"] += float(boundary_loss.detach())
                totals["proximal"] += float(proximal_loss.detach())
                totals["scaffold_correction_norm"] += sum(
                    float((
                        self.scaffold_server_control[name]
                        - self.scaffold_client_control[name]
                    ).square().sum())
                    for name, _ in shared_parameters
                ) ** 0.5 if self.scaffold_enabled else 0.0
                totals["ssl_scale"] += float(ssl_scale)
                totals["semantic"] += float(semantic_loss.detach())
                totals["local_grad_norm"] += local_norm
                totals["global_grad_norm"] += raw_global_norm
                totals["raw_global_update_norm"] += raw_update_norm
                effective_denominator = max(
                    self.global_learning_rate * global_step_scale, 1e-12
                )
                totals["projected_global_grad_norm"] += (
                    accepted_update_norm / effective_denominator
                    if raw_updates else 0.0
                )
                if raw_update_norm > 0:
                    totals["fpr_removed_ratio"] += max(
                        0.0, 1.0 - accepted_update_norm / raw_update_norm
                    )
                totals["gradient_conflict_rate"] += float(conflicts)
                totals["anchor_function_drift"] += repaired_drift
                totals["local_anchor_drift"] += local_anchor_drift
                totals["unrepaired_global_anchor_drift"] += unrepaired_drift
                totals["repaired_global_anchor_drift"] += repaired_drift
                totals["anchor_supervised_delta"] += accepted_loss_delta
                totals["raw_anchor_supervised_delta"] += raw_anchor_loss_delta
                totals["effective_fpr_drift_budget"] += effective_drift_budget
                totals["fpr_calibration_audit_anchor_count"] += float(
                    0 if self.fpr_calibration_audit_labels is None
                    else len(self.fpr_calibration_audit_labels)
                )
                totals["fpr_calibration_audit_raw_drift"] += (
                    calibration_audit_raw_drift
                )
                totals["fpr_calibration_audit_repaired_drift"] += (
                    calibration_audit_repaired_drift
                )
                totals["fpr_calibration_audit_raw_loss_delta"] += (
                    calibration_audit_raw_loss_delta
                )
                totals["fpr_calibration_audit_repaired_loss_delta"] += (
                    calibration_audit_repaired_loss_delta
                )
                totals["fpr_trigger_rate"] += float(repair_triggered)
                totals["fpr_harmful_global_update_rate"] += float(
                    harmful_global_update
                )
                totals["fpr_harmful_event_update_rate"] += float(
                    harmful_event_update
                )
                totals["fpr_event_guard_veto_rate"] += float(
                    self.fpr_event_guard_mode == "enforce"
                    and harmful_event_update
                )
                totals["fpr_harmful_conflict_rate"] += float(harmful_conflict)
                totals["fpr_beneficial_conflict_rate"] += float(
                    beneficial_conflict
                )
                totals["fpr_backtrack_scale"] += accepted_scale
                totals["local_update_norm"] += local_update_norm
                totals["global_update_norm"] += accepted_update_norm
                totals["global_to_local_update_ratio"] += (
                    accepted_update_norm / max(local_update_norm, 1e-12)
                )
                totals["update_cosine"] += update_cosine
                totals["task_resolved_semantic_step_scale"] += global_step_scale
                totals["task_resolved_semantic_active_tasks"] += (
                    task_resolved_active
                )
                batches += 1

        divisor = max(batches, 1)
        self.last_metrics = {key: value / divisor for key, value in totals.items()}
        return self.last_metrics.get("loss", 0.0)

    def train_mutual_with_proxy(self, proxy_state, weight=0.5, epochs=1):
        """FUML-adapted mutual stage using the other-client mean as teacher.

        The source FUML objective is ``L_u + omega KL(phi_k, phi_k')``.
        Here ``L_u`` is the existing visible-label classification objective and
        the NILM regression outputs are adapted to per-appliance categorical
        distributions.  The frozen proxy never receives gradients.
        """
        weight = float(weight)
        if weight < 0:
            raise ValueError("FUML mutual weight must be non-negative")
        if int(epochs) < 1:
            raise ValueError("FUML mutual epochs must be positive")
        proxy = copy.deepcopy(self.model).to(self.device)
        proxy.load_state_dict(proxy_state, strict=True)
        proxy.eval()
        total_loss = total_supervised = total_kl = 0.0
        batches = 0
        self.model.train()
        for _ in range(int(epochs)):
            for batch in self.train_loader:
                x, labels = batch[0].to(
                    self.device, non_blocking=True
                ), batch[2].to(self.device, non_blocking=True)
                self.optimizer.zero_grad(set_to_none=True)
                logits = self.model(x)
                if logits.ndim == 2:
                    flat_labels = labels.view(-1)
                    valid = flat_labels.ge(0)
                    weights = self.class_weights
                    if weights is not None and weights.ndim > 1:
                        weights = weights[0]
                    supervised = (
                        F.cross_entropy(
                            logits[valid], flat_labels[valid], weight=weights
                        ) if valid.any() else x.new_zeros(())
                    )
                else:
                    task_labels = (
                        labels.unsqueeze(1) if labels.ndim == 1 else labels
                    )
                    supervised_losses = []
                    for task_index in range(logits.shape[1]):
                        valid = task_labels[:, task_index].ge(0)
                        if valid.any():
                            weights = (
                                self.class_weights[task_index]
                                if self.class_weights is not None else None
                            )
                            supervised_losses.append(F.cross_entropy(
                                logits[valid, task_index],
                                task_labels[valid, task_index], weight=weights,
                            ))
                    supervised = (
                        torch.stack(supervised_losses).mean()
                        if supervised_losses else x.new_zeros(())
                    )
                with torch.no_grad():
                    proxy_logits = proxy(x)
                if logits.ndim == 2:
                    logits = logits.unsqueeze(1)
                    proxy_logits = proxy_logits.unsqueeze(1)
                task_indices = [
                    index for index, name in enumerate(self.task_names)
                    if name in self.available_task_names
                ]
                if not task_indices:
                    task_indices = list(range(logits.shape[1]))
                student_log = F.log_softmax(logits[:, task_indices], dim=-1)
                student_probability = student_log.exp()
                teacher_log = F.log_softmax(
                    proxy_logits[:, task_indices], dim=-1
                )
                # KL(student || proxy), matching the argument order in the
                # FUML paper. Teacher outputs are detached above.
                kl = (
                    student_probability * (student_log - teacher_log)
                ).sum(dim=-1).mean()
                loss = supervised + weight * kl
                loss.backward()
                self.optimizer.step()
                total_loss += float(loss.detach())
                total_supervised += float(supervised.detach())
                total_kl += float(kl.detach())
                batches += 1
        del proxy
        divisor = max(batches, 1)
        mutual = {
            "fuml_mutual_loss": total_loss / divisor,
            "fuml_mutual_supervised": total_supervised / divisor,
            "fuml_kl": total_kl / divisor,
        }
        self.last_metrics.update(mutual)
        return mutual

    @staticmethod
    def _cluster_measure(values, num_clusters, sample_weights=None,
                         distance="jeffreys"):
        """Deterministically cluster simplex rows under a chosen geometry.

        ``sample_weights`` lets visible labels carry unit evidence while
        high-confidence pseudo states contribute fractional evidence.  Both
        centroid updates and probability masses respect those weights.
        """
        values = np.asarray(values, dtype=np.float32)
        if len(values) == 0:
            raise ValueError("Cannot cluster an empty simplex sample")
        if sample_weights is None:
            sample_weights = np.ones(len(values), dtype=np.float64)
        else:
            sample_weights = np.asarray(sample_weights, dtype=np.float64)
            if sample_weights.shape != (len(values),):
                raise ValueError("sample_weights must contain one value per row")
            if np.any(sample_weights < 0) or not np.isfinite(sample_weights).all():
                raise ValueError("sample_weights must be finite and non-negative")
        if float(sample_weights.sum()) <= 0:
            raise ValueError("sample_weights must contain positive evidence")
        # Make initialisation independent of DataLoader shuffle order.
        keys = tuple(values[:, index] for index in reversed(range(values.shape[1])))
        order = np.lexsort(keys)
        values = values[order]
        sample_weights = sample_weights[order]
        clusters = min(max(1, int(num_clusters)), len(values))
        tensor_values = torch.from_numpy(values)
        centre_indices = [0]
        nearest = pairwise_simplex_distance(
            tensor_values, tensor_values[:1], distance=distance
        ).squeeze(1)
        for _ in range(1, clusters):
            centre_indices.append(int(nearest.argmax()))
            candidate_distance = pairwise_simplex_distance(
                tensor_values,
                tensor_values[centre_indices[-1]:centre_indices[-1] + 1],
                distance=distance,
            ).squeeze(1)
            nearest = torch.minimum(nearest, candidate_distance)
        centres = tensor_values[centre_indices].clone()
        assignments = torch.zeros(len(tensor_values), dtype=torch.long)
        for iteration in range(20):
            new_assignments = pairwise_simplex_distance(
                tensor_values, centres, distance=distance
            ).argmin(1)
            if torch.equal(new_assignments, assignments) and iteration > 0:
                break
            assignments = new_assignments
            for cluster_index in range(clusters):
                selected = assignments == cluster_index
                members = tensor_values[selected]
                if len(members):
                    member_weights = torch.as_tensor(
                        sample_weights[selected.numpy()], dtype=members.dtype
                    )
                    centres[cluster_index] = (
                        members * member_weights.unsqueeze(1)
                    ).sum(0) / member_weights.sum().clamp_min(1e-8)
            centres = centres.clamp_min(1e-8)
            centres /= centres.sum(1, keepdim=True)
        counts = np.bincount(
            assignments.numpy(), weights=sample_weights, minlength=clusters
        ).astype(np.float64)
        raw_counts = np.bincount(
            assignments.numpy(), minlength=clusters
        ).astype(np.int64)
        locations = np.maximum(centres.numpy(), 1e-8)
        locations /= locations.sum(axis=1, keepdims=True)
        # Degenerate embeddings can make two deterministic initial centres
        # identical.  K-means then leaves one nominal cluster empty.  Empty
        # prototypes are not evidence and, more importantly, would make a
        # singleton phase look like a genuine multi-modal measure to the OT
        # entropy gate.  Remove them before normalising the empirical mass.
        supported = counts > 1e-12
        locations = locations[supported]
        counts = counts[supported]
        raw_counts = raw_counts[supported]
        return {
            "locations": locations.astype(np.float32),
            "weights": counts / counts.sum(),
            "sample_count": int(len(values)),
            "effective_sample_count": float(sample_weights.sum()),
            "cluster_sample_counts": raw_counts,
        }

    def _resolve_prototype_states(self, task_values, labels, posteriors,
                                  excluded=None):
        """Resolve visible and conservative pseudo states for prototype mining.

        A dense candidate is accepted only when the personalised classifier
        is confident *and* its task-simplex point is closer (in Jeffreys
        geometry) to the visible centroid of the proposed state than to the
        opposite-state centroid.  The number accepted per task/state is then
        capped relative to visible support so pseudo evidence cannot invent a
        large phase measure from a handful of labels.
        """
        task_values = np.asarray(task_values, dtype=np.float32)
        labels = np.asarray(labels)
        posteriors = np.asarray(posteriors, dtype=np.float32)
        resolved = labels.copy()
        excluded = (
            np.zeros_like(resolved, dtype=bool)
            if excluded is None else np.asarray(excluded, dtype=bool)
        )
        if excluded.shape != resolved.shape:
            raise ValueError("excluded must match the label matrix")
        resolved[excluded] = -1
        evidence = np.zeros_like(resolved, dtype=np.float32)
        visible = (resolved >= 0) & ~excluded
        evidence[visible] = 1.0
        confidence = posteriors.max(axis=-1)
        proposed_state = posteriors.argmax(axis=-1)
        pseudo = np.zeros_like(visible, dtype=bool)
        candidate_count = 0
        anchor_agreement_count = 0
        crossfit_reliability = np.ones((labels.shape[1], 2), dtype=np.float32)
        crossfit_accepted = np.zeros((labels.shape[1], 2), dtype=np.int64)
        crossfit_correct = np.zeros((labels.shape[1], 2), dtype=np.int64)

        for task_index in range(labels.shape[1]):
            visible_centres = []
            complete_anchors = True
            for state in (0, 1):
                selected = (
                    visible[:, task_index]
                    & (resolved[:, task_index] == state)
                )
                if not selected.any():
                    complete_anchors = False
                    break
                centre = task_values[selected, task_index].mean(axis=0)
                centre = np.maximum(centre, 1e-8)
                visible_centres.append(centre / centre.sum())
            if not complete_anchors:
                continue
            if self.crossfit_pseudo_reliability:
                # Each validation anchor is classified using centroids that
                # exclude it.  The class-specific Wilson lower bound then
                # makes low-support or unreliable pseudo evidence conservative
                # without adding a tuned reliability threshold.
                for anchor in np.flatnonzero(visible[:, task_index]):
                    target = int(resolved[anchor, task_index])
                    loo_centres = []
                    valid_loo = True
                    for state in (0, 1):
                        selected = (
                            visible[:, task_index]
                            & (resolved[:, task_index] == state)
                        )
                        if state == target:
                            selected = selected.copy()
                            selected[anchor] = False
                        if not selected.any():
                            valid_loo = False
                            break
                        centre = task_values[selected, task_index].mean(axis=0)
                        centre = np.maximum(centre, 1e-8)
                        loo_centres.append(centre / centre.sum())
                    if not valid_loo:
                        continue
                    proposed = int(proposed_state[anchor, task_index])
                    if confidence[anchor, task_index] < self.prototype_pseudo_confidence:
                        continue
                    anchor_distances = self._semantic_distances(
                        torch.from_numpy(task_values[anchor:anchor + 1, task_index]),
                        torch.from_numpy(np.asarray(loo_centres, dtype=np.float32)),
                    ).numpy()[0]
                    if anchor_distances[proposed] >= anchor_distances[1 - proposed]:
                        continue
                    crossfit_accepted[task_index, proposed] += 1
                    crossfit_correct[task_index, proposed] += int(proposed == target)
                for state in (0, 1):
                    count = int(crossfit_accepted[task_index, state])
                    if count == 0:
                        crossfit_reliability[task_index, state] = 0.0
                        continue
                    proportion = float(crossfit_correct[task_index, state]) / count
                    z_squared = 1.96 ** 2
                    lower = (
                        proportion + z_squared / (2.0 * count)
                        - 1.96 * np.sqrt(
                            proportion * (1.0 - proportion) / count
                            + z_squared / (4.0 * count ** 2)
                        )
                    ) / (1.0 + z_squared / count)
                    crossfit_reliability[task_index, state] = float(
                        np.clip(lower, 0.0, 1.0)
                    )
            distances = self._semantic_distances(
                torch.from_numpy(task_values[:, task_index]),
                torch.from_numpy(np.asarray(visible_centres, dtype=np.float32)),
            ).numpy()
            for state in (0, 1):
                candidates = np.flatnonzero(
                    (~visible[:, task_index])
                    & (~excluded[:, task_index])
                    & (proposed_state[:, task_index] == state)
                    & (confidence[:, task_index]
                       >= self.prototype_pseudo_confidence)
                )
                candidate_count += int(len(candidates))
                if not len(candidates):
                    continue
                agreed = candidates[
                    distances[candidates, state]
                    < distances[candidates, 1 - state]
                ]
                anchor_agreement_count += int(len(agreed))
                visible_count = int((
                    visible[:, task_index]
                    & (resolved[:, task_index] == state)
                ).sum())
                cap = int(np.floor(
                    self.prototype_pseudo_ratio_cap * visible_count
                ))
                if cap <= 0:
                    continue
                # Highest-confidence candidates win; the sample index is an
                # explicit stable tie-breaker independent of loader order.
                order = np.lexsort((agreed, -confidence[agreed, task_index]))
                accepted = agreed[order[:cap]]
                pseudo[accepted, task_index] = True

        resolved[pseudo] = proposed_state[pseudo]
        evidence[pseudo] = confidence[pseudo] * self.prototype_pseudo_weight
        if self.crossfit_pseudo_reliability and pseudo.any():
            _, task_indices = np.indices(pseudo.shape)
            evidence[pseudo] *= crossfit_reliability[
                task_indices[pseudo], proposed_state[pseudo]
            ]
        return resolved, evidence, visible, pseudo, {
            "pseudo_candidate_count": int(candidate_count),
            "pseudo_anchor_agreement_count": int(anchor_agreement_count),
            "pseudo_assignment_count": int(pseudo.sum()),
            "crossfit_pseudo_reliability_enabled": bool(
                self.crossfit_pseudo_reliability
            ),
            "crossfit_pseudo_validation_accepted": int(crossfit_accepted.sum()),
            "crossfit_pseudo_validation_correct": int(crossfit_correct.sum()),
            "crossfit_pseudo_reliability_mean": float(
                crossfit_reliability.mean()
                if self.crossfit_pseudo_reliability else 1.0
            ),
        }

    def _infer_anchored_prototype_phases(self, task_values, resolved_labels,
                                         visible, pseudo, true_phases):
        """Transfer task-specific submeter phase anchors in simplex space."""
        phases = np.full_like(resolved_labels, -1, dtype=np.int8)
        anchored = visible & (true_phases >= 0)
        phases[anchored] = true_phases[anchored]
        assigned = 0
        candidate_count = 0
        for task_index in range(resolved_labels.shape[1]):
            for state in (0, 1):
                phase_centres, phase_indices = [], []
                for phase_index in range(len(PHASE_NAMES)):
                    selected = (
                        anchored[:, task_index]
                        & (resolved_labels[:, task_index] == state)
                        & (true_phases[:, task_index] == phase_index)
                    )
                    if int(selected.sum()) < self.phase_min_visible_support:
                        continue
                    centre = task_values[selected, task_index].mean(axis=0)
                    centre = np.maximum(centre, 1e-8)
                    phase_centres.append(centre / centre.sum())
                    phase_indices.append(phase_index)
                # A one-class teacher cannot distinguish operating stages.
                if len(phase_centres) < 2:
                    continue
                candidates = np.flatnonzero(
                    pseudo[:, task_index]
                    & (resolved_labels[:, task_index] == state)
                )
                candidate_count += int(len(candidates))
                if not len(candidates):
                    continue
                distances = self._semantic_distances(
                    torch.from_numpy(task_values[candidates, task_index]),
                    torch.from_numpy(np.asarray(
                        phase_centres, dtype=np.float32
                    )),
                )
                posterior = torch.softmax(
                    -distances / max(self.temperature, 1e-6), dim=1
                )
                confidence, choice = posterior.max(dim=1)
                accepted = confidence.ge(self.prototype_pseudo_confidence)
                if accepted.any():
                    accepted_candidates = candidates[accepted.numpy()]
                    accepted_choices = choice[accepted].numpy()
                    phases[accepted_candidates, task_index] = np.asarray(
                        phase_indices, dtype=np.int8
                    )[accepted_choices]
                    assigned += int(accepted.sum())
        return phases, {
            "phase_teacher_candidate_count": candidate_count,
            "phase_teacher_assignment_count": assigned,
            "submeter_phase_anchor_count": int(anchored.sum()),
        }

    def extract_prototypes(self, num_clusters=5, max_samples=10000,
                           mode="task_state"):
        """Build task/state, hierarchical phase, or legacy generic measures."""
        self.model.eval()
        chunks, task_chunks, label_chunks, waveform_chunks = [], [], [], []
        posterior_chunks = []
        with torch.no_grad():
            for x, labels in self._readonly_training_batches(max_samples):
                device_x = x.to(self.device)
                waveform_chunks.append(x.cpu().numpy())
                chunks.append(self.model.get_simplex(x=device_x).cpu().numpy())
                if self.task_names:
                    task_chunks.append(
                        self.model.get_task_simplex(x=device_x).cpu().numpy()
                    )
                    posterior_chunks.append(
                        self.model(device_x).softmax(dim=-1).cpu().numpy()
                    )
                label_chunks.append(labels.cpu().numpy())
        if not chunks:
            raise ValueError(f"Client {self.client_id} has no samples for prototypes")
        values = np.concatenate(chunks, axis=0)[:max_samples]
        task_values = (
            np.concatenate(task_chunks, axis=0)[:max_samples]
            if task_chunks else None
        )
        observed_labels = np.concatenate(label_chunks, axis=0)[:max_samples]
        if (mode in {"task_state", "task_phase"} and self.task_names
                and task_values is not None
                and observed_labels.ndim == 2
                and observed_labels.shape[1] == len(self.task_names)):
            all_task_values = task_values
            all_waveforms = np.concatenate(
                waveform_chunks, axis=0
            )[:max_samples]
            all_labels = observed_labels
            all_posteriors = np.concatenate(
                posterior_chunks, axis=0
            )[:max_samples]
            if all_posteriors.ndim == 2:
                all_posteriors = all_posteriors[:, None, :]
            base_windows = len(all_labels)
            dense_windows = 0
            if mode == "task_phase" and hasattr(
                    self.train_loader.dataset, "dense_prototype_windows"):
                dense_inputs, _ = self.train_loader.dataset.dense_prototype_windows(
                    stride=self.prototype_dense_stride,
                    max_windows=self.prototype_max_dense_windows,
                )
                dense_windows = int(len(dense_inputs))
                if dense_windows:
                    dense_task, dense_posteriors = [], []
                    batch_size = int(self.train_loader.batch_size or 1)
                    with torch.no_grad():
                        for start in range(0, dense_windows, batch_size):
                            batch = dense_inputs[start:start + batch_size]
                            device_batch = batch.to(self.device)
                            dense_task.append(
                                self.model.get_task_simplex(
                                    x=device_batch
                                ).cpu().numpy()
                            )
                            dense_posteriors.append(
                                self.model(device_batch).softmax(
                                    dim=-1
                                ).cpu().numpy()
                            )
                    all_task_values = np.concatenate((
                        all_task_values, np.concatenate(dense_task, axis=0)
                    ), axis=0)
                    all_waveforms = np.concatenate((
                        all_waveforms, dense_inputs.numpy()
                    ), axis=0)
                    dense_posterior_values = np.concatenate(
                        dense_posteriors, axis=0
                    )
                    if dense_posterior_values.ndim == 2:
                        dense_posterior_values = dense_posterior_values[
                            :, None, :
                        ]
                    all_posteriors = np.concatenate((
                        all_posteriors, dense_posterior_values,
                    ), axis=0)
                    all_labels = np.concatenate((
                        all_labels,
                        np.full(
                            (dense_windows, len(self.task_names)), -1,
                            dtype=all_labels.dtype,
                        ),
                    ), axis=0)

            prototype_holdout = np.zeros_like(all_labels, dtype=bool)
            if mode == "task_phase" and self.prototype_gate_holdout is not None:
                prototype_holdout[:base_windows] = (
                    self.prototype_gate_holdout[:base_windows]
                )
            (
                resolved_labels, evidence_weights, visible, pseudo,
                pseudo_diagnostics,
            ) = self._resolve_prototype_states(
                all_task_values, all_labels, all_posteriors,
                excluded=prototype_holdout,
            )
            phase_diagnostics = {}
            if (mode == "task_phase" and self.phase_submeter_anchors and hasattr(
                    self.train_loader.dataset,
                    "visible_submeter_phase_labels")):
                true_phases = np.full_like(resolved_labels, -1, dtype=np.int8)
                true_phases[:base_windows] = (
                    self.train_loader.dataset.visible_submeter_phase_labels(
                        np.arange(base_windows)
                    )
                )
                if self.prototype_gate_holdout is not None:
                    true_phases[:base_windows][
                        self.prototype_gate_holdout[:base_windows]
                    ] = -1
                phase_labels, phase_diagnostics = (
                    self._infer_anchored_prototype_phases(
                        all_task_values, resolved_labels, visible, pseudo,
                        true_phases,
                    )
                )
            else:
                phase_labels = (
                    infer_operating_phases(
                        all_waveforms, resolved_labels,
                        delta_threshold=self.phase_delta_threshold,
                    ) if mode == "task_phase" else None
                )
            groups = {}
            clusters_per_state = max(1, int(num_clusters) // 2)
            for task_index, task_name in enumerate(self.task_names):
                if task_name not in self.available_task_names:
                    continue
                states = {}
                for state in (0, 1):
                    selected = resolved_labels[:, task_index] == state
                    if not selected.any():
                        continue
                    if mode == "task_state":
                        state_weights = evidence_weights[selected, task_index]
                        measure = self._cluster_measure(
                            all_task_values[selected, task_index],
                            clusters_per_state,
                            (state_weights
                             if self.weight_task_state_pseudo_support
                             else None),
                            distance=self.semantic_distance,
                        )
                        measure.update({
                            "prototype_sample_count": int(selected.sum()),
                            "visible_sample_count": int(
                                (selected & visible[:, task_index]).sum()
                            ),
                            "pseudo_sample_count": int(
                                (selected & pseudo[:, task_index]).sum()
                            ),
                        })
                        states[str(state)] = measure
                        continue
                    state_weights = evidence_weights[selected, task_index]
                    fallback = self._cluster_measure(
                        all_task_values[selected, task_index],
                        max(2, clusters_per_state), state_weights,
                        distance=self.semantic_distance,
                    )
                    fallback.update({
                        "prototype_sample_count": int(selected.sum()),
                        "level": "state_fallback",
                        "visible_sample_count": int(
                            (selected & visible[:, task_index]).sum()
                        ),
                        "pseudo_sample_count": int(
                            (selected & pseudo[:, task_index]).sum()
                        ),
                    })
                    phases = {STATE_FALLBACK: fallback}
                    for phase_index, phase_name in enumerate(PHASE_NAMES):
                        phase_selected = selected & (
                            phase_labels[:, task_index] == phase_index
                        )
                        phase_visible = phase_selected & visible[:, task_index]
                        visible_phase_count = int(phase_visible.sum())
                        if visible_phase_count < self.phase_min_visible_support:
                            continue
                        # Repeat the pseudo-evidence cap inside each phase.
                        # A state-level cap alone could otherwise concentrate
                        # all guessed windows in a phase with no direct anchor.
                        phase_pseudo_indices = np.flatnonzero(
                            phase_selected & pseudo[:, task_index]
                        )
                        phase_pseudo_cap = int(np.floor(
                            self.prototype_pseudo_ratio_cap
                            * visible_phase_count
                        ))
                        if len(phase_pseudo_indices) > phase_pseudo_cap:
                            phase_evidence = evidence_weights[
                                phase_pseudo_indices, task_index
                            ]
                            order = np.lexsort((
                                phase_pseudo_indices, -phase_evidence
                            ))
                            kept_pseudo = phase_pseudo_indices[
                                order[:phase_pseudo_cap]
                            ]
                            phase_selected = phase_visible.copy()
                            phase_selected[kept_pseudo] = True
                        phase_weights = evidence_weights[
                            phase_selected, task_index
                        ]
                        if (int(phase_selected.sum()) < self.phase_clusters
                                or float(phase_weights.sum())
                                < self.phase_min_support):
                            continue
                        measure = self._cluster_measure(
                            all_task_values[phase_selected, task_index],
                            self.phase_clusters, phase_weights,
                            distance=self.semantic_distance,
                        )
                        # A phase is shared only when it contains at least two
                        # occupied semantic modes.  Otherwise the state-level
                        # fallback is the honest representation of its support.
                        if len(measure["locations"]) < 2:
                            continue
                        measure.update({
                            "prototype_sample_count": int(phase_selected.sum()),
                            "phase": phase_name,
                            "level": "phase",
                            "visible_sample_count": int((
                                phase_selected & visible[:, task_index]
                            ).sum()),
                            "pseudo_sample_count": int((
                                phase_selected & pseudo[:, task_index]
                            ).sum()),
                        })
                        phases[phase_name] = measure
                    if phases:
                        states[str(state)] = phases
                if states:
                    groups[task_name] = states
            if groups:
                return {
                    "kind": ("task_phase_conditional" if mode == "task_phase"
                             else "task_conditional"),
                    "tasks": groups,
                    "sample_count": int(len(self.train_loader.dataset)),
                    "prototype_sample_count": int(len(all_task_values)),
                    "base_window_count": int(base_windows),
                    "dense_window_count": int(dense_windows),
                    **pseudo_diagnostics,
                    **phase_diagnostics,
                    "hierarchical_fallback": mode == "task_phase",
                    "client_id": self.client_id,
                }

        measure = self._cluster_measure(
            values, num_clusters, distance=self.semantic_distance
        )
        measure.update({
            "sample_count": int(len(self.train_loader.dataset)),
            "prototype_sample_count": int(len(values)),
            "client_id": self.client_id,
        })
        return measure

    @staticmethod
    def _event_transition_losses(scores, targets, valid):
        """Per-anchor soft event-boundary/continuity loss.

        A positive or negative target difference marks a true boundary;
        a zero difference marks a segment that should remain continuous.
        Only adjacent valid views from the same calendar month contribute.
        """
        pair_valid = (
            valid[:, :-1] & valid[:, 1:]
            & targets[:, :-1].ge(0) & targets[:, 1:].ge(0)
        )
        predicted_delta = scores[:, 1:] - scores[:, :-1]
        target_delta = (
            targets[:, 1:].float() - targets[:, :-1].float()
        )
        errors = F.smooth_l1_loss(
            predicted_delta, target_delta, reduction="none"
        )
        weights = pair_valid.to(errors.dtype)
        counts = weights.sum(dim=1)
        losses = (errors * weights).sum(dim=1) / counts.clamp_min(1.0)
        return losses, counts.gt(0)

    @staticmethod
    def _autograd_map(loss, named_parameters, retain_graph=False):
        gradients = torch.autograd.grad(
            loss, [parameter for _, parameter in named_parameters],
            retain_graph=retain_graph, allow_unused=True,
        )
        return {
            name: (None if gradient is None else gradient.detach())
            for (name, _), gradient in zip(named_parameters, gradients)
        }

    @staticmethod
    def _gradient_inner_product(first, second):
        return sum(
            float(value.mul(second[name]).sum())
            for name, value in first.items()
            if value is not None and second.get(name) is not None
        )

    def _parameter_guard_batches(self):
        """Gradient memories for every held-out anchor-task pair locally.

        A phase residual changes the shared encoder, so its collateral effect
        is not confined to the appliance that produced that residual.  Each
        fixed batch therefore contains the union of held-out rows and masks
        supervision down to task labels that were explicitly reserved for
        gating.  Classification and event gradients consequently describe
        the complete local prediction function, including cross-task effects.
        """
        selected = torch.nonzero(
            self.phase_gate_task_mask.any(dim=1), as_tuple=False
        ).flatten()
        if not len(selected):
            return []
        named_parameters = self._shared_named_parameters()
        memories = []
        for start in range(0, len(selected), self.phase_utility_batch_size):
            indices = selected[start:start + self.phase_utility_batch_size]
            task_mask = self.phase_gate_task_mask[indices]
            targets = self.phase_gate_labels[indices].clone()
            if targets.ndim == 1:
                targets = targets.unsqueeze(1)
            valid_targets = task_mask & targets.ge(0)
            targets[~valid_targets] = -1
            classification_loss = self._supervised_objective(
                self.phase_gate_inputs[indices], targets
            )
            classification_gradient = self._autograd_map(
                classification_loss, named_parameters
            )

            event_loss = None
            event_gradient = None
            if all(item is not None for item in (
                    self.phase_gate_event_inputs,
                    self.phase_gate_event_targets,
                    self.phase_gate_event_valid)):
                event_inputs = self.phase_gate_event_inputs[indices]
                event_shape = event_inputs.shape
                event_logits = self.model(event_inputs.reshape(
                    -1, *event_shape[2:]
                ))
                if event_logits.ndim == 2:
                    event_task_logits = event_logits.unsqueeze(1)
                else:
                    event_task_logits = event_logits
                event_scores = event_task_logits.softmax(dim=-1)[
                    ..., 1
                ].reshape(event_shape[0], event_shape[1], -1)
                event_targets = self.phase_gate_event_targets[
                    indices
                ]
                event_valid = (
                    self.phase_gate_event_valid[indices].unsqueeze(-1)
                    & event_targets.ge(0)
                    & task_mask.unsqueeze(1)
                )
                event_losses, usable = self._event_transition_losses(
                    event_scores, event_targets, event_valid
                )
                if usable.any():
                    event_loss = event_losses[usable].mean()
                    event_gradient = self._autograd_map(
                        event_loss, named_parameters
                    )
            memories.append({
                "classification_loss": float(classification_loss.detach()),
                "classification_gradient": classification_gradient,
                "event_loss": (
                    None if event_loss is None else float(event_loss.detach())
                ),
                "event_gradient": event_gradient,
                "classification_anchor_tasks": int(valid_targets.sum()),
                "classification_tasks": tuple(torch.nonzero(
                    valid_targets.any(dim=0), as_tuple=False
                ).flatten().cpu().tolist()),
                "event_anchor_tasks": int(usable.sum()) if event_loss is not None else 0,
            })
        return memories

    def _parameter_counterfactual_utilities(
            self, task_index, selected, fallback, phase_measure,
            evaluation_batches):
        """First-order utility of replacing state by phase semantic descent."""
        named_parameters = self._shared_named_parameters()
        task_probabilities = self.model.get_task_simplex(
            x=self.phase_gate_inputs[selected]
        )[:, task_index]
        state_loss = self._aligned_measure_loss(
            task_probabilities, fallback
        ).mean()
        phase_loss = self._aligned_measure_loss(
            task_probabilities, phase_measure
        ).mean()
        state_gradient = self._autograd_map(
            state_loss, named_parameters, retain_graph=True
        )
        phase_gradient = self._autograd_map(
            phase_loss, named_parameters
        )
        direction = {}
        state_norm_sq = phase_norm_sq = direction_norm_sq = 0.0
        for name, _ in named_parameters:
            state_value = state_gradient.get(name)
            phase_value = phase_gradient.get(name)
            if state_value is not None:
                state_norm_sq += float(state_value.square().sum())
            if phase_value is not None:
                phase_norm_sq += float(phase_value.square().sum())
            if state_value is None and phase_value is None:
                direction[name] = None
                continue
            if state_value is None:
                value = phase_value
            elif phase_value is None:
                value = -state_value
            else:
                value = phase_value - state_value
            direction[name] = value
            direction_norm_sq += float(value.square().sum())
        reference_norm = max(
            state_norm_sq ** 0.5, phase_norm_sq ** 0.5, 1e-8
        )
        normalised_direction = {
            name: (None if value is None else value / reference_norm)
            for name, value in direction.items()
        }
        classification_values, event_values = [], []
        for memory in evaluation_batches:
            classification_values.append(
                self.phase_utility_step * self._gradient_inner_product(
                    memory["classification_gradient"], normalised_direction
                ) / max(abs(memory["classification_loss"]), 1e-6)
            )
            if memory["event_gradient"] is not None:
                event_values.append(
                    self.phase_utility_step * self._gradient_inner_product(
                        memory["event_gradient"], normalised_direction
                    ) / max(abs(memory["event_loss"]), 1e-6)
                )
        return {
            "classification": torch.as_tensor(
                classification_values, device=self.device, dtype=torch.float32
            ),
            "event": torch.as_tensor(
                event_values, device=self.device, dtype=torch.float32
            ),
            "direction_norm": direction_norm_sq ** 0.5,
            "reference_norm": reference_norm,
            "evaluation_batches": len(evaluation_batches),
            "evaluation_anchor_tasks": sum(
                item["classification_anchor_tasks"]
                for item in evaluation_batches
            ),
            "evaluation_task_count": len({
                task_index
                for item in evaluation_batches
                for task_index in item["classification_tasks"]
            }),
            "local_heldout_task_count": int(
                self.phase_gate_task_mask.any(dim=0).sum()
            ),
            "event_evaluation_anchor_tasks": sum(
                item["event_anchor_tasks"] for item in evaluation_batches
            ),
        }

    def _apply_functional_phase_gates(self, global_measure):
        """Cross-fit phase gates using sequential counterfactual utility.

        The held-out anchors never enter prototype construction.  Utility is
        measured by counterfactually applying one entropic mirror-descent step
        for the state and phase targets in the task simplex.  A residual must
        improve held-out supervised loss *and* improve a soft boundary/
        continuity loss on same-month early/centre/late aggregate views. Thus
        a geometrically matchable phase is shared only when it helps the local
        prediction function without degrading its event structure.
        """
        self.last_phase_gate_diagnostics = []
        if (global_measure is None
                or global_measure.get("kind") != "task_phase_conditional"):
            return
        has_anchors = all(item is not None for item in (
            self.phase_gate_inputs, self.phase_gate_labels,
            self.phase_gate_ids, self.phase_gate_task_mask,
        ))
        features = task_probabilities = base_logits = None
        event_task_probabilities = event_base_logits = None
        if has_anchors:
            self.model.eval()
            with torch.no_grad():
                features = self.model.get_features(self.phase_gate_inputs)
                task_probabilities = self.model.get_task_simplex(
                    features=features
                )
                base_logits = self.model.classify_features(features)
                if self.phase_event_gating and all(item is not None for item in (
                        self.phase_gate_event_inputs,
                        self.phase_gate_event_targets,
                        self.phase_gate_event_valid)):
                    event_shape = self.phase_gate_event_inputs.shape
                    flat_event_inputs = self.phase_gate_event_inputs.reshape(
                        -1, *event_shape[2:]
                    )
                    event_features = self.model.get_features(flat_event_inputs)
                    event_task_probabilities = self.model.get_task_simplex(
                        features=event_features
                    ).reshape(event_shape[0], event_shape[1],
                              len(self.task_names), -1)
                    raw_event_logits = self.model.classify_features(
                        event_features
                    )
                    if raw_event_logits.ndim == 2:
                        raw_event_logits = raw_event_logits.unsqueeze(1)
                    event_base_logits = raw_event_logits.reshape(
                        event_shape[0], event_shape[1],
                        len(self.task_names), -1
                    )
        parameter_guard_batches = []
        if self.phase_parameter_gating and has_anchors:
            parameter_guard_batches = self._parameter_guard_batches()

        for task_index, task_name in enumerate(self.task_names):
            task_measure = global_measure.get("tasks", {}).get(task_name, {})
            for state_key, phase_measures in task_measure.items():
                fallback = phase_measures.get(STATE_FALLBACK)
                for phase_name, measure in phase_measures.items():
                    if phase_name == STATE_FALLBACK:
                        continue
                    structural_gate = float(np.clip(
                        measure.get(
                            "structural_hierarchical_gate",
                            measure.get("hierarchical_gate", 1.0),
                        ), 0.0, 1.0,
                    ))
                    measure["structural_hierarchical_gate"] = structural_gate
                    phase_index = (
                        PHASE_NAMES.index(phase_name)
                        if phase_name in PHASE_NAMES else -1
                    )
                    selected = None
                    if has_anchors and phase_index >= 0:
                        selected = (
                            self.phase_gate_task_mask[:, task_index]
                            & self.phase_gate_labels[:, task_index].eq(
                                int(state_key)
                            )
                            & self.phase_gate_ids[:, task_index].eq(phase_index)
                        )
                    anchor_count = int(selected.sum()) if selected is not None else 0
                    utility_mean = float("nan")
                    utility_se = float("nan")
                    utility_lcb = float("nan")
                    utility_ema = float("nan")
                    sequential_se = float("nan")
                    sequential_lcb = float("nan")
                    sequential_ucb = float("nan")
                    sequential_batch_count = 0
                    sequential_history_count = 0
                    sequential_active = False
                    functional_score = 0.0
                    event_anchor_count = 0
                    event_utility_mean = float("nan")
                    event_utility_se = float("nan")
                    event_sequential_mean = float("nan")
                    event_sequential_se = float("nan")
                    event_sequential_lcb = float("nan")
                    event_sequential_ucb = float("nan")
                    event_sequential_batch_count = 0
                    event_sequential_history_count = 0
                    event_sequential_active = False
                    event_utility_score = 0.0
                    event_guard_passed = False
                    parameter_direction_norm = float("nan")
                    parameter_reference_norm = float("nan")
                    parameter_evaluation_batches = 0
                    parameter_evaluation_anchor_tasks = 0
                    parameter_evaluation_task_count = 0
                    parameter_local_heldout_task_count = 0
                    parameter_event_evaluation_anchor_tasks = 0
                    if (self.phase_functional_gating
                            and fallback is not None
                            and anchor_count >= self.phase_utility_min_anchors):
                        probabilities = (
                            task_probabilities[selected, task_index]
                            .detach().clone().requires_grad_(True)
                        )
                        if base_logits.ndim == 2:
                            local_base = base_logits[selected]
                        else:
                            local_base = base_logits[selected, task_index]
                        logits = local_base.detach() + self.model.task_fc[
                            task_index
                        ](probabilities)
                        targets = self.phase_gate_labels[
                            selected, task_index
                        ]
                        state_gradient = torch.autograd.grad(
                            self._aligned_measure_loss(
                                probabilities, fallback
                            ).sum(), probabilities,
                        )[0]
                        phase_gradient = torch.autograd.grad(
                            self._aligned_measure_loss(
                                probabilities, measure
                            ).sum(), probabilities,
                        )[0]
                        log_probabilities = probabilities.detach().clamp_min(
                            1e-8
                        ).log()
                        state_candidate = torch.softmax(
                            log_probabilities
                            - self.phase_utility_step * state_gradient.detach(),
                            dim=1,
                        )
                        phase_candidate = torch.softmax(
                            log_probabilities
                            - self.phase_utility_step * phase_gradient.detach(),
                            dim=1,
                        )
                        state_logits = local_base.detach() + self.model.task_fc[
                            task_index
                        ](state_candidate)
                        phase_logits = local_base.detach() + self.model.task_fc[
                            task_index
                        ](phase_candidate)
                        state_losses = F.cross_entropy(
                            state_logits, targets, reduction="none"
                        )
                        phase_losses = F.cross_entropy(
                            phase_logits, targets, reduction="none"
                        )
                        utility = (
                            (state_losses - phase_losses)
                            / state_losses.detach().clamp_min(1e-8)
                        )
                        if self.phase_parameter_gating:
                            parameter_result = (
                                self._parameter_counterfactual_utilities(
                                    task_index, selected, fallback, measure,
                                    parameter_guard_batches,
                                )
                            )
                            utility = parameter_result["classification"]
                            event_utility = parameter_result["event"]
                            parameter_direction_norm = parameter_result[
                                "direction_norm"
                            ]
                            parameter_reference_norm = parameter_result[
                                "reference_norm"
                            ]
                            parameter_evaluation_batches = parameter_result[
                                "evaluation_batches"
                            ]
                            parameter_evaluation_anchor_tasks = parameter_result[
                                "evaluation_anchor_tasks"
                            ]
                            parameter_evaluation_task_count = parameter_result[
                                "evaluation_task_count"
                            ]
                            parameter_local_heldout_task_count = (
                                parameter_result["local_heldout_task_count"]
                            )
                            parameter_event_evaluation_anchor_tasks = (
                                parameter_result[
                                    "event_evaluation_anchor_tasks"
                                ]
                            )
                        evidence = self._update_phase_utility_evidence(
                            (task_name, int(state_key), phase_name), utility,
                            prebatched=self.phase_parameter_gating,
                        )
                        utility_mean = evidence["current_mean"]
                        utility_se = evidence["current_se"]
                        utility_lcb = utility_mean - utility_se
                        utility_ema = evidence["sequential_mean"]
                        sequential_se = evidence["sequential_se"]
                        sequential_lcb = evidence["sequential_lcb"]
                        sequential_ucb = evidence["sequential_ucb"]
                        sequential_batch_count = evidence["batch_count"]
                        sequential_history_count = evidence["history_count"]
                        sequential_active = evidence["active"]
                        functional_score = evidence["score"]
                        if self.phase_parameter_gating and len(event_utility):
                            event_anchor_count = int((
                                self.phase_gate_task_mask[:, task_index]
                            ).sum())
                            event_evidence = self._update_phase_utility_evidence(
                                (task_name, int(state_key), phase_name,
                                 "parameter_event"),
                                event_utility, prebatched=True,
                            )
                            event_utility_mean = event_evidence["current_mean"]
                            event_utility_se = event_evidence["current_se"]
                            event_sequential_mean = event_evidence[
                                "sequential_mean"
                            ]
                            event_sequential_se = event_evidence[
                                "sequential_se"
                            ]
                            event_sequential_lcb = event_evidence[
                                "sequential_lcb"
                            ]
                            event_sequential_ucb = event_evidence[
                                "sequential_ucb"
                            ]
                            event_sequential_batch_count = event_evidence[
                                "batch_count"
                            ]
                            event_sequential_history_count = event_evidence[
                                "history_count"
                            ]
                            event_sequential_active = event_evidence["active"]
                            event_utility_score = event_evidence["score"]
                            event_guard_passed = event_utility_score > 0.0
                        if (self.phase_event_gating
                                and event_task_probabilities is not None
                                and event_base_logits is not None):
                            event_simplex = event_task_probabilities[
                                selected, :, task_index
                            ]
                            event_local_base = event_base_logits[
                                selected, :, task_index
                            ]
                            event_logits = (
                                event_local_base
                                + self.model.task_fc[task_index](event_simplex)
                            )
                            state_scores = event_logits.softmax(dim=-1)[
                                ..., 1
                            ].clone()
                            phase_scores = state_scores.clone()
                            state_scores[:, 1] = state_logits.softmax(
                                dim=-1
                            )[:, 1]
                            phase_scores[:, 1] = phase_logits.softmax(
                                dim=-1
                            )[:, 1]
                            event_targets = self.phase_gate_event_targets[
                                selected, :, task_index
                            ]
                            event_valid = (
                                self.phase_gate_event_valid[selected]
                                & event_targets.ge(0)
                            )
                            state_event_losses, state_event_valid = (
                                self._event_transition_losses(
                                    state_scores, event_targets, event_valid
                                )
                            )
                            phase_event_losses, phase_event_valid = (
                                self._event_transition_losses(
                                    phase_scores, event_targets, event_valid
                                )
                            )
                            usable_event = (
                                state_event_valid & phase_event_valid
                            )
                            event_anchor_count = int(usable_event.sum())
                            if event_anchor_count >= self.phase_utility_min_anchors:
                                event_utility = (
                                    state_event_losses[usable_event]
                                    - phase_event_losses[usable_event]
                                ) / state_event_losses[usable_event].detach().clamp_min(
                                    1e-6
                                )
                                event_evidence = (
                                    self._update_phase_utility_evidence(
                                        (task_name, int(state_key), phase_name,
                                         "event"),
                                        event_utility,
                                    )
                                )
                                event_utility_mean = event_evidence[
                                    "current_mean"
                                ]
                                event_utility_se = event_evidence[
                                    "current_se"
                                ]
                                event_sequential_mean = event_evidence[
                                    "sequential_mean"
                                ]
                                event_sequential_se = event_evidence[
                                    "sequential_se"
                                ]
                                event_sequential_lcb = event_evidence[
                                    "sequential_lcb"
                                ]
                                event_sequential_ucb = event_evidence[
                                    "sequential_ucb"
                                ]
                                event_sequential_batch_count = event_evidence[
                                    "batch_count"
                                ]
                                event_sequential_history_count = event_evidence[
                                    "history_count"
                                ]
                                event_sequential_active = event_evidence[
                                    "active"
                                ]
                                event_utility_score = event_evidence["score"]
                                event_guard_passed = event_utility_score > 0.0
                    if self.phase_functional_gating:
                        # Functional evidence is the veto: a phase with no
                        # positive local benefit is assigned exactly zero.
                        # OT reliability and the stricter structural gate are
                        # confidence signals, combined as a soft OR so that a
                        # temporal-warmup zero cannot suppress current,
                        # cross-fitted evidence by itself.
                        alignment_reliability = float(np.clip(
                            measure.get("reliability", 0.0), 0.0, 1.0
                        ))
                        structural_confidence = 1.0 - (
                            (1.0 - alignment_reliability)
                            * (1.0 - structural_gate)
                        )
                        requires_event_guard = (
                            self.phase_event_gating
                            or self.phase_parameter_gating
                        )
                        joint_utility_score = (
                            min(functional_score, event_utility_score)
                            if requires_event_guard else functional_score
                        )
                        counterfactual_gate = (
                            float((structural_confidence
                                   * joint_utility_score) ** 0.5)
                            if (structural_confidence > 0
                                and functional_score > 0
                                and (event_guard_passed
                                     or not requires_event_guard))
                            else 0.0
                        )
                    else:
                        alignment_reliability = float(np.clip(
                            measure.get("reliability", 0.0), 0.0, 1.0
                        ))
                        structural_confidence = structural_gate
                        joint_utility_score = structural_gate
                        counterfactual_gate = structural_gate
                    effective_gate = (
                        counterfactual_gate
                        if self.phase_residual_enabled else 0.0
                    )
                    measure.update({
                        "functional_anchor_count": anchor_count,
                        "functional_utility_mean": utility_mean,
                        "functional_utility_se": utility_se,
                        "functional_utility_lcb": utility_lcb,
                        "functional_utility_ema": utility_ema,
                        "sequential_utility_se": sequential_se,
                        "sequential_utility_lcb": sequential_lcb,
                        "sequential_utility_ucb": sequential_ucb,
                        "sequential_batch_count": sequential_batch_count,
                        "sequential_history_count": sequential_history_count,
                        "sequential_active": sequential_active,
                        "functional_utility_score": functional_score,
                        "event_anchor_count": event_anchor_count,
                        "event_utility_mean": event_utility_mean,
                        "event_utility_se": event_utility_se,
                        "event_sequential_mean": event_sequential_mean,
                        "event_sequential_se": event_sequential_se,
                        "event_sequential_lcb": event_sequential_lcb,
                        "event_sequential_ucb": event_sequential_ucb,
                        "event_sequential_batch_count": (
                            event_sequential_batch_count
                        ),
                        "event_sequential_history_count": (
                            event_sequential_history_count
                        ),
                        "event_sequential_active": event_sequential_active,
                        "event_utility_score": event_utility_score,
                        "event_guard_passed": event_guard_passed,
                        "joint_utility_score": joint_utility_score,
                        "structural_confidence": structural_confidence,
                        "counterfactual_gate": counterfactual_gate,
                        "phase_residual_enabled": self.phase_residual_enabled,
                        "phase_event_gating": self.phase_event_gating,
                        "phase_parameter_gating": self.phase_parameter_gating,
                        "parameter_direction_norm": parameter_direction_norm,
                        "parameter_reference_norm": parameter_reference_norm,
                        "parameter_evaluation_batches": (
                            parameter_evaluation_batches
                        ),
                        "parameter_evaluation_anchor_tasks": (
                            parameter_evaluation_anchor_tasks
                        ),
                        "parameter_evaluation_task_count": (
                            parameter_evaluation_task_count
                        ),
                        "parameter_local_heldout_task_count": (
                            parameter_local_heldout_task_count
                        ),
                        "parameter_event_evaluation_anchor_tasks": (
                            parameter_event_evaluation_anchor_tasks
                        ),
                        "hierarchical_gate": effective_gate,
                    })
                    self.last_phase_gate_diagnostics.append({
                        "task": task_name, "state": int(state_key),
                        "phase": phase_name,
                        "structural_gate": structural_gate,
                        "functional_anchor_count": anchor_count,
                        "functional_utility_mean": utility_mean,
                        "functional_utility_se": utility_se,
                        "functional_utility_lcb": utility_lcb,
                        "functional_utility_ema": utility_ema,
                        "sequential_utility_se": sequential_se,
                        "sequential_utility_lcb": sequential_lcb,
                        "sequential_utility_ucb": sequential_ucb,
                        "sequential_batch_count": sequential_batch_count,
                        "sequential_history_count": sequential_history_count,
                        "sequential_active": sequential_active,
                        "functional_utility_score": functional_score,
                        "event_anchor_count": event_anchor_count,
                        "event_utility_mean": event_utility_mean,
                        "event_utility_se": event_utility_se,
                        "event_sequential_mean": event_sequential_mean,
                        "event_sequential_se": event_sequential_se,
                        "event_sequential_lcb": event_sequential_lcb,
                        "event_sequential_ucb": event_sequential_ucb,
                        "event_sequential_batch_count": (
                            event_sequential_batch_count
                        ),
                        "event_sequential_history_count": (
                            event_sequential_history_count
                        ),
                        "event_sequential_active": event_sequential_active,
                        "event_utility_score": event_utility_score,
                        "event_guard_passed": event_guard_passed,
                        "joint_utility_score": joint_utility_score,
                        "alignment_reliability": alignment_reliability,
                        "structural_confidence": structural_confidence,
                        "counterfactual_gate": counterfactual_gate,
                        "phase_residual_enabled": self.phase_residual_enabled,
                        "phase_event_gating": self.phase_event_gating,
                        "phase_parameter_gating": self.phase_parameter_gating,
                        "parameter_direction_norm": parameter_direction_norm,
                        "parameter_reference_norm": parameter_reference_norm,
                        "parameter_evaluation_batches": (
                            parameter_evaluation_batches
                        ),
                        "parameter_evaluation_anchor_tasks": (
                            parameter_evaluation_anchor_tasks
                        ),
                        "parameter_evaluation_task_count": (
                            parameter_evaluation_task_count
                        ),
                        "parameter_local_heldout_task_count": (
                            parameter_local_heldout_task_count
                        ),
                        "parameter_event_evaluation_anchor_tasks": (
                            parameter_event_evaluation_anchor_tasks
                        ),
                        "effective_gate": effective_gate,
                    })

    def semantic_compatibility(self, global_measure, max_batches=1):
        """Return an adaptive global-sharing coefficient in [0, 1]."""
        if global_measure is None:
            return 0.0
        conditional_kind = global_measure.get("kind")
        if (conditional_kind == "task_phase_conditional"
                and not self.phase_joint_update_gating):
            self._apply_functional_phase_gates(global_measure)
        elif conditional_kind == "task_phase_conditional":
            # V17 keeps the server's structural gates intact here. The exact
            # state-only versus joint phase update is tested after each local
            # Adam step, at the parameters where it would actually be applied.
            self.last_phase_gate_diagnostics = []
        if conditional_kind in {"task_conditional", "task_phase_conditional"}:
            conditional_measures = []
            reliability_values = []
            for task_name in self.task_names:
                for state_measure in global_measure.get("tasks", {}).get(
                        task_name, {}).values():
                    if conditional_kind == "task_phase_conditional":
                        conditional_measures.extend(state_measure.values())
                        fallback = state_measure.get(STATE_FALLBACK)
                        fallback_reliability = (
                            float(fallback.get("reliability", 1.0))
                            if fallback is not None else 0.0
                        )
                        if fallback is not None:
                            reliability_values.append(fallback_reliability)
                        for phase_name, measure in state_measure.items():
                            if phase_name == STATE_FALLBACK:
                                continue
                            gate = float(np.clip(
                                measure.get("hierarchical_gate", 1.0),
                                0.0, 1.0,
                            ))
                            reliability_values.append(
                                (1.0 - gate) * fallback_reliability
                                + gate * float(measure.get("reliability", 1.0))
                            )
                    else:
                        conditional_measures.append(state_measure)
                        reliability_values.append(float(
                            state_measure.get("reliability", 1.0)
                        ))
            if any("reliability" in measure for measure in conditional_measures):
                group_coverage = float(global_measure.get("group_coverage", 1.0))
                return float(np.clip(
                    (np.mean(reliability_values) if reliability_values else 0.0)
                    * group_coverage,
                    0.0, 1.0,
                ))
            distances = []
            self.model.eval()
            with torch.no_grad():
                for batch_index, (x, _) in enumerate(
                        self._readonly_training_batches()):
                    task_probabilities = self.model.get_task_simplex(
                        x=x.to(self.device)
                    )
                    for task_index, task_name in enumerate(self.task_names):
                        state_measures = global_measure.get("tasks", {}).get(
                            task_name, {}
                        )
                        location_chunks = []
                        for state_measure in state_measures.values():
                            if conditional_kind == "task_phase_conditional":
                                location_chunks.extend(
                                    measure["locations"]
                                    for measure in state_measure.values()
                                )
                            else:
                                location_chunks.append(state_measure["locations"])
                        if not location_chunks:
                            continue
                        locations = torch.as_tensor(
                            np.concatenate(location_chunks, axis=0),
                            device=self.device, dtype=torch.float32,
                        )
                        distances.append(self._semantic_distances(
                            task_probabilities[:, task_index], locations
                        ).min(1).values)
                    if batch_index + 1 >= max_batches:
                        break
            if not distances:
                return 0.0
            mean_distance = torch.cat(distances).mean().item()
            return float(np.clip(np.exp(-0.5 * mean_distance), 0.0, 1.0))
        if "reliability" in global_measure:
            return float(np.clip(global_measure["reliability"], 0.0, 1.0))
        locations = torch.as_tensor(
            global_measure["locations"], device=self.device, dtype=torch.float32
        )
        distances = []
        self.model.eval()
        with torch.no_grad():
            for batch_index, (x, _) in enumerate(
                    self._readonly_training_batches()):
                probabilities = self.model.get_simplex(x=x.to(self.device))
                distances.append(
                    self._semantic_distances(probabilities, locations).min(1).values
                )
                if batch_index + 1 >= max_batches:
                    break
        if not distances:
            return 0.0
        mean_distance = torch.cat(distances).mean().item()
        return float(np.clip(np.exp(-0.5 * mean_distance), 0.0, 1.0))

    def task_semantic_compatibilities(self, global_measure):
        """Return reliability gates at appliance-task granularity.

        This is intentionally defined only for the task/state transport
        representation.  It exposes the same OT reliabilities that form the
        legacy scalar gate, without inventing a task score from validation or
        test data.  A later training branch may use it to form a directional
        mixture; leaving the branch disabled preserves legacy behaviour.
        """
        if (global_measure is None
                or global_measure.get("kind") != "task_conditional"):
            return {}
        coverage = float(global_measure.get("group_coverage", 1.0))
        result = {}
        for task_name in self.task_names:
            states = global_measure.get("tasks", {}).get(task_name, {})
            reliabilities = [
                float(measure.get("reliability", 1.0))
                for measure in states.values()
                if measure is not None
            ]
            result[task_name] = float(np.clip(
                (np.mean(reliabilities) if reliabilities else 0.0) * coverage,
                0.0, 1.0,
            ))
        return result

    def evaluate(self):
        details = self.evaluate_details()
        return details["macro_f1"]

    def collect_predictions(self, loader=None):
        """Collect deterministic scores once for metrics and saved diagnostics."""
        loader = self.test_loader if loader is None else loader
        if loader is None:
            return {}
        task_names = getattr(loader.dataset, "appliances", None)
        collected = defaultdict(lambda: {
            "targets": [], "positive_scores": [], "default_predictions": [],
            "sample_indices": [],
        })
        self.model.eval()
        offset = 0
        with torch.no_grad():
            for x, _, labels in loader:
                logits = self.model(x.to(self.device))
                batch_size = len(x)
                if logits.ndim == 2:
                    labels = labels.view(-1).cpu()
                    valid = labels.ge(0)
                    name = task_names[0] if task_names else "0"
                    collected[name]["targets"].extend(labels[valid].tolist())
                    collected[name]["default_predictions"].extend(
                        logits.argmax(1).cpu()[valid].tolist()
                    )
                    collected[name]["sample_indices"].extend(
                        (offset + torch.arange(batch_size))[valid].tolist()
                    )
                    if logits.shape[1] == 2:
                        collected[name]["positive_scores"].extend(
                            logits.softmax(1)[:, 1].cpu()[valid].tolist()
                        )
                    offset += batch_size
                    continue
                labels = labels.cpu()
                if labels.ndim == 1:
                    labels = labels.unsqueeze(1)
                probabilities = logits.softmax(2).cpu()
                defaults = logits.argmax(2).cpu()
                for task_index in range(logits.shape[1]):
                    valid = labels[:, task_index].ge(0)
                    if not valid.any():
                        continue
                    name = (task_names[task_index] if task_names
                            else str(task_index))
                    collected[name]["targets"].extend(
                        labels[valid, task_index].tolist()
                    )
                    collected[name]["default_predictions"].extend(
                        defaults[valid, task_index].tolist()
                    )
                    collected[name]["positive_scores"].extend(
                        probabilities[valid, task_index, 1].tolist()
                    )
                    collected[name]["sample_indices"].extend(
                        (offset + torch.arange(batch_size))[valid].tolist()
                    )
                offset += batch_size
        return {
            name: {
                key: np.asarray(values, dtype=(
                    np.float64 if key == "positive_scores" else np.int64
                ))
                for key, values in payload.items()
            }
            for name, payload in collected.items()
        }

    def collect_visible_annotation_predictions(self):
        """Score only the already-visible local annotation stream in order.

        This accessor is reserved for the prospective V2 run validator.  It
        deliberately bypasses the shuffled/augmented training loader: the
        validator needs the original order of the pre-selected contiguous
        blocks, but it must not read hidden labels, calibration windows, or
        evaluation windows.  The returned timeline indices and calendar keys
        make any annotation or month gap explicit to the proposal builder.
        """

        dataset = self.train_loader.dataset
        required = ("raw_window", "_selected_indices", "_visible_labels",
                    "window_metadata", "appliances")
        if any(not hasattr(dataset, name) for name in required):
            raise TypeError(
                "visible annotation prediction requires a fixed query dataset"
            )
        labels = np.asarray(dataset._visible_labels, dtype=np.int64)
        timeline = np.asarray(dataset._selected_indices, dtype=np.int64)
        if labels.ndim != 2 or len(labels) != len(timeline):
            raise ValueError("invalid fixed-query annotation stream")
        if len(timeline) > 1 and np.any(np.diff(timeline) <= 0):
            raise ValueError("annotation timeline must be strictly increasing")
        task_names = tuple(dataset.appliances)
        if labels.shape[1] != len(task_names):
            raise ValueError("annotation labels and appliance names disagree")
        segment_keys = []
        for index in range(len(dataset)):
            metadata = dataset.window_metadata(index)
            segment_keys.append((metadata.get("year"), metadata.get("month")))

        collected = {
            name: {"targets": [], "positive_scores": [],
                   "timeline_indices": [], "segment_keys": []}
            for name in task_names
        }
        was_training = self.model.training
        self.model.eval()
        batch_size = max(1, int(getattr(self.train_loader, "batch_size", 1) or 1))
        with torch.no_grad():
            for left in range(0, len(dataset), batch_size):
                right = min(len(dataset), left + batch_size)
                windows = torch.stack([
                    dataset.raw_window(index) for index in range(left, right)
                ]).to(self.device)
                logits = self.model(windows)
                if logits.ndim != 3 or logits.shape[1] != len(task_names):
                    raise ValueError("V2 run validator requires multi-task binary logits")
                scores = logits.softmax(2)[:, :, 1].cpu().numpy()
                for task_index, name in enumerate(task_names):
                    visible = labels[left:right, task_index] >= 0
                    if not visible.any():
                        continue
                    selected = np.flatnonzero(visible)
                    collected[name]["targets"].extend(
                        labels[left:right, task_index][selected].tolist()
                    )
                    collected[name]["positive_scores"].extend(
                        scores[selected, task_index].tolist()
                    )
                    collected[name]["timeline_indices"].extend(
                        timeline[left:right][selected].tolist()
                    )
                    collected[name]["segment_keys"].extend(
                        segment_keys[left:right][index] for index in selected
                    )
        if was_training:
            self.model.train()
        return {
            name: {
                "targets": np.asarray(payload["targets"], dtype=np.int64),
                "positive_scores": np.asarray(
                    payload["positive_scores"], dtype=np.float64
                ),
                "timeline_indices": np.asarray(
                    payload["timeline_indices"], dtype=np.int64
                ),
                "segment_keys": tuple(payload["segment_keys"]),
            }
            for name, payload in collected.items()
        }

    def evaluate_details(self, thresholds=None, loader=None, predictions=None):
        loader = self.test_loader if loader is None else loader
        if loader is None:
            return {
                "macro_f1": float("nan"), "balanced_accuracy": float("nan"),
                "auroc": float("nan"), "average_precision": float("nan"),
                "per_task_f1": {}, "per_task_balanced_accuracy": {},
                "per_task_auroc": {}, "per_task_average_precision": {},
            }
        predictions = (self.collect_predictions(loader)
                       if predictions is None else predictions)
        thresholds = thresholds or {}
        scores, balanced_scores, auc_scores, ap_scores = {}, {}, {}, {}
        for name, payload in predictions.items():
            task_targets = payload["targets"]
            if not len(task_targets):
                continue
            positive_scores = payload["positive_scores"]
            if len(positive_scores):
                task_metrics = binary_metrics(
                    task_targets, positive_scores,
                    threshold=float(thresholds.get(name, 0.5)),
                )
                scores[name] = task_metrics["macro_f1"]
                if np.isfinite(task_metrics["balanced_accuracy"]):
                    balanced_scores[name] = task_metrics["balanced_accuracy"]
                if np.isfinite(task_metrics["auroc"]):
                    auc_scores[name] = task_metrics["auroc"]
                if np.isfinite(task_metrics["average_precision"]):
                    ap_scores[name] = task_metrics["average_precision"]
            else:
                scores[name] = float(f1_score(
                    task_targets, payload["default_predictions"],
                    average="macro", zero_division=0,
                ))
        aggregate = float(np.mean(list(scores.values()))) if scores else float("nan")
        balanced = (float(np.mean(list(balanced_scores.values())))
                    if balanced_scores else float("nan"))
        auc = float(np.mean(list(auc_scores.values()))) if auc_scores else float("nan")
        average_precision = (float(np.mean(list(ap_scores.values())))
                             if ap_scores else float("nan"))
        return {
            "macro_f1": aggregate,
            "balanced_accuracy": balanced,
            "auroc": auc,
            "average_precision": average_precision,
            "per_task_f1": scores,
            "per_task_balanced_accuracy": balanced_scores,
            "per_task_auroc": auc_scores,
            "per_task_average_precision": ap_scores,
        }
