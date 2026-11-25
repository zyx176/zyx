"""Jeffreys geometry utilities for probability-simplex representations."""

import torch
import torch.nn.functional as F


def to_probability_simplex(logits, eps=1e-8):
    """Map unconstrained features to the interior of the probability simplex."""
    probabilities = F.softmax(logits, dim=-1)
    probabilities = probabilities.clamp_min(eps)
    return probabilities / probabilities.sum(dim=-1, keepdim=True)


def pairwise_jeffreys(p, q, eps=1e-8):
    """Return every symmetric KL (Jeffreys) distance between rows of ``p``/``q``."""
    p = p.clamp_min(eps)
    q = q.clamp_min(eps)
    p = p / p.sum(dim=-1, keepdim=True)
    q = q / q.sum(dim=-1, keepdim=True)
    log_p, log_q = p.log(), q.log()
    p_entropy = (p * log_p).sum(dim=1, keepdim=True)
    q_entropy = (q * log_q).sum(dim=1, keepdim=True).transpose(0, 1)
    kl_pq = p_entropy - p @ log_q.transpose(0, 1)
    kl_qp = q_entropy - log_p @ q.transpose(0, 1)
    return (kl_pq + kl_qp).clamp_min(0.0)


def pairwise_squared_euclidean(p, q):
    """Squared Euclidean control metric on the same simplex coordinates."""
    if p.ndim != 2 or q.ndim != 2 or p.shape[1] != q.shape[1]:
        raise ValueError("Simplex inputs must have compatible [batch, dim] shapes")
    return torch.cdist(p, q, p=2).square()


def pairwise_simplex_distance(p, q, distance="jeffreys", eps=1e-8):
    """Dispatch the geometry while keeping the probability representation fixed."""
    if distance == "jeffreys":
        return pairwise_jeffreys(p, q, eps=eps)
    if distance == "euclidean":
        return pairwise_squared_euclidean(p, q)
    raise ValueError("distance must be 'jeffreys' or 'euclidean'")


def contrastive_loss_simplex(
        p_i, p_j, temperature=0.5, distance="jeffreys", eps=1e-8):
    """NT-Xent on simplex representations under a selectable geometry."""
    if p_i.shape != p_j.shape:
        raise ValueError("The two augmented views must have the same shape")
    if p_i.ndim != 2:
        raise ValueError("Simplex representations must have shape [batch, dim]")
    if p_i.size(0) < 2:
        return pairwise_simplex_distance(
            p_i, p_j, distance=distance, eps=eps
        ).diagonal().mean()

    representations = torch.cat((p_i, p_j), dim=0)
    distances = pairwise_simplex_distance(
        representations, representations, distance=distance, eps=eps
    )
    logits = -distances / max(float(temperature), eps)
    n = p_i.size(0)
    logits.fill_diagonal_(torch.finfo(logits.dtype).min)
    targets = (torch.arange(2 * n, device=logits.device) + n) % (2 * n)
    return F.cross_entropy(logits, targets)


def contrastive_loss_jeffreys(p_i, p_j, temperature=0.5, eps=1e-8):
    """NT-Xent where similarity is negative Jeffreys divergence."""
    return contrastive_loss_simplex(
        p_i, p_j, temperature=temperature, distance="jeffreys", eps=eps
    )


def state_aware_contrastive_loss_simplex(
        p_i, p_j, labels, temperature=0.5, distance="jeffreys", eps=1e-8):
    """Multi-positive contrastive loss with a selectable simplex distance."""
    if p_i.shape != p_j.shape:
        raise ValueError("The two augmented views must have the same shape")
    if p_i.ndim != 2:
        raise ValueError("Simplex representations must have shape [batch, dim]")
    n = p_i.size(0)
    if labels is None or n < 2:
        return contrastive_loss_simplex(
            p_i, p_j, temperature, distance=distance, eps=eps
        )
    if labels.ndim == 1:
        labels = labels.unsqueeze(1)
    if labels.shape[0] != n:
        raise ValueError("labels and representations need the same batch size")

    repeated_labels = torch.cat((labels, labels), dim=0)
    representations = torch.cat((p_i, p_j), dim=0)
    distances = pairwise_simplex_distance(
        representations, representations, distance=distance, eps=eps
    )
    logits = -distances / max(float(temperature), eps)
    count = 2 * n
    identity = torch.eye(count, dtype=torch.bool, device=logits.device)
    logits = logits.masked_fill(identity, torch.finfo(logits.dtype).min)

    left = repeated_labels[:, None, :]
    right = repeated_labels[None, :, :]
    overlap = left.ge(0) & right.ge(0)
    has_overlap = overlap.any(dim=-1)
    disagreement = (overlap & left.ne(right)).any(dim=-1)
    agreement = (overlap & left.eq(right)).any(dim=-1)
    compatible = has_overlap & agreement & ~disagreement
    known_anchor = repeated_labels.ge(0).any(dim=-1)

    pair_index = (torch.arange(count, device=logits.device) + n) % count
    paired = torch.zeros_like(identity)
    paired[torch.arange(count, device=logits.device), pair_index] = True
    positives = (compatible | paired) & ~identity
    candidates = torch.where(
        known_anchor[:, None], has_overlap | paired, ~identity
    ) & ~identity
    candidates |= positives

    positive_logits = logits.masked_fill(~positives, torch.finfo(logits.dtype).min)
    candidate_logits = logits.masked_fill(~candidates, torch.finfo(logits.dtype).min)
    return -(
        torch.logsumexp(positive_logits, dim=1)
        - torch.logsumexp(candidate_logits, dim=1)
    ).mean()


def state_aware_contrastive_loss_jeffreys(
        p_i, p_j, labels, temperature=0.5, eps=1e-8):
    """Jeffreys multi-positive contrastive loss with partial task labels.

    The paired augmentation is always a positive.  For an anchor with visible
    task labels, another sample is an additional positive only when the two
    samples agree on at least one jointly visible task and disagree on none.
    A jointly visible opposite state is a valid negative.  Pairs with no
    overlapping semantic evidence are omitted from a labelled anchor's
    denominator instead of being false negatives.  Fully unlabelled anchors
    retain the ordinary instance-level NT-Xent candidates.
    """
    return state_aware_contrastive_loss_simplex(
        p_i, p_j, labels, temperature=temperature,
        distance="jeffreys", eps=eps,
    )
