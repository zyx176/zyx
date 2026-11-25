"""Synthetic smoke check of the current FedReST framework components."""
import numpy as np
import torch

from core.client import TaskFisherSubspace
from core.model import TinyNILMNet
from core.server import jeffreys_cost, partial_transport, sinkhorn_transport


def main():
    torch.manual_seed(42)
    model = TinyNILMNet(window_size=100, num_tasks=4, num_classes=2)
    inputs = torch.randn(8, 1, 100)
    logits = model(inputs)
    probabilities = model.get_task_simplex(x=inputs)
    reconstruction = model.reconstruct(inputs)
    assert logits.shape == (8, 4, 2)
    assert probabilities.shape == (8, 4, 16)
    assert reconstruction.shape == (8, 1, 100)
    assert torch.allclose(probabilities.sum(-1), torch.ones(8, 4), atol=1e-6)

    points = probabilities.detach().numpy()
    first, second = points[:2, 0], points[2:5, 0]
    cost = jeffreys_cost(first, second)
    a, b = np.array([0.5, 0.5]), np.array([0.3, 0.3, 0.4])
    balanced = sinkhorn_transport(a, b, cost)
    partial = partial_transport(a, b, cost, max_cost=0.5)
    assert np.isfinite(balanced).all() and np.isfinite(partial).all()
    assert np.all(partial.sum(1) <= a + 1e-7)
    assert np.all(partial.sum(0) <= b + 1e-7)

    anchors = torch.tensor([[i % 2] * 4 for i in range(8)])
    parameters = [(n, p) for n, p in model.named_parameters()
                  if not n.startswith(('fc.', 'task_fc.'))]
    guard = TaskFisherSubspace(energy=0.95, max_rank=16)
    guard.update(model, inputs, anchors, parameters)
    if guard.basis is None:
        raise AssertionError('Anchor subspace was not constructed')
    update = {n: torch.randn_like(p) for n, p in parameters}
    filtered = guard.project(update, strength=1.0)
    vector = torch.cat([filtered[n].reshape(-1) for n, _ in parameters])
    assert torch.isfinite(vector).all()
    assert torch.linalg.vector_norm(guard.basis.T @ vector) < 1e-4 * (torch.linalg.vector_norm(vector) + 1)
    print('Synthetic model, transport and FPR checks passed.')


if __name__ == '__main__':
    main()
