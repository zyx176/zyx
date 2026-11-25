# FedReST core framework

This folder contains the current research implementation of the FedReST model and its principal client- and server-side mechanisms. It is a code-reading package, not a complete reproduction package for the submitted experiments.

## Contents

- `core/model.py`: convolutional encoder, simplex projections, reconstruction and classification heads.
- `core/client.py`: local self-supervision, prototype construction and function-preserving projection. This current file also contains optional mechanisms developed later; their presence does not establish that they were enabled in the submitted experiments.
- `core/server.py`: Jeffreys cost, log-domain Sinkhorn, partial optimal transport and reliability-gated semantic aggregation.
- `utils/jeffreys_loss.py`: simplex and contrastive learning operations.
- `utils/calibration.py`, `utils/event_metrics.py`: dependencies used by the client implementation.
- `example_core.py`: a small synthetic-data check of model outputs, transport and projection. It does not train or evaluate the research method.

## Install and check

Use Python 3.9 or later and install the packages in `requirements.txt`. Select a PyTorch build appropriate for your system.

```bash
python -m pip install -r requirements.txt
python -B example_core.py
```

The example uses generated tensors only; it contains no household measurements or experiment results. No files are produced by the check.

## Version and reproduction scope

The source files here were copied from the current workspace. Research code continued to evolve after the J7 experiments reported in the manuscript: for example, the current model has a `boundary_head` that is absent from the archived J7 checkpoint. Later optional routing and phase-related branches are also present. Consequently, this folder must not be described as the exact historical training snapshot, nor as sufficient by itself to reproduce the manuscript tables.

Dataset preprocessing, federated experiment orchestration, complete configurations, model checkpoints, trained weights, reference datasets, experiment logs, results and evaluation scripts are not included. Reproduction of a reported result requires a separately verified experiment-specific source version, full configuration, data protocol, dependencies and checkpoints. Before providing code to reviewers, check the journal's reproducibility requirements and any anonymity rules.
