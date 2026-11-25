"""Neural components shared by local self-supervision and federated learning."""

import torch
import torch.nn as nn

from utils.jeffreys_loss import to_probability_simplex


class TinyNILMNet(nn.Module):
    """Compact NILM network with reconstruction and simplex projection heads.

    ``temporal_pool_bins=1`` is the original global-average representation.
    Larger values retain coarse within-window order before the latent
    bottleneck for controlled temporal-representation experiments.
    """

    def __init__(self, input_dim=1, window_size=100, latent_dim=32,
                 simplex_dim=16, num_classes=4, num_tasks=1,
                 temporal_pool_bins=1):
        super().__init__()
        self.input_dim = int(input_dim)
        self.window_size = window_size
        self.latent_dim = latent_dim
        self.simplex_dim = simplex_dim
        self.num_classes = int(num_classes)
        self.num_tasks = int(num_tasks)
        self.temporal_pool_bins = int(temporal_pool_bins)
        if self.temporal_pool_bins < 1:
            raise ValueError("temporal_pool_bins must be positive")
        self.conv = nn.Sequential(
            nn.Conv1d(input_dim, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64), nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool1d(self.temporal_pool_bins)
        self.representation_head = nn.Sequential(
            nn.Linear(64 * self.temporal_pool_bins, 64), nn.ReLU(),
            nn.Linear(64, latent_dim)
        )
        self.simplex_head = nn.Linear(latent_dim, simplex_dim)
        # A window can contain different states for several appliances at the
        # same time.  Conditional OT therefore needs one simplex coordinate per
        # task instead of pulling one shared point toward incompatible targets.
        self.task_simplex_head = nn.Linear(
            latent_dim, self.num_tasks * simplex_dim
        )
        # Decode through the latent bottleneck.  This makes masked
        # reconstruction train the representation used by the simplex head,
        # instead of taking a shortcut directly from shallow convolution maps.
        self.reconstruction_head = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.ReLU(),
            nn.Linear(64, self.input_dim * self.window_size),
        )
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 32), nn.ReLU(),
            nn.Linear(32, self.num_tasks * self.num_classes),
        )
        # Private task heads consume the same task simplex that OT aligns.  The
        # residual formulation retains the flexible latent classifier while
        # making aligned semantics directly relevant to prediction.
        self.task_fc = nn.ModuleList([
            nn.Linear(simplex_dim, self.num_classes)
            for _ in range(self.num_tasks)
        ])
        # Boundary logits are an auxiliary event-supervision interface.  They
        # share the temporal representation with state recognition but never
        # alter the default state-only forward contract.
        self.boundary_head = nn.Linear(latent_dim, self.num_tasks * 2)

        for module in self.modules():
            if isinstance(module, (nn.Conv1d, nn.Linear)):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def encode_sequence(self, x):
        return self.conv(x)

    def get_features(self, x):
        sequence = self.encode_sequence(x)
        return self.representation_head(self.pool(sequence).flatten(1))

    def get_simplex(self, x=None, features=None):
        if features is None:
            if x is None:
                raise ValueError("Either x or features must be supplied")
            features = self.get_features(x)
        return to_probability_simplex(self.simplex_head(features))

    def get_task_simplex(self, x=None, features=None):
        if features is None:
            if x is None:
                raise ValueError("Either x or features must be supplied")
            features = self.get_features(x)
        logits = self.task_simplex_head(features).view(
            -1, self.num_tasks, self.simplex_dim
        )
        return to_probability_simplex(logits)

    def reconstruct(self, masked_x):
        reconstruction = self.reconstruction_head(self.get_features(masked_x))
        return reconstruction.view(
            masked_x.shape[0], self.input_dim, self.window_size
        )

    def classify_features(self, features):
        logits = self.fc(features)
        if self.num_tasks == 1:
            return logits
        return logits.view(-1, self.num_tasks, self.num_classes)

    def boundary_logits(self, x=None, features=None):
        if features is None:
            if x is None:
                raise ValueError("Either x or features must be supplied")
            features = self.get_features(x)
        return self.boundary_head(features).view(-1, self.num_tasks, 2)

    def encoder_named_parameters(self):
        modules = (
            ("conv", self.conv),
            ("representation_head", self.representation_head),
            ("simplex_head", self.simplex_head),
            ("task_simplex_head", self.task_simplex_head),
            ("reconstruction_head", self.reconstruction_head),
        )
        for prefix, module in modules:
            for name, parameter in module.named_parameters():
                yield f"{prefix}.{name}", parameter

    def forward(self, x):
        features = self.get_features(x)
        base_logits = self.classify_features(features)
        task_probabilities = self.get_task_simplex(features=features)
        task_logits = torch.stack([
            head(task_probabilities[:, task_index])
            for task_index, head in enumerate(self.task_fc)
        ], dim=1)
        if self.num_tasks == 1:
            return base_logits + task_logits[:, 0]
        return base_logits + task_logits
