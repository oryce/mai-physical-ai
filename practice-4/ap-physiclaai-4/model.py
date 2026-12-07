"""BC-модель (CNN + MLP) и RL-политика (MLP) для PandaPickCube."""

import torch
import torch.nn as nn
import timm


class BCPolicy(nn.Module):
    """BC-политика с визуальной и суставной ветками."""

    def __init__(
        self,
        action_dim: int = 8,
        encoder_name: str = "resnet18",
        proprio_dim: int = 16,
        use_image: bool = True,
        use_proprio: bool = False,
        proprio_mean=None,
        proprio_std=None,
        proprio_encoder_type: str = "mlp",
        pretrained: bool = False,
    ):
        super().__init__()
        if not use_image and not use_proprio:
            raise ValueError("Нужно включить хотя бы одну модальность.")
        if proprio_encoder_type not in {"mlp", "identity"}:
            raise ValueError("proprio_encoder_type должен быть mlp или identity.")
        self.use_image = use_image
        self.use_proprio = use_proprio
        self.proprio_encoder_type = proprio_encoder_type
        feature_dim = 0
        if use_image:
            self.encoder = timm.create_model(
                encoder_name, pretrained=pretrained, num_classes=0
            )
            feature_dim += self.encoder.num_features
        if use_proprio:
            self.register_buffer("proprio_mean", torch.zeros(proprio_dim) if proprio_mean is None else proprio_mean)
            self.register_buffer("proprio_std", torch.ones(proprio_dim) if proprio_std is None else proprio_std)
            if proprio_encoder_type == "mlp":
                self.proprio_encoder = nn.Sequential(
                    nn.Linear(proprio_dim, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(),
                )
                feature_dim += 64
            else:
                self.proprio_encoder = nn.Identity()
                feature_dim += proprio_dim
        self.decoder = nn.Sequential(
            nn.Linear(feature_dim, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, action_dim), nn.Tanh(),
        )

    def forward(self, obs=None, proprio=None) -> torch.Tensor:
        features = []
        if self.use_image:
            if obs is None or obs.ndim != 4 or obs.shape[1] != 3:
                raise ValueError("Ожидается RGB-изображение формы (B, 3, H, W).")
            features.append(self.encoder(obs))
        if self.use_proprio:
            if proprio is None or proprio.ndim != 2 or proprio.shape[1:] != self.proprio_mean.shape:
                raise ValueError(f"Ожидается proprio формы (B, {self.proprio_mean.numel()}).")
            normalized = (proprio - self.proprio_mean) / (self.proprio_std + 1e-6)
            features.append(self.proprio_encoder(normalized))
        return self.decoder(torch.cat(features, dim=-1))


class RLPolicy(nn.Module):
    """MLP-политика для privileged state → action."""

    def __init__(self, state_dim: int = 29, action_dim: int = 8,
                 hidden_dims: tuple = (512, 256, 128)):
        super().__init__()
        layers = []
        in_dim = state_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(in_dim, h), nn.ELU()])
            in_dim = h
        layers.append(nn.Linear(in_dim, action_dim))
        layers.append(nn.Tanh())
        self.net = nn.Sequential(*layers)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)
