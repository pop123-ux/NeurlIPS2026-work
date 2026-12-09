"""Independent PyTorch *research reconstruction* of paper 2605.01217.

This is NOT the authors' TensorFlow implementation, nor an official checkpoint,
cryptographic scheme, or validated face-protection product. Architecture details
missing from the paper are explicitly design choices of this implementation.
Paper correspondence: Eq.(1)-(2) KMB, Eq.(3)-(5) ARAT, Eq.(6)-(7) ARR.
"""
from __future__ import annotations

from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F

KEY_BITS = 256
NONCE_BITS = 64


class FiLMResBlock(nn.Module):
    """Independent ResNet-style implementation of paper's channel affine KMB."""

    def __init__(self, channels: int, cond_dim: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.affine = nn.Linear(cond_dim, channels * 2)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.conv1(x))
        gamma, beta = self.affine(cond).chunk(2, dim=-1)
        h = h * (1 + gamma[..., None, None]) + beta[..., None, None]
        return F.silu(x + self.conv2(h))


class KeyedImageNetwork(nn.Module):
    """KMB or ARR; use_image_skip=True to generate a residual perturbation."""

    def __init__(self, in_cond: int = KEY_BITS + NONCE_BITS,
                 channels: int = 32, depth: int = 3):
        super().__init__()
        self.condition = nn.Sequential(nn.Linear(in_cond, 128), nn.SiLU(),
                                       nn.Linear(128, 128), nn.SiLU())
        self.entry = nn.Conv2d(3, channels, 3, padding=1)
        self.blocks = nn.ModuleList([FiLMResBlock(channels, 128) for _ in range(depth)])
        self.exit = nn.Conv2d(channels, 3, 3, padding=1)
        nn.init.normal_(self.exit.weight, std=1e-3)
        nn.init.zeros_(self.exit.bias)

    def forward(self, image: torch.Tensor, key: torch.Tensor,
                nonce: torch.Tensor) -> torch.Tensor:
        if key.shape != (image.shape[0], KEY_BITS):
            raise ValueError(f'key must have shape (batch,{KEY_BITS})')
        if nonce.shape != (image.shape[0], NONCE_BITS):
            raise ValueError(f'nonce must have shape (batch,{NONCE_BITS})')
        condition = self.condition(torch.cat((key, nonce), dim=-1))
        h = F.silu(self.entry(image))
        for block in self.blocks:
            h = block(h, condition)
        return torch.tanh(self.exit(h))


class Protector(nn.Module):
    def __init__(self, alpha: float = 0.05, channels: int = 32, depth: int = 3):
        super().__init__()
        if not (0 < alpha <= 0.2):
            raise ValueError('alpha must be in (0,0.2]')
        self.alpha = alpha
        self.network = KeyedImageNetwork(channels=channels, depth=depth)

    def forward(self, image: torch.Tensor, key: torch.Tensor,
                nonce: torch.Tensor) -> torch.Tensor:
        # Bounded forward image. Not a formal l_infinity or cryptographic bound.
        return (image + self.alpha * self.network(image, key, nonce)).clamp(-1, 1)


class AuthorizedRecovery(nn.Module):
    def __init__(self, channels: int = 32, depth: int = 3):
        super().__init__()
        self.network = KeyedImageNetwork(channels=channels, depth=depth)

    def forward(self, protected: torch.Tensor, key: torch.Tensor,
                nonce: torch.Tensor) -> torch.Tensor:
        return (protected + self.network(protected, key, nonce)).clamp(-1, 1)


class NonceDecoder(nn.Module):
    def __init__(self, channels: int = 32):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, channels, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(channels, channels, 3, padding=1), nn.SiLU(),
                                 nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                 nn.Linear(channels, NONCE_BITS))

    def forward(self, protected: torch.Tensor) -> torch.Tensor:
        return self.net(protected)  # logits; BCE is an independent choice vs paper MSE


class SurrogateRestorer(nn.Module):
    """Small restoration adversary; NOT the paper's BINN/i-RevNet network."""
    def __init__(self, channels: int = 32):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, channels, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(channels, channels, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(channels, 3, 3, padding=1))

    def forward(self, protected: torch.Tensor) -> torch.Tensor:
        return (protected + self.net(protected)).clamp(-1, 1)


@dataclass(frozen=True)
class Weights:
    rec: float = 10.0   # Appendix B
    identity: float = 5.0
    reverse: float = 1.0
    nonce: float = 1.0  # paper does not disclose lambda_MSE; independent choice
    reverse_l2: float = 1.0  # paper does not disclose lambda_l2; independent choice


def inverse_loss(x: torch.Tensor, reconstructed: torch.Tensor,
                 reverse_l2: float = 1.0) -> torch.Tensor:
    return F.l1_loss(reconstructed, x) + reverse_l2 * F.mse_loss(reconstructed, x)


def identity_similarity(encoder: nn.Module, x: torch.Tensor,
                        protected: torch.Tensor) -> torch.Tensor:
    """Minimizing mean cosine similarity is a surrogate, not exact author loss."""
    with torch.no_grad():
        original = F.normalize(encoder(x).flatten(1), dim=-1)
    protected_embedding = F.normalize(encoder(protected).flatten(1), dim=-1)
    return F.cosine_similarity(protected_embedding, original, dim=-1).mean()


def arat_train_step(x: torch.Tensor, key: torch.Tensor, nonce: torch.Tensor,
                    protector: Protector, recover: AuthorizedRecovery,
                    decoder: NonceDecoder, adversary: SurrogateRestorer,
                    frozen_encoder: nn.Module, opt_defender: torch.optim.Optimizer,
                    opt_adversary: torch.optim.Optimizer, weights: Weights = Weights(),
                    enable_arat: bool = True) -> dict:
    """Alternate A-minimization and (G,R,D)-minimization with negative A loss.

    `frozen_encoder` MUST be genuine, pretrained and identified in the protocol.
    Caller must not report a run with a random encoder as paper evidence.
    """
    if x.ndim != 4 or x.shape[1] != 3 or x.shape[2:] != (112, 112):
        raise ValueError('Expected normalized 3x112x112 images')
    if x.min().item() < -1.001 or x.max().item() > 1.001:
        raise ValueError('Expected [-1,1] normalized images')
    frozen_encoder.eval()
    for p in frozen_encoder.parameters():
        p.requires_grad_(False)

    # Train restoration adversary A on a detached protected image.
    for p in adversary.parameters():
        p.requires_grad_(True)
    adversary.train()
    opt_adversary.zero_grad(set_to_none=True)
    with torch.no_grad():
        z_detached = protector(x, key, nonce)
    attack_loss = inverse_loss(x, adversary(z_detached), weights.reverse_l2)
    if enable_arat:
        attack_loss.backward()
        opt_adversary.step()

    # Freeze A's parameters but allow gradients through its input to reach G.
    for p in adversary.parameters():
        p.requires_grad_(False)
    opt_defender.zero_grad(set_to_none=True)
    z = protector(x, key, nonce)
    restored = recover(z, key, nonce)
    l_rec = F.l1_loss(restored, x)
    l_id = identity_similarity(frozen_encoder, x, z)
    l_nonce = F.mse_loss(torch.sigmoid(decoder(z)), nonce)
    l_reverse = inverse_loss(x, adversary(z), weights.reverse_l2)
    total = weights.rec * l_rec + weights.identity * l_id + weights.nonce * l_nonce
    if enable_arat:
        total = total - weights.reverse * l_reverse
    total.backward()
    opt_defender.step()
    return {k:float(v.detach().cpu()) for k,v in {
        'A_inverse_loss':attack_loss,'G_total':total,'authorized_l1':l_rec,
        'identity_cosine_surrogate':l_id,'nonce_mse':l_nonce,
        'inverse_loss_after_A_update':l_reverse}.items()}


def model_set(alpha: float = 0.05, channels: int = 32, depth: int = 3):
    return (Protector(alpha,channels,depth), AuthorizedRecovery(channels,depth),
            NonceDecoder(channels), SurrogateRestorer(channels))