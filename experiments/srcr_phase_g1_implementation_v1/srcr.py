"""Isolated SRCR arithmetic for Phase G1 synthetic verification.

This module intentionally has no dataset, checkpoint, tokenizer, or trainer imports.
It is not wired into BiomedCCPL. Real-bank integration remains separately gated.
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn


FEATURE_DIM = 512
NUM_CLASSES = 4
CONCEPTS_PER_BANK = 8
DEFAULT_GAMMA = 0.05
DEFAULT_EPS = 1e-6
UNIT_ATOL = 1e-5
CLASS_ORDER = (
    "glioma tumor",
    "meningioma tumor",
    "pituitary tumor",
    "normal brain",
)
ENCODER_IDENTITY = {
    "model_id": "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
    "model_revision": "9f341de24bfb00180f1b847274256e9b65a3a32e",
    "weights_sha256": "52cc993c5c5ff962bd0c60931874bc001e7e9b41666a385530f4a036294576be",
}


class SRCRValidationError(ValueError):
    """A shape, identity, ordering, finiteness, or normalization failure."""


class SRCRDegenerateError(SRCRValidationError):
    """A shared centroid or class-relative direction is too small to normalize."""


@dataclass(frozen=True)
class DirectionConstruction:
    shared_centroid: Tensor
    class_centroids: Tensor
    centered_centroids: Tensor
    projected_centroids: Tensor
    directions: Tensor
    with_m0_projection: bool
    shared_mean_norm: float
    class_mean_norms: Tuple[float, ...]
    relative_norms: Tuple[float, ...]


def _require_tensor(name: str, value: Tensor, shape: Tuple[int, ...]) -> None:
    if not torch.is_tensor(value):
        raise SRCRValidationError("{} must be a tensor".format(name))
    if tuple(value.shape) != shape:
        raise SRCRValidationError(
            "{} must have shape {}, got {}".format(name, shape, tuple(value.shape))
        )
    if not torch.is_floating_point(value):
        raise SRCRValidationError("{} must be floating point".format(name))
    if not torch.isfinite(value).all():
        raise SRCRValidationError("{} contains NaN or Inf".format(name))


def _require_unit_rows(name: str, value: Tensor, atol: float = UNIT_ATOL) -> None:
    norms = value.float().norm(dim=-1)
    if not torch.allclose(norms, torch.ones_like(norms), atol=atol, rtol=atol):
        raise SRCRValidationError(
            "{} rows must be unit normalized; norms={}".format(
                name, norms.detach().cpu().tolist()
            )
        )


def _normalize_checked(name: str, value: Tensor, eps: float) -> Tuple[Tensor, Tensor]:
    norms = value.norm(dim=-1, keepdim=True)
    if not torch.isfinite(norms).all():
        raise SRCRDegenerateError("{} norm is nonfinite".format(name))
    bad = norms.squeeze(-1) <= eps
    if bad.any():
        indices = bad.nonzero(as_tuple=False).flatten().cpu().tolist()
        raise SRCRDegenerateError(
            "{} has norm <= {} at indices {}".format(name, eps, indices)
        )
    return value / norms, norms.squeeze(-1)


def construct_directions(
    shared_embeddings: Tensor,
    class_embeddings: Tensor,
    *,
    with_m0_projection: bool = True,
    eps: float = DEFAULT_EPS,
) -> DirectionConstruction:
    """Construct SRCR directions in the frozen Phase-F operation order.

    Inputs must already be row-normalized frozen text embeddings:
    shared_embeddings [8, 512], class_embeddings [4, 8, 512].
    """
    if not math.isfinite(eps) or eps <= 0:
        raise SRCRValidationError("eps must be finite and positive")
    _require_tensor("shared_embeddings", shared_embeddings, (CONCEPTS_PER_BANK, FEATURE_DIM))
    _require_tensor(
        "class_embeddings",
        class_embeddings,
        (NUM_CLASSES, CONCEPTS_PER_BANK, FEATURE_DIM),
    )
    _require_unit_rows("shared_embeddings", shared_embeddings)
    _require_unit_rows("class_embeddings", class_embeddings)

    shared = shared_embeddings.detach().to(dtype=torch.float32).clone()
    classes = class_embeddings.detach().to(dtype=torch.float32).clone()

    shared_mean = shared.mean(dim=0, keepdim=True)
    u0, shared_norm = _normalize_checked("M0 shared mean", shared_mean, eps)
    u0 = u0.squeeze(0)

    class_means = classes.mean(dim=1)
    class_centroids, class_norms = _normalize_checked("Mc class means", class_means, eps)

    centered = class_centroids - class_centroids.mean(dim=0, keepdim=True)
    if with_m0_projection:
        coefficients = centered @ u0
        projected = centered - coefficients.unsqueeze(-1) * u0.unsqueeze(0)
    else:
        projected = centered.clone()

    directions, relative_norms = _normalize_checked(
        "class-relative directions", projected, eps
    )
    _require_unit_rows("directions", directions)
    if not torch.isfinite(directions).all():
        raise SRCRValidationError("directions contain NaN or Inf")

    return DirectionConstruction(
        shared_centroid=u0.contiguous(),
        class_centroids=class_centroids.contiguous(),
        centered_centroids=centered.contiguous(),
        projected_centroids=projected.contiguous(),
        directions=directions.contiguous(),
        with_m0_projection=bool(with_m0_projection),
        shared_mean_norm=float(shared_norm.item()),
        class_mean_norms=tuple(float(x) for x in class_norms.cpu().tolist()),
        relative_norms=tuple(float(x) for x in relative_norms.cpu().tolist()),
    )


def validate_permutation(permutation: Sequence[int]) -> Tuple[int, ...]:
    result = tuple(int(x) for x in permutation)
    if len(result) != NUM_CLASSES or sorted(result) != list(range(NUM_CLASSES)):
        raise SRCRValidationError("permutation must be a bijection over class IDs 0..3")
    return result


def permute_class_embeddings(class_embeddings: Tensor, permutation: Sequence[int]) -> Tensor:
    """Bind output row c to source class permutation[c] without other changes."""
    _require_tensor(
        "class_embeddings",
        class_embeddings,
        (NUM_CLASSES, CONCEPTS_PER_BANK, FEATURE_DIM),
    )
    p = validate_permutation(permutation)
    index = torch.tensor(p, dtype=torch.long, device=class_embeddings.device)
    return class_embeddings.index_select(0, index).clone()


def constant_visual_reference(support_features: Tensor, eps: float = DEFAULT_EPS) -> Tensor:
    """Create an unlabeled support-only constant visual reference."""
    if not torch.is_tensor(support_features) or support_features.dim() != 2:
        raise SRCRValidationError("support_features must have shape [N, 512]")
    if support_features.shape[0] < 1 or support_features.shape[1] != FEATURE_DIM:
        raise SRCRValidationError("support_features must have shape [N>=1, 512]")
    if not torch.is_floating_point(support_features) or not torch.isfinite(support_features).all():
        raise SRCRValidationError("support_features must be finite floating point")
    _require_unit_rows("support_features", support_features)
    mean = support_features.detach().float().mean(dim=0, keepdim=True)
    reference, _ = _normalize_checked("support feature mean", mean, eps)
    return reference.squeeze(0).contiguous()


def diagnostic_row_shuffle(image_features: Tensor, permutation: Sequence[int]) -> Tensor:
    """Non-deployable diagnostic: reassign saved image rows by a fixed permutation."""
    if not torch.is_tensor(image_features) or image_features.dim() != 2:
        raise SRCRValidationError("image_features must be a rank-2 tensor")
    p = tuple(int(x) for x in permutation)
    if len(p) != image_features.shape[0] or sorted(p) != list(range(len(p))):
        raise SRCRValidationError("row permutation must be a bijection over the batch")
    index = torch.tensor(p, dtype=torch.long, device=image_features.device)
    return image_features.index_select(0, index).clone()


def validate_bank_metadata(
    metadata: Mapping[str, Any],
    *,
    expected_encoder: Mapping[str, str] = ENCODER_IDENTITY,
) -> None:
    """Validate identity fields required before a future real cache can be used."""
    expected = {
        "dataset": "BTMRI",
        "class_order": list(CLASS_ORDER),
        "concepts_per_bank": CONCEPTS_PER_BANK,
        "feature_dim": FEATURE_DIM,
        "rows_l2_normalized": True,
        "encoding_mode": "eval_no_grad",
        "dtype": "float32",
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise SRCRValidationError(
                "bank metadata mismatch for {}: expected {!r}, got {!r}".format(
                    key, value, metadata.get(key)
                )
            )
    if metadata.get("encoder") != dict(expected_encoder):
        raise SRCRValidationError("bank encoder identity mismatch")
    content_hash = metadata.get("texts_sha256")
    if not isinstance(content_hash, str) or len(content_hash) != 64:
        raise SRCRValidationError("bank texts_sha256 must be a 64-character digest")


class SRCRResidual(nn.Module):
    """Parameter-free SRCR logit residual.

    native_scale is exp(model.logit_scale), a positive scalar. It is not the
    stored log parameter and is not sample-dependent.
    """

    def __init__(
        self,
        directions: Optional[Tensor] = None,
        *,
        gamma: float = DEFAULT_GAMMA,
        enabled: bool = False,
    ) -> None:
        super().__init__()
        if not math.isfinite(gamma) or gamma < 0:
            raise SRCRValidationError("gamma must be finite and nonnegative")
        if directions is None:
            fixed = torch.empty(0, FEATURE_DIM, dtype=torch.float32)
        else:
            _require_tensor("directions", directions, (NUM_CLASSES, FEATURE_DIM))
            _require_unit_rows("directions", directions)
            fixed = directions.detach().to(dtype=torch.float32).clone().contiguous()
        self.register_buffer("directions", fixed, persistent=True)
        self.gamma = float(gamma)
        self.enabled = bool(enabled)

    def _validate_active_inputs(
        self,
        native_logits: Tensor,
        image_features: Tensor,
        native_scale: Any,
    ) -> Tensor:
        if tuple(self.directions.shape) != (NUM_CLASSES, FEATURE_DIM):
            raise SRCRValidationError("active SRCR requires [4, 512] directions")
        _require_unit_rows("directions", self.directions)
        if not torch.is_tensor(native_logits) or native_logits.dim() != 2:
            raise SRCRValidationError("native_logits must have shape [B, 4]")
        if native_logits.shape[1] != NUM_CLASSES or not torch.is_floating_point(native_logits):
            raise SRCRValidationError("native_logits must be floating [B, 4]")
        if not torch.isfinite(native_logits).all():
            raise SRCRValidationError("native_logits contain NaN or Inf")
        if not torch.is_tensor(image_features) or image_features.dim() != 2:
            raise SRCRValidationError("image_features must have shape [B, 512]")
        if tuple(image_features.shape) != (native_logits.shape[0], FEATURE_DIM):
            raise SRCRValidationError("image/native batch or feature dimension mismatch")
        if not torch.is_floating_point(image_features) or not torch.isfinite(image_features).all():
            raise SRCRValidationError("image_features must be finite floating point")
        _require_unit_rows("image_features", image_features, atol=1e-4)
        scale = torch.as_tensor(native_scale, dtype=torch.float32, device=image_features.device)
        if scale.numel() != 1 or not torch.isfinite(scale).all() or float(scale.item()) <= 0:
            raise SRCRValidationError("native_scale must be one finite positive scalar")
        return scale.reshape(())

    def residual_components(
        self,
        image_features: Tensor,
        native_scale: Any,
        *,
        batch_size: Optional[int] = None,
    ) -> Dict[str, Tensor]:
        """Return float32 scores and residual for an active module."""
        if not self.enabled or self.gamma == 0.0:
            raise SRCRValidationError("residual_components requires active nonzero SRCR")
        if batch_size is None:
            batch_size = int(image_features.shape[0])
        dummy = torch.zeros(
            batch_size,
            NUM_CLASSES,
            dtype=torch.float32,
            device=image_features.device,
        )
        scale = self._validate_active_inputs(dummy, image_features, native_scale)
        with torch.no_grad():
            visual = image_features.detach().to(dtype=torch.float32)
            directions = self.directions.detach().to(
                device=image_features.device, dtype=torch.float32
            )
            scores = visual @ directions.transpose(0, 1)
            centered_scores = scores - scores.mean(dim=1, keepdim=True)
            residual = self.gamma * scale.detach() * centered_scores
        if not torch.isfinite(residual).all():
            raise SRCRValidationError("computed residual contains NaN or Inf")
        return {
            "scores": scores,
            "centered_scores": centered_scores,
            "residual_float32": residual,
            "native_scale_float32": scale.detach().clone(),
        }

    def forward(
        self,
        native_logits: Tensor,
        image_features: Optional[Tensor] = None,
        native_scale: Any = None,
    ) -> Tensor:
        # Identity branch precedes casts, validation, allocation, or arithmetic.
        if not self.enabled or self.gamma == 0.0:
            return native_logits
        if image_features is None:
            raise SRCRValidationError("active SRCR requires image_features")
        scale = self._validate_active_inputs(native_logits, image_features, native_scale)
        components = self.residual_components(
            image_features, scale, batch_size=int(native_logits.shape[0])
        )
        residual = components["residual_float32"].to(
            device=native_logits.device, dtype=native_logits.dtype
        )
        return native_logits + residual


def apply_conditions(
    native_logits: Tensor,
    image_features: Tensor,
    native_scale: Any,
    conditions: Mapping[str, SRCRResidual],
    *,
    visual_overrides: Optional[Mapping[str, Tensor]] = None,
) -> Dict[str, Tensor]:
    """Apply multiple fixed conditions to shared native outputs/features."""
    overrides = {} if visual_overrides is None else dict(visual_overrides)
    outputs: Dict[str, Tensor] = {}
    for name, module in conditions.items():
        visual = overrides.get(name, image_features)
        if visual.dim() == 1:
            if visual.shape[0] != FEATURE_DIM:
                raise SRCRValidationError("visual override must have 512 features")
            visual = visual.unsqueeze(0).expand(native_logits.shape[0], -1)
        outputs[name] = module(native_logits, visual, native_scale)
    return outputs

