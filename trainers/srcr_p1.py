"""Evaluation-only SRCR P1 adapter for native BiomedCCPL.

The arithmetic remains owned by the independently tested G1 implementation.
This adapter is deliberately not an ``nn.Module`` so enabling it never changes
the native model state_dict, parameters, buffers, optimizer groups, or losses.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
from torch import Tensor

from experiments.srcr_phase_g1_implementation_v1.srcr import (
    DEFAULT_GAMMA,
    FEATURE_DIM,
    NUM_CLASSES,
    SRCRResidual,
    SRCRValidationError,
)


@dataclass(frozen=True)
class SRCRP1Trace:
    native_logits: Tensor
    final_logits: Tensor
    image_features: Tensor
    residual: Tensor
    native_scale: Tensor


class SRCRP1Controller:
    """Parameter-free, frozen-checkpoint inference-time residual controller."""

    def __init__(
        self,
        directions: Tensor,
        *,
        gamma: float = DEFAULT_GAMMA,
        enabled: bool = True,
        condition: str = "A2",
    ) -> None:
        self._residual = SRCRResidual(
            directions=directions, gamma=gamma, enabled=enabled
        ).eval()
        self.condition = str(condition)
        self.last_trace: Optional[SRCRP1Trace] = None

    @property
    def gamma(self) -> float:
        return self._residual.gamma

    @property
    def enabled(self) -> bool:
        return self._residual.enabled

    @property
    def directions(self) -> Tensor:
        return self._residual.directions

    def apply(
        self,
        native_logits: Tensor,
        image_features: Tensor,
        native_scale: Any,
    ) -> Tensor:
        final_logits = self._residual(
            native_logits=native_logits,
            image_features=image_features,
            native_scale=native_scale,
        )
        scale = torch.as_tensor(native_scale).detach().clone()
        self.last_trace = SRCRP1Trace(
            native_logits=native_logits.detach().clone(),
            final_logits=final_logits.detach().clone(),
            image_features=image_features.detach().clone(),
            residual=(final_logits - native_logits).detach().clone(),
            native_scale=scale,
        )
        return final_logits


def validate_p1_controller(controller: Any) -> SRCRP1Controller:
    if not isinstance(controller, SRCRP1Controller):
        raise TypeError("controller must be SRCRP1Controller or None")
    if tuple(controller.directions.shape) != (NUM_CLASSES, FEATURE_DIM):
        raise SRCRValidationError("SRCR P1 directions must have shape [4, 512]")
    return controller


def controller_summary(controller: Optional[SRCRP1Controller]) -> Dict[str, Any]:
    if controller is None:
        return {"enabled": False, "protocol": "P1_EVALUATION_ONLY"}
    return {
        "enabled": controller.enabled,
        "protocol": "P1_EVALUATION_ONLY",
        "condition": controller.condition,
        "gamma": controller.gamma,
        "direction_shape": list(controller.directions.shape),
        "trainable_parameters": 0,
    }
