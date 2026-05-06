"""DNN backbone metadata for the 4 canonical model variants (M1-M4).

The training pipeline (feature extraction + readout fitting) is **not** part
of v4msb_bench v0.1's public API — it lives at ``legacy/scripts/`` and is an
optional retraining path. The registry here is metadata-only: it tells
downstream code (and reviewers) which backbone + layer + frozen weights file
to associate with each model_id.

Re-extraction requires the heavy DL stack (PyTorch + Timm + DINOv3 weights)
and produces an h5 cache loaded by :func:`v4msb_bench.features.load_cached_features`.
v4msb_bench v0.1 ships **predictions** (model_predictions/{m1..m4}_{v4,msb}.npz)
not raw features; the registry is provided for API-completeness and forward
compatibility with retraining workflows.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class BackboneSpec:
    """Metadata describing one model variant's DNN backbone.

    Fields
    ------
    model_id : "M1" | "M2" | "M3" | "M4"
    backbone_name : human-readable backbone label
    target_layer : feature-map layer used as readout substrate
    feature_shape : (channel, height, width) of the per-image feature map
    weights_sha256 : 64-char fingerprint of the backbone-weights file
    readout_kind : "per_bin" | "raised_cosine"
    notes : free-form documentation
    """

    model_id: Literal["M1", "M2", "M3", "M4"]
    backbone_name: str
    target_layer: str
    feature_shape: tuple[int, int, int]
    weights_sha256: str  # 64-char hex; placeholder allowed in v0.1.dev
    readout_kind: Literal["per_bin", "raised_cosine"]
    notes: str = ""
    feature_cache_filename: str = field(default="")


_REGISTRY: dict[str, BackboneSpec] = {
    "M1": BackboneSpec(
        model_id="M1",
        backbone_name="ResNet50 robust ℓ_∞ at eps=2.0",
        target_layer="layer3_b4",
        feature_shape=(1024, 14, 14),
        weights_sha256="[ANONYMIZED-SHA256-WEIGHTS-PLACEHOLDER]" + "0" * 24,
        readout_kind="per_bin",
        notes="Robust adversarially trained ResNet50 (ℓ_∞ eps=2.0) layer3_b4 spatial map.",
        feature_cache_filename="resnet50_linf_eps2.0.h5",
    ),
    "M2": BackboneSpec(
        model_id="M2",
        backbone_name="CORnet-S",
        target_layer="V4_block_t2 / IT_block_t2",
        feature_shape=(512, 14, 14),
        weights_sha256="[ANONYMIZED-SHA256-WEIGHTS-PLACEHOLDER]" + "0" * 24,
        readout_kind="per_bin",
        notes="CORnet-S recurrent CNN; V4 readout uses V4_block_t2, MSB readout uses IT_block_t2.",
        feature_cache_filename="cornet_s.h5",
    ),
    "M3": BackboneSpec(
        model_id="M3",
        backbone_name="DINOv3 ViT-B/16",
        target_layer="block_07_spatial",
        feature_shape=(768, 16, 16),
        weights_sha256="[ANONYMIZED-SHA256-WEIGHTS-PLACEHOLDER]" + "0" * 24,
        readout_kind="per_bin",
        notes="DINOv3 ViT-B/16, block 07 spatial token features (excluding CLS).",
        feature_cache_filename="dinov3_vitb16.h5",
    ),
    "M4": BackboneSpec(
        model_id="M4",
        backbone_name="DINOv3 ViT-B/16 + raised-cosine basis (K_t=10)",
        target_layer="block_07_spatial",
        feature_shape=(768, 16, 16),
        weights_sha256="[ANONYMIZED-SHA256-WEIGHTS-PLACEHOLDER]" + "0" * 24,
        readout_kind="raised_cosine",
        notes=(
            "Same backbone as M3 (DINOv3 b07 spatial); readout is raised-cosine basis "
            "with K_t=10 temporal bases (Pillow 2008 convention)."
        ),
        feature_cache_filename="dinov3_vitb16.h5",
    ),
}


def list_backbones() -> tuple[str, ...]:
    """Return the 4 registered model_ids."""
    return tuple(_REGISTRY)


def get_backbone_spec(model_id: str) -> BackboneSpec:
    """Return the :class:`BackboneSpec` for a model_id.

    Raises
    ------
    ValueError
        If the model_id is not registered.
    """
    if model_id not in _REGISTRY:
        raise ValueError(
            f"Unknown model_id {model_id!r}; registered: {list_backbones()}"
        )
    return _REGISTRY[model_id]
