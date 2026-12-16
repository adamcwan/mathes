"""Resolved paths for 3d_perception project."""

from __future__ import annotations

import os
from pathlib import Path

LAYOUT_STACK = Path(__file__).resolve().parents[1]
PERCEPTION_ROOT = LAYOUT_STACK.parent
ROOT = LAYOUT_STACK
WEIGHTS = Path(os.environ.get("MATHES_WEIGHTS", ROOT.parents[1] / ".runtime/models/weights"))
THIRD_PARTY = Path(os.environ.get("MATHES_VENDOR", WEIGHTS.parent / "third_party"))
OUTPUTS = ROOT / "outputs"
MANIFESTS = PERCEPTION_ROOT / "manifests"

GROUNDING_CKPT = WEIGHTS / "grounding_dino" / "groundingdino_swint_ogc.pth"
BERT_DIR = WEIGHTS / "bert-base-uncased"
# Prefer offline-BERT config (no HuggingFace download at load time).
_LOCAL_GCFG = ROOT / "configs" / "GroundingDINO_SwinT_OGC_local.py"
GROUNDING_CFG = (
    _LOCAL_GCFG
    if _LOCAL_GCFG.is_file()
    else (
        THIRD_PARTY
        / "GroundingDINO"
        / "groundingdino"
        / "config"
        / "GroundingDINO_SwinT_OGC.py"
    )
)
SAM2_CKPT = WEIGHTS / "sam2" / "sam2.1_hiera_tiny.pt"
SAM2_CFG = "configs/sam2.1/sam2.1_hiera_t.yaml"
DAV2_CKPT = WEIGHTS / "depth_anything" / "depth_anything_v2_vits.pth"
MOGE_CKPT = WEIGHTS / "moge" / "model.pt"
