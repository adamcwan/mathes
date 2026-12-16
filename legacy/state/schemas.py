"""Shared schema constants and enums."""

from __future__ import annotations

from enum import Enum
from typing import Literal

SCHEMA_VERSION = "1.0.0"
COORDINATE_FRAME = "BLENDER_Z_UP"
LENGTH_UNIT = "METERS"
TRANSFORM_EPS = 1e-5
COLOR_EPS = 1e-4
PHYSICS_EPS = 1e-5

AssetStatus = Literal[
    "planned", "generating", "imported", "present", "failed", "archived"
]
SourceStrategy = Literal[
    "procedural", "generation", "hybrid", "3d_gen", "import", "unknown"
]
ValidationStatus = Literal["unknown", "pass", "fail", "skip"]
RunPhase = Literal["initializing", "running", "finished", "failed", "cancelled"]
LedgerStatus = Literal["success", "error", "timeout", "cancelled", "undone"]
CheckStatus = Literal["PASS", "FAIL", "SKIP"]
OverallValidation = Literal["PASS", "FAIL", "SKIP", "PARTIAL"]


class IssueStatus(str, Enum):
    OPEN = "open"
    RESOLVED = "resolved"
    WONTFIX = "wontfix"


class IssueSource(str, Enum):
    AGENT = "agent"
    VERIFIER = "verifier"
    VALIDATOR = "validator"
    INSPECTOR = "inspector"


ERROR_CODES = {
    "E_NOT_INITIALIZED": True,
    "E_INVALID_ARGUMENT": False,
    "E_STALE_RUN_STATE": True,
    "E_LOCK_TIMEOUT": True,
    "E_BLENDER_NOT_FOUND": False,
    "E_BLENDER_TIMEOUT": True,
    "E_BLENDER_EXEC": False,
    "E_BLENDER_NO_SUCCESS_MARKER": True,
    "E_BLEND_PROMOTE": True,
    "E_MANIFEST_INSPECT": True,
    "E_MANIFEST_INVALID_JSON": True,
    "E_ASSET_NOT_FOUND": False,
    "E_ASSET_CONFLICT": False,
    "E_PROVIDER_UNAVAILABLE": True,
    "E_PROVIDER_FAILED": True,
    "E_PROVIDER_TIMEOUT": True,
    "E_LOCAL_MESH_QUEUE_TIMEOUT": True,
    "E_LOCAL_MESH_TIMEOUT": True,
    "E_LOCAL_MESH_FAILED": True,
    "E_LOCAL_MESH_CANCELLED": True,
    "E_CHECKPOINT_NOT_FOUND": False,
    "E_UNDO_EMPTY": False,
    "E_REDO_EMPTY": False,
    "E_SIMULATION_FAILED": True,
    "E_PAGE_CURSOR_INVALID": False,
    "E_NOT_IMPLEMENTED": True,
    "E_BUDGET_EXCEEDED": False,
    "E_ASSET_VALIDATION": True,
    "E_SCENE_EDIT_REJECTED": True,
    "E_HARNESS_VERIFY_FAILED": True,
}


def is_retryable(code: str) -> bool:
    return ERROR_CODES.get(code, False)
