"""Asset Generator / Verifier OpenAI function schemas (dual workflow)."""

from __future__ import annotations

from agents.asset_tool_descriptions import (
    GEN_EXECUTE_CODE_DESCRIPTION,
    GEN_FINISH_ASSET_DESCRIPTION,
    GEN_VERIFY_ASSET_DESCRIPTION,
    GENERATE_3D_DESCRIPTION,
    GENERATE_CLEAN_VIEW_DESCRIPTION,
    IMAGE2MESH_DESCRIPTION,
    PROCEDURAL_EXECUTE_CODE_DESCRIPTION,
    PROCEDURAL_FINISH_ASSET_DESCRIPTION,
    PROCEDURAL_VERIFY_ASSET_DESCRIPTION,
    SELECT_CANDIDATE_DESCRIPTION,
    SET_ASSET_PLAN_DESCRIPTION,
    SET_PLAN_DESCRIPTION,
    TARGET_MASK_DESCRIPTION,
    TEXT2MESH_DESCRIPTION,
)
from agents.prompt_contracts import inject_rationale_all

# Shared parameter fragments
_EXECUTE_PARAMS = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "maxLength": 500},
        "code": {"type": "string"},
        "timeout_seconds": {
            "type": "integer",
            "minimum": 5,
            "maximum": 600,
            "default": 300,
        },
        "based_on_verification_id": {"type": "string"},
    },
    "required": ["intent", "code"],
}

_VERIFY_PARAMS = {
    "type": "object",
    "properties": {
        "views": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {
                        "type": "string",
                        "enum": ["orbit", "focus", "main"],
                    },
                    "azimuth_deg": {"type": "number"},
                    "elevation_deg": {"type": "number"},
                    "distance_scale": {"type": "number"},
                    "purpose": {"type": "string"},
                },
            },
        },
        "checks": {
            "type": "array",
            "description": (
                "Optional extra geometry/reference checks. external_visual (independent "
                "visual supervisor) is included by default when a verifier is configured; "
                "you do not need to list it unless focusing the review."
            ),
            "items": {
                "type": "string",
                "enum": [
                    "artifact_integrity",
                    "observability",
                    "geometry_facts",
                    "geometry_3d",
                    "reference_3d",
                    "external_visual",
                    "visual",
                    "structure",
                    "bbox",
                    "parts",
                    "materials",
                    "orientation",
                ],
            },
        },
        "questions": {"type": "array", "items": {"type": "string"}},
        "focus_notes": {"type": "string"},
        "resolution": {
            "type": "array",
            "items": {"type": "integer"},
            "minItems": 2,
            "maxItems": 2,
            "default": [512, 512],
        },
    },
    "required": [],
}

_SET_PLAN_SCHEMA = {
    "type": "function",
    "function": {
        "name": "set_plan",
        "description": SET_PLAN_DESCRIPTION,
        "parameters": {
            "type": "object",
            "properties": {
                "target_localization": {
                    "type": "string",
                    "description": "Where the target object is in the full reference image.",
                },
                "overall_approach": {"type": "string"},
                "parts": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "part_id": {"type": "string"},
                            "role": {"type": "string"},
                            "notes": {"type": "string"},
                        },
                        "required": ["part_id"],
                    },
                },
                "modeling_order": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "style_notes": {"type": "string"},
                "symmetry": {
                    "type": "string",
                    "enum": ["none", "no_semantic_front", "rotational"],
                },
                "canonical_notes": {"type": "string"},
                "geometry_relations": {
                    "type": "array",
                    "items": {"type": "object"},
                },
            },
            "required": [],
        },
    },
}

# Procedural: 4 tools

ASSET_PROCEDURAL_TOOL_NAMES = [
    "set_plan",
    "execute_code",
    "verify_asset",
    "finish_asset",
]

ASSET_PROCEDURAL_TOOL_SCHEMAS = inject_rationale_all(
    [
        _SET_PLAN_SCHEMA,
        {
            "type": "function",
            "function": {
                "name": "execute_code",
                "description": PROCEDURAL_EXECUTE_CODE_DESCRIPTION,
                "parameters": _EXECUTE_PARAMS,
            },
        },
        {
            "type": "function",
            "function": {
                "name": "verify_asset",
                "description": PROCEDURAL_VERIFY_ASSET_DESCRIPTION,
                "parameters": _VERIFY_PARAMS,
            },
        },
        {
            "type": "function",
            "function": {
                "name": "finish_asset",
                "description": PROCEDURAL_FINISH_ASSET_DESCRIPTION,
                "parameters": {
                    "type": "object",
                    "properties": {"final_summary": {"type": "string"}},
                    "required": ["final_summary"],
                },
            },
        },
    ]
)

# 3D Gen: 6 tools

ASSET_3D_GEN_TOOL_NAMES = [
    "target_mask",
    "generate_clean_view",
    "image2mesh",
    "text2mesh",
    "execute_code",
    "verify_asset",
    "finish_asset",
]

ASSET_3D_GEN_TOOL_SCHEMAS = inject_rationale_all(
    [
        {
            "type": "function",
            "function": {
                "name": "target_mask",
                "description": TARGET_MASK_DESCRIPTION,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "target_description": {"type": "string"},
                        "reference_image_uri": {"type": "string"},
                        "refinement": {"type": "string"},
                    },
                    "required": ["target_description"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "generate_clean_view",
                "description": GENERATE_CLEAN_VIEW_DESCRIPTION,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "target_description": {"type": "string"},
                        "prompt": {"type": "string"},
                        "mask_id": {"type": "string"},
                        "reference_image_uri": {"type": "string"},
                        "aspect_ratio": {
                            "type": "string",
                            "default": "1:1",
                        },
                        "view_strategy": {
                            "type": "string",
                            "enum": [
                                "front_only",
                                "single_3q",
                                "front_lr",
                                "front_lr_top",
                            ],
                        },
                    },
                    "required": ["target_description", "view_strategy"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "image2mesh",
                "description": IMAGE2MESH_DESCRIPTION,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "mask_id": {"type": "string"},
                        "prompt": {"type": "string"},
                        "negative_prompt": {"type": "string"},
                        "provider": {
                            "type": "string",
                            "enum": ["auto", "hunyuan3d", "triposr", "trellis"],
                            "default": "auto",
                        },
                    },
                    "required": ["mask_id", "prompt"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "text2mesh",
                "description": TEXT2MESH_DESCRIPTION,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "prompt": {"type": "string", "maxLength": 899},
                        "negative_prompt": {"type": "string"},
                        "provider": {
                            "type": "string",
                            "enum": ["auto", "hunyuan3d"],
                            "default": "auto",
                        },
                    },
                    "required": ["prompt"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "execute_code",
                "description": GEN_EXECUTE_CODE_DESCRIPTION,
                "parameters": _EXECUTE_PARAMS,
            },
        },
        {
            "type": "function",
            "function": {
                "name": "verify_asset",
                "description": GEN_VERIFY_ASSET_DESCRIPTION,
                "parameters": _VERIFY_PARAMS,
            },
        },
        {
            "type": "function",
            "function": {
                "name": "finish_asset",
                "description": GEN_FINISH_ASSET_DESCRIPTION,
                "parameters": {
                    "type": "object",
                    "properties": {"final_summary": {"type": "string"}},
                    "required": ["final_summary"],
                },
            },
        },
    ]
)


REFERENCE_TO_MESH_DESCRIPTION = (
    "Call once. It creates an adaptive clean-view set and one Hunyuan3D mesh. "
    "Choose view_strategy: single_3q for a fast single three-quarter image, front_only for planar assets, front_lr for ordinary "
    "volumes, or front_lr_top when top geometry/layout is important. "
    "The harness normalizes the mesh, selects its semantic front, and runs one final verification. "
    "Pass or revise returns a candidate and evidence for main-agent review. "
    "Use text2mesh once only after image generation or its final verification fails."
)

ASSET_3D_GEN_FAST_TOOL_NAMES = [
    "reference_to_mesh",
    "text2mesh",
]

ASSET_3D_GEN_FAST_TOOL_SCHEMAS = inject_rationale_all(
    [
        {
            "type": "function",
            "function": {
                "name": "reference_to_mesh",
                "description": REFERENCE_TO_MESH_DESCRIPTION,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "target_description": {"type": "string"},
                        "provider": {"type":"string","enum":["auto","hunyuan3d","triposr","trellis"],"default":"auto"},
                        "prompt": {"type": "string"},
                        "negative_prompt": {"type": "string"},
                        "reference_image_uri": {"type": "string"},
                        "aspect_ratio": {"type": "string", "default": "1:1"},
                        "view_strategy": {
                            "type": "string",
                            "enum": [
                                "front_only",
                                "single_3q",
                                "front_lr",
                                "front_lr_top",
                            ],
                        },
                    },
                    "required": ["target_description", "prompt", "view_strategy"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "text2mesh",
                "description": (
                    "Write fewer than 900 prompt characters (maximum 899, including spaces and punctuation). "
                    "An overlong prompt stops this asset immediately without a provider request or another model attempt. "
                    "One optional text-to-3D fallback after reference_to_mesh generation or final quality fails. "
                    "Allowed even if an image-generated mesh exists but was judged fail. "
                    "Describe identity, proportions, visible parts, materials, canonical pose and exclusions. "
                    "The harness selects the front and verifies the result. Pass/revise returns a review candidate; "
                    "fail stops. Do not repeat this call or use it after a pass/revise image candidate."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "prompt": {"type": "string", "maxLength": 899},
                        "negative_prompt": {"type": "string"},
                        "provider": {
                            "type": "string",
                            "enum": ["auto", "hunyuan3d"],
                            "default": "auto",
                        },
                    },
                    "required": ["prompt"],
                },
            },
        },
    ]
)


def asset_tool_schemas_for_strategy(
    strategy: str | None,
    *,
    sub_creator_fast: bool = False,
) -> list[dict]:
    """Return LLM-visible schemas for explicit procedural / 3d_gen workflows."""
    s = (strategy or "").strip()
    if s == "3d_gen":
        if sub_creator_fast:
            return list(ASSET_3D_GEN_FAST_TOOL_SCHEMAS)
        return list(ASSET_3D_GEN_TOOL_SCHEMAS)
    if s == "procedural":
        return list(ASSET_PROCEDURAL_TOOL_SCHEMAS)
    return list(ASSET_LEGACY_V2_TOOL_SCHEMAS)


# Legacy unified v2 (6 tools, replay / auto strategy)

ASSET_LEGACY_V2_TOOL_NAMES = [
    "set_asset_plan",
    "generate_3d",
    "select_candidate",
    "execute_code",
    "verify_asset",
    "finish_asset",
]

ASSET_LEGACY_V2_TOOL_SCHEMAS = inject_rationale_all(
    [
        {
            "type": "function",
            "function": {
                "name": "set_asset_plan",
                "description": SET_ASSET_PLAN_DESCRIPTION,
                "parameters": _SET_PLAN_SCHEMA["function"]["parameters"],
            },
        },
        {
            "type": "function",
            "function": {
                "name": "generate_3d",
                "description": GENERATE_3D_DESCRIPTION,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "mode": {
                            "type": "string",
                            "enum": ["auto", "image_to_3d", "text_to_3d"],
                            "default": "auto",
                        },
                        "provider": {
                            "type": "string",
                            "enum": ["auto", "hunyuan3d", "triposr", "trellis"],
                            "default": "auto",
                        },
                        "prompt": {"type": "string"},
                        "negative_prompt": {"type": "string"},
                        "reference_image_uri": {"type": "string"},
                        "retry_reason": {"type": "string"},
                        "based_on_verification_id": {"type": "string"},
                    },
                    "required": [],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "select_candidate",
                "description": SELECT_CANDIDATE_DESCRIPTION,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "candidate_id": {"type": "string"},
                        "reason": {"type": "string"},
                    },
                    "required": ["candidate_id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "execute_code",
                "description": PROCEDURAL_EXECUTE_CODE_DESCRIPTION,
                "parameters": _EXECUTE_PARAMS,
            },
        },
        {
            "type": "function",
            "function": {
                "name": "verify_asset",
                "description": PROCEDURAL_VERIFY_ASSET_DESCRIPTION,
                "parameters": _VERIFY_PARAMS,
            },
        },
        {
            "type": "function",
            "function": {
                "name": "finish_asset",
                "description": PROCEDURAL_FINISH_ASSET_DESCRIPTION,
                "parameters": {
                    "type": "object",
                    "properties": {"final_summary": {"type": "string"}},
                    "required": ["final_summary"],
                },
            },
        },
    ]
)

# Backward-compat aliases
ASSET_V2_TOOL_NAMES = list(ASSET_LEGACY_V2_TOOL_NAMES)
ASSET_V2_TOOL_SCHEMAS = list(ASSET_LEGACY_V2_TOOL_SCHEMAS)
ASSET_GENERATOR_TOOL_NAMES = list(ASSET_PROCEDURAL_TOOL_NAMES)
ASSET_GENERATOR_TOOL_SCHEMAS = list(ASSET_PROCEDURAL_TOOL_SCHEMAS)

# Legacy manage_asset_work schemas

LEGACY_ASSET_GENERATOR_TOOL_NAMES = [
    "manage_asset_work",
    "execute_asset_code",
    "inspect_asset",
    "render_asset",
    "verify_asset",
]

LEGACY_ASSET_GENERATOR_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "manage_asset_work",
            "description": (
                "Initialize/update the INTERNAL asset plan or finish the job."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["initialize", "update_plan", "finish"],
                    },
                    "target_localization": {"type": "string"},
                    "overall_approach": {"type": "string"},
                    "parts": {"type": "array", "items": {"type": "object"}},
                    "modeling_order": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "style_notes": {"type": "string"},
                    "final_summary": {"type": "string"},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "execute_asset_code",
            "description": (
                "Execute incremental bpy on the isolated asset workspace. "
                "Injected mat/cube/cyl/uv_sphere/cable helpers are available."
            ),
            "parameters": _EXECUTE_PARAMS,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_asset",
            "description": "Inspect asset workspace manifest/parts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "enum": [
                            "overview",
                            "parts",
                            "objects",
                            "materials",
                            "action_code",
                            "plan",
                            "runtime_api",
                        ],
                        "default": "overview",
                    },
                    "refresh": {"type": "boolean", "default": True},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "render_asset",
            "description": "Render multi-view previews of current candidate.",
            "parameters": {
                "type": "object",
                "properties": {
                    "resolution": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 2,
                        "maxItems": 2,
                        "default": [512, 512],
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "verify_asset",
            "description": "Independent visual verifier on latest renders.",
            "parameters": {
                "type": "object",
                "properties": {"focus_notes": {"type": "string"}},
                "required": [],
            },
        },
    },
]

ASSET_VERIFIER_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "submit_asset_verdict",
            "description": "Submit structured visual verdict for asset candidate.",
            "parameters": {
                "type": "object",
                "properties": {
                    "verdict": {
                        "type": "string",
                        "enum": ["pass", "revise", "fail"],
                    },
                    "sofa_identity": {"type": "number", "minimum": 0, "maximum": 5},
                    "part_completeness": {"type": "number", "minimum": 0, "maximum": 5},
                    "proportion_and_layout": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 5,
                    },
                    "reference_similarity": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 5,
                    },
                    "material_and_style": {"type": "number", "minimum": 0, "maximum": 5},
                    "multi_view_consistency": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 5,
                    },
                    "render_legibility": {"type": "number", "minimum": 0, "maximum": 5},
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    "blocking_findings": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "edit_suggestions": {"type": "string"},
                },
                "required": [
                    "verdict",
                    "sofa_identity",
                    "part_completeness",
                    "proportion_and_layout",
                    "reference_similarity",
                    "material_and_style",
                    "multi_view_consistency",
                    "render_legibility",
                    "confidence",
                    "edit_suggestions",
                ],
            },
        },
    },
]

ASSET_ORIENTATION_VERIFIER_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "submit_orientation_verdict",
            "description": "Submit canonical orientation verdict for asset candidate.",
            "parameters": {
                "type": "object",
                "properties": {
                    "verdict": {
                        "type": "string",
                        "enum": ["pass", "revise", "fail"],
                    },
                    "front_toward_plus_y": {"type": "boolean"},
                    "up_ok": {"type": "boolean"},
                    "suggested_delta_yaw_deg": {
                        "type": "number",
                        "enum": [0, 90, -90, 180],
                    },
                    "suggested_up_fix": {
                        "type": "string",
                        "enum": ["none", "lay_flat_xy", "stand_up_z", "face_plus_y"],
                    },
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    "evidence": {"type": "string"},
                    "blocking_findings": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
                "required": [
                    "verdict",
                    "front_toward_plus_y",
                    "up_ok",
                    "suggested_delta_yaw_deg",
                    "suggested_up_fix",
                    "confidence",
                    "evidence",
                    "blocking_findings",
                ],
            },
        },
    },
]
