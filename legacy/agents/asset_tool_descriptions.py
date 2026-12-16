"""Authoritative asset tool descriptions (procedural vs 3d_gen workflows)."""

from __future__ import annotations

from tools.blender.asset_modeling_runtime import API_SIGNATURES_DOC

# Procedural workflow

SET_PLAN_DESCRIPTION = (
    "Purpose: Initialize or patch the internal whole-asset modeling plan.\n"
    "Use when: First action in procedural workflow; or revising parts/relations after verify.\n"
    "Do not use for: Running providers or generating meshes directly.\n"
    "\n"
    "Required first step in procedural workflow.\n"
    "Include: target_localization (where in reference), parts with part_id/role, "
    "modeling_order, symmetry, canonical_notes, optional geometry_relations.\n"
    "Returns: Updated internal plan and canonical_pose draft.\n"
    "Recovery: Cite verification_id when evidence changes the plan."
)

PROCEDURAL_EXECUTE_CODE_DESCRIPTION = (
    "Purpose: CORE procedural modeling — run incremental bpy on the isolated asset workspace.\n"
    "Use when: Creating or fixing mesh parts, materials, proportions, canonical pose, "
    "physics_hint joints/rigid bodies.\n"
    "Do not use for: Main scene edits, provider generation, or naming a mesh exactly asset_id.\n"
    "\n"
    "You are responsible for:\n"
    "- Creating ALL mesh parts from scratch\n"
    "- Correct size_wdh proportions and silhouette\n"
    "- Materials (locale-safe Principled BSDF via type lookup)\n"
    "- ca3d_asset_id / ca3d_part_id / ca3d_semantic_role / ca3d_uuid on every mesh\n"
    "- Collection ASSET__{asset_id} only; never mesh named exactly asset_id\n"
    "- Canonical origin (bottom support-center) and semantic front\n"
    "\n"
    + API_SIGNATURES_DOC
    + "\n\n"
    "Short example:\n"
    "  wood = mat('wood', (0.45, 0.28, 0.12), roughness=0.75)\n"
    "  cube('seat', loc=(0,0,0.2), size=(0.8,0.6,0.08), material=wood, role='seat')\n"
    "\n"
    "Returns: checkpoint summary; renders become stale — call verify_asset next.\n"
    "Recovery: Fix errors from summary; one small change per call."
)

PROCEDURAL_VERIFY_ASSET_DESCRIPTION = (
    "Purpose: Render multi-view previews and run deterministic checks on the procedural candidate.\n"
    "Use when: After execute_code changes geometry or materials.\n"
    "Focus: parts present, relations, bbox/size_wdh, materials, canonical pose.\n"
    "Do not use for: Automatic pass/fail — YOU still judge images; external_visual supervisor runs by default.\n"
    "Mechanism: multi-view render + geometry checks; independent visual supervisor (external_visual) "
    "runs automatically when configured.\n"
    "checks: optional; external_visual is injected by default — pass extra geometry/reference checks only.\n"
    "Returns: verification_id, images, external_visual verdict/scores, geometry/reference facts.\n"
    "Recovery: execute_code to fix issues; re-verify before finish_asset."
)

PROCEDURAL_FINISH_ASSET_DESCRIPTION = (
    "Purpose: Mark the procedurally modeled asset ready for publish/import.\n"
    "Use when: set_plan exists with parts, structure validates, and latest geometry is verified.\n"
    "Do not use for: Skipping verify after execute_code.\n"
    "Returns: REVIEW_READY status.\n"
    "Recovery: verify_asset or execute_code, then retry."
)

# 3D Gen workflow

GENERATE_CLEAN_VIEW_DESCRIPTION = (
    "Purpose: Produce a clean single-subject view set for image2mesh by removing "
    "neighbors/occlusion while staying faithful to the reference subject (and any "
    "co-generated decorations). Every output uses a solid white background.\n"
    "Use when: Default path when neighbors, occlusion, or attachment include/exclude "
    "apply — clean the view, do not freely redesign the asset. Keep the object's "
    "identity and object-pose (open/closed, facing) across all generated views.\n"
    "Do not use for: Subject already clearly visible and cropable with target_mask "
    "(including co-generated decorations on it).\n"
    "\n"
    "White background (enforced): A solid white / white-board background is required. "
    "The tool always pre-injects this fixed clause into the image-model prompt: "
    "\"Solid seamless pure white background, no room walls, no floor plane, "
    "no baseboards, no room shadows — subject on a white backdrop only.\" "
    "Focus your prompt on subject identity, decorations, and layout; you need not "
    "restate the white-board clause (injection already does), but do not ask for a "
    "room, studio floor, or grey wall.\n"
    "\n"
    "Adaptive views: choose front_only for planar/thin assets, front_lr for ordinary "
    "volumetric assets, and front_lr_top only when top geometry, an opening, or "
    "top-surface layout is important. Examples: a framed painting uses front_only; "
    "a cabinet uses front_lr; a cluttered workbench uses front_lr_top. Back views "
    "are intentionally unsupported.\n"
    "\n"
    "Inputs:\n"
    "- target_description (required): what the object is (category + appearance).\n"
    "- prompt (optional): Instruct the image model to match the reference asset and "
    "co-generated decorations (appearance and how they sit on the support), keep the "
    "same object pose, remove excluded neighbors, and do not invent invisible mounting "
    "hardware. Prefer supplying prompt whenever attachment or fidelity matters.\n"
    "- mask_id (optional): if a subject crop/mask exists, pass it so the generator "
    "anchors on that region.\n"
    "- reference_image_uri (optional): extra reference; defaults to job reference — "
    "use it; fidelity depends on following this image.\n"
    "- aspect_ratio (optional): default 1:1.\n"
    "- view_strategy (required): front_only | front_lr | front_lr_top.\n"
    "\n"
    "Mechanism: for multi-view strategies the image model generates a left-front "
    "anchor first. A VLM compares that anchor with the original reference. Only when "
    "the first attempt passes does generation fan out to Front, Right-front, and "
    "optional Top using both the approved anchor and original reference. If the first "
    "attempt does not pass, one evidence-based correction retry is generated; the "
    "higher-scoring of the two attempts becomes a single image2mesh reference and no "
    "remaining views are generated. front_only gates Front directly. Every generated "
    "final view is submitted to image2mesh; no extra Back is made.\n"
    "Returns: mask_id, generated views/manifest; next: image2mesh(mask_id, prompt).\n"
    "The returned crop is the only permitted texture source for later Blender repair.\n"
    "Recovery: refine prompt once. Do not fall back to another provider call after image2mesh has already run."
)

TARGET_MASK_DESCRIPTION = (
    "Purpose: Segment and crop the target object from the reference image for image2mesh.\n"
    "Use when: The subject is clearly visible and segmentable in the reference — "
    "including co-generated on-top decorations that should stay in the crop. This is "
    "the highest-fidelity path when the crop already matches the needed asset.\n"
    "Do not use for: Heavy neighbors/occlusion that make a clean subject crop "
    "impossible — then generate_clean_view (reference-preserving clean), or text2mesh "
    "as last resort.\n"
    "\n"
    "Inputs:\n"
    "- target_description (required): category + appearance + location in scene; if "
    "decorations are co-generated, include them so they remain in the mask, e.g. "
    "'open white laptop centered behind the external keyboard'.\n"
    "- reference_image_uri (optional): defaults to job reference.\n"
    "- refinement (optional): exclude neighboring furniture or decorations owned by "
    "other tasks; do not strip co-generated decorations named in the task, e.g. "
    "'exclude the separate keyboard in front'.\n"
    "\n"
    "Mechanism: reuses parent-run perception mask for this instance_id when available; "
    "otherwise calls the same layout_http segmentation service.\n"
    "\n"
    "Returns: mask_id, overlay.png (check this!), crop.png (black-background masked "
    "bbox crop — used by image2mesh), masked_rgba.png (full-image transparent alpha, "
    "fallback only), bbox_xyxy, area_ratio, quality=usable|retry.\n"
    "Low bar: mask non-empty with reasonable bbox — YOU judge overlay/crop for wrong objects.\n"
    "If quality=retry or mask clearly wrong: refine target_description/refinement and retry.\n"
    "image2mesh requires quality=usable."
)

IMAGE2MESH_DESCRIPTION = (
    "Purpose: Generate a 3D mesh from a segmented or generated clean-view image via Hunyuan3D.\n"
    "Use when: target_mask or generate_clean_view returned quality=usable.\n"
    "Do not use for: Bad/wrong masks — redo target_mask or generate_clean_view first. "
    "Not for full-scene images.\n"
    "\n"
    "Inputs:\n"
    "- mask_id (required): from target_mask or generate_clean_view with quality=usable.\n"
    "- prompt (required): material, parts, back/sides visible in the input image; "
    "match that image's appearance and pose. If decorations were co-generated, keep "
    "them consistent with that image; omit objects excluded by the task.\n"
    "- negative_prompt (optional): exclude blur/low quality and objects that should not "
    "be part of this asset. Write the exclusions yourself from the task description; do "
    "not blindly strip co-generated decorations named in the task.\n"
    "- provider (optional): auto | hunyuan3d. Fixture is unavailable in production.\n"
    "\n"
    "Uploads crop.png (black-background masked crop) to the provider, not the full scene.\n"
    "Newest result automatically becomes the active candidate.\n"
    "Returns: candidate_id, provider, preview; next: verify_asset.\n"
    "Recovery: Provider failure → STOP. Do not retry image2mesh/text2mesh or use fixture. "
    "If a mesh already exists, keep it (later calls reuse the same asset) and use "
    "execute_code only."
)

TEXT2MESH_DESCRIPTION = (
    "Prompt must contain fewer than 900 characters (maximum 899), including spaces and punctuation. "
    "Keep identity, main geometry and required members concise. E_PROMPT_TOO_LONG terminates this asset's text fallback immediately; do not retry or truncate silently.\n"
    "Purpose: Generate a 3D mesh from text when image segmentation is unsuitable.\n"
    "Use when: Heavy occlusion, target too small, mask cannot separate, or only partial view.\n"
    "Do not use for: Clear visible targets where generate_clean_view or target_mask + "
    "image2mesh would work.\n"
    "\n"
    "Inputs:\n"
    "- prompt (required): structured description:\n"
    "  1) Single asset identity (what it is)\n"
    "  2) Main silhouette / proportions vs size_wdh\n"
    "  3) Necessary parts (screen, keyboard, legs…)\n"
    "  4) Materials and colors\n"
    "  5) Canonical pose / front view\n"
    "  6) Exclude environment and other furniture; if the task lists decorations to "
    "co-generate, include them, but note text2mesh cannot lock reference layout — "
    "prefer image paths when fidelity matters\n"
    "- negative_prompt (optional): people, blur, duplicate objects, low quality.\n"
    "- provider (optional): auto | hunyuan3d. Fixture is unavailable in production.\n"
    "\n"
    "No target_mask required. Newest result is active candidate.\n"
    "Returns: candidate_id, provider; next: verify_asset.\n"
    "Recovery: Provider failure → STOP. Do not retry image2mesh/text2mesh or use fixture."
)

GEN_EXECUTE_CODE_DESCRIPTION = (
    "Purpose: AUXILIARY post-process on a generated mesh in the isolated workspace.\n"
    "Use when: After image2mesh/text2mesh — adjust scale, bottom-center, materials, "
    "pose/orientation (e.g. rotate about world +Z then re-seat on ground), delete noise, "
    "minor merges/splits.\n"
    "Do not use for: Rebuilding the whole asset, calling providers, or switching candidates.\n"
    "\n"
    "Active candidate object names are in context — do not guess.\n"
    "For texture repair, load only ca3d_load_texture_image() / CA3D_TEXTURE_IMAGE. "
    "Never guess an attachment path or use the full-scene reference as a texture. "
    "A missing clean-view must fail explicitly.\n"
    "Move/scale/rotate the generated root or tagged parts; set ca3d tags if splitting.\n"
    "Raw bpy OK; prefer small incremental fixes.\n"
    "\n"
    "Returns: checkpoint summary; call verify_asset after geometry changes.\n"
    "Note: verify_asset uses a built-in EEVEE studio render — do not add lights/exposure via execute_code for verify.\n"
    "Recovery: Keep the existing generated mesh. Do not call image2mesh/text2mesh again."
)

GEN_VERIFY_ASSET_DESCRIPTION = (
    "Purpose: Render and check the generated candidate against reference and task.\n"
    "Use when: After image2mesh/text2mesh or post-process execute_code.\n"
    "Focus: object identity, silhouette vs reference, inferred occlusion, texture, scale, "
    "canonical pose (semantic front toward world +Y).\n"
    "Do not use for: Automatic acceptance.\n"
    "Mechanism: built-in EEVEE studio render (multi-view); deterministic geometry checks; "
    "independent visual supervisor (external_visual) when configured.\n"
    "checks: optional; omit or pass geometry/reference checks only — external_visual "
    "is injected automatically in 3d_gen when available.\n"
    "Returns: verification_id, images, external_visual scores, geometry summaries.\n"
    "Recovery: execute_code for fixes; finish_asset when latest geometry is verified."
)

GEN_FINISH_ASSET_DESCRIPTION = (
    "Purpose: Mark the generated asset ready for publish/import.\n"
    "Use when: Active generated candidate exists and latest geometry change is verified.\n"
    "Do not use for: Before any generation or with stale verify.\n"
    "Returns: REVIEW_READY status.\n"
    "Recovery: verify_asset or regenerate."
)

# Legacy aliases (old unified schema / replay)

SET_ASSET_PLAN_DESCRIPTION = SET_PLAN_DESCRIPTION

GENERATE_3D_DESCRIPTION = (
    "Legacy: use image2mesh or text2mesh in 3d_gen workflow."
)

SELECT_CANDIDATE_DESCRIPTION = (
    "Legacy: newest generation is auto-active; do not use in new workflows."
)

ASSET_EXECUTE_CODE_DESCRIPTION = PROCEDURAL_EXECUTE_CODE_DESCRIPTION

VERIFY_ASSET_DESCRIPTION = PROCEDURAL_VERIFY_ASSET_DESCRIPTION

FINISH_ASSET_DESCRIPTION = PROCEDURAL_FINISH_ASSET_DESCRIPTION
