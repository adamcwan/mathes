"""Small, executable Perception vocabulary. No models or provider imports.

These cards describe the currently supported adapter surface, not all theoretical
paper bricks. A chain shares one geometry frame and one segmentation policy.
"""
PROTOCOL = 'perception_chain_v1'
PROVIDERS = {'mask': ('sam3', 'sam2'), 'detector': ('dino', 'yolo_world'),
             'geometry': ('moge2', 'da3_small', 'vggt')}
CARDS = {
    'get_bbox': {'output': 'boxes', 'inputs': {}, 'targets': True,
                 'provider_field': 'detector', 'description': 'RGB + text queries -> normalized boxes'},
    'get_mask': {'output': 'masks', 'inputs': {}, 'targets': True,
                 'provider_field': 'mask', 'description': 'SAM3 text masks; SAM2 requires boxes (auto-completed)'},
    'get_point_map': {'output': 'geometry', 'inputs': {}, 'targets': False,
                      'provider_field': 'geometry', 'description': 'Shared camera-space points, depth, K, valid mask; predicted scale'},
    'get_visible_geometry': {'output': 'visible_statistics', 'inputs': {'masks': 'masks', 'geometry': 'geometry'},
                            'targets': True, 'description': 'Visible camera-space statistics, not full object bounds or metric GT'},
    'room_structure': {'output': 'planes', 'inputs': {'masks': 'masks', 'geometry': 'geometry'},
                       'targets': True, 'description': 'Fit visible structural planes; no hidden room or forced right angles'},
}

# Atomized Perception Tool Brick & Harness Adapter catalog (aligned with Mathes Table 1 & Table 2).
# Legacy CARDS/PROVIDERS above remain unchanged for backward compatibility with planning_mode='bounded'.
ATOMIC_PROVIDERS = {
    'detector': ('vlm_detect', 'dino', 'yolo_world'),
    'mask': ('sam2', 'sam3'),
    'geometry': ('moge2', 'vggt', 'da3_small'),
    'camera': ('vp_moge', 'vggt', 'moge2'),
    'scene_graph': ('vlm_relations_fronts',),
    'layout': ('geometry_constrained', 'geometry_visible', 'sam3d'),
}

ATOMIC_BRICK_CARDS = {
    'get_bbox': {
        'kind': 'tool_brick', 'output': 'boxes', 'inputs': {}, 'provider_field': 'detector',
        'description': 'RGB (+ optional bg wireframe/details) -> normalized 2D bounding boxes and support hints',
    },
    'get_mask': {
        'kind': 'tool_brick', 'output': 'masks', 'inputs': {'boxes': 'boxes_optional'}, 'provider_field': 'mask',
        'description': 'SAM2 (box prompt) or SAM3 (text prompt) -> target segmentation masks',
    },
    'get_point_map': {
        'kind': 'tool_brick', 'output': 'point_map', 'inputs': {}, 'provider_field': 'geometry',
        'description': 'MoGe2 / VGGT / DA3 -> camera-coordinate 3D point map, depth, valid mask and K',
    },
    'get_camera': {
        'kind': 'tool_brick', 'output': 'camera', 'inputs': {'point_map': 'point_map_optional'}, 'provider_field': 'camera',
        'description': 'VP+MoGe2 or VGGT -> camera intrinsics K and gravity-aligned extrinsics',
    },
    'camera_to_scene': {
        'kind': 'harness_adapter', 'output': 'scene_frame',
        'inputs': {'point_map': 'point_map', 'camera': 'camera', 'bg_masks': 'masks'},
        'provider_field': None,
        'description': 'Harness adapter: Camera-0 Z-up transform, scale anchor, RANSAC planes, wall-normal main_yaw fallback and depth calibration',
    },
    'get_scene_graph': {
        'kind': 'tool_brick', 'output': 'scene_graph', 'inputs': {'boxes': 'boxes', 'scene_frame': 'scene_frame'},
        'provider_field': 'scene_graph',
        'description': 'Indoor/outdoor semantic scene graph (on/against/along/mounted_on/facing), row_groups and semantic fronts',
    },
    'get_layout': {
        'kind': 'tool_brick', 'output': 'layout',
        'inputs': {'scene_frame': 'scene_frame', 'fg_masks': 'masks', 'scene_graph': 'scene_graph_optional'},
        'provider_field': 'layout',
        'description': 'Physics & scene-graph constrained OBB solver (geometry_constrained), visible AABB (geometry_visible) or SAM3D pose',
    },
}

HARNESS_ADAPTERS = (
    'camera_to_scene',
    'detection_to_segmentation',
    'masks_to_depth_and_normals',
    'scene_graph_to_layout_constraints',
    'audit_overlay_and_bev_renderer',
)

RECOMMENDED_CHAINS = {
    'camera0_constrained_3stage': {
        'name': 'camera0_constrained_3stage',
        'description': 'Recommended Camera-0 Z-up 3-stage perception chain with parallel indoor/outdoor scene graph & fronts orientation constraints and targeted SAM3 mask repair.',
        'default_providers': {
            'detector': 'vlm_detect',
            'mask': 'sam2',
            'geometry': 'moge2',
            'camera': 'vp_moge',
            'scene_graph': 'vlm_relations_fronts',
            'layout': 'geometry_constrained',
        },
        'nodes': [
            {'id': 'b_point_map', 'brick': 'get_point_map', 'scope': 'scene', 'inputs': {}},
            {'id': 'b_camera', 'brick': 'get_camera', 'scope': 'scene', 'inputs': {'point_map': 'b_point_map'}},
            {'id': 'b_bg_masks', 'brick': 'get_mask', 'scope': 'background', 'inputs': {}},
            {'id': 'b_scene_frame', 'brick': 'camera_to_scene', 'scope': 'scene',
             'inputs': {'point_map': 'b_point_map', 'camera': 'b_camera', 'bg_masks': 'b_bg_masks'}},
            {'id': 'b_fg_boxes', 'brick': 'get_bbox', 'scope': 'foreground', 'inputs': {}},
            {'id': 'b_fg_masks', 'brick': 'get_mask', 'scope': 'foreground', 'inputs': {'boxes': 'b_fg_boxes'}},
            {'id': 'b_scene_graph', 'brick': 'get_scene_graph', 'scope': 'foreground',
             'inputs': {'boxes': 'b_fg_boxes', 'scene_frame': 'b_scene_frame'}},
            {'id': 'b_layout', 'brick': 'get_layout', 'scope': 'foreground',
             'inputs': {'scene_frame': 'b_scene_frame', 'fg_masks': 'b_fg_masks', 'scene_graph': 'b_scene_graph'}},
        ],
        'adapters': list(HARNESS_ADAPTERS),
        'revise_rules': [
            'Intra-chain 2s CPU camera_to_scene re-calibration if Stage 3 VLM switches fov_choice based on scene_diagnostics',
            'Intra-chain targeted SAM3 get_mask repair for <=3 flagged foreground nodes with shape_iou < 0.48 or explicit rm',
            'Outer Attempt 2 geometry provider swap (moge2 -> vggt -> da3_small) if chain crashes or plane residual > 0.15m',
            'Bounded perception fallback if recommended chain fails unrecoverably',
        ],
    },
}

PLAN_PROMPT = '''
You also perform bounded Perception subagent planning. On the first view, return chain_plan together with inventory; do not invoke individual tools.
chain_plan={providers:{mask:"sam3"|"sam2",detector:"dino"|"yolo_world",geometry:"moge2"|"da3_small"|"vggt"},
nodes:[{id:short_english_id,brick:brick_from_cards,targets:[inventory_node_ids],inputs:{input_port:upstream_chain_node_id}}],
queries:{inventory_node_id:optional_more_specific_english_query},pose:"off"|"optional"|"required"}.
Omit targets for get_point_map. inputs may be omitted—the harness completes typed dependencies. get_visible_geometry and room_structure require masks and geometry; SAM2 auto-adds get_bbox when boxes are missing, while SAM3 needs no boxes.
All geometry shares one provider. Explicit provider_constraints cannot be changed. Plan only the bricks useful for this image; you do not have to run every brick every time.
Use structural surface targets only for room_structure; use get_visible_geometry for major objects. Omitting queries reuses inventory.query; never change node IDs.
pose=optional requests asynchronous SAM3D evidence without claiming core layout used it; required waits for new poses and reviews them; pose_allowed=false requires off.
Never return arbitrary code, file paths, or unlisted providers. At most 16 explicit nodes.'''

REVIEW_PROMPT = '''
Also review the actual chain_result and visual evidence, returning chain_review={decision:"accept"|"revise"|"partial",reason:short_specific_reason,evidence_ids:[actual_request_ids],plan:complete_new_chain_plan_only_on_revise}.
accept means only that requested evidence is deliverable, not that predictions are ground truth. Explicitly note failed/unavailable bricks, mask confusion, or wrong bindings; adjust query/provider/topology only for useful incremental gains.
Never resubmit pending/unknown requests. Never claim pending SAM3D was reviewed. Do not rerun merely to re-inspect.
Input includes remaining_revisions; when 0, only accept or partial is allowed. Even on partial, still return reliable scene_graph/layout entries and keep the rest unknown.
When revising, return the new plan in the same response without emitting ad-hoc tool calls.'''


# Public, named Perception ports. The original CARDS order is a persisted wire
# protocol (1-based IDs). Keep it and ATOMIC_BRICK_CARDS as compatibility views.
PAPER_PROTOCOL = 'perception_bricks_v1'
PAPER_BRICKS = {
    'get_bbox': {'dino': 'boxes', 'yolo_world': 'boxes', 'vlm_detect': 'boxes'},
    'get_mask': {'sam2': 'masks', 'sam3': 'masks', 'retained': 'masks'},
    'get_depth': {'da3_small': 'depth_grid'},
    'get_point_map': {p: 'camera_point_map' for p in PROVIDERS['geometry']},
    'get_camera': {'vggt': 'camera', 'calibrated': 'camera'},
    'camera_to_scene': {'points': 'scene_points', 'depth': 'scene_points', 'pose': 'scene_pose'},
    'get_layout': {'geometry': 'visible_aabb_scene', 'sam3d': 'camera_pose'},
}
# Harness operations are explicit edges, not additional model providers.
PAPER_ADAPTERS = {'sample_depth': 'depth_samples', 'sample_points': 'camera_points'}
PAPER_TASKS = ('localization', 'segmentation_text', 'segmentation_boxes', 'camera',
               'asset_depth', 'asset_points', 'bounds_from_depth', 'bounds_from_points',
               'oriented_layout', 'depth', 'point_map', 'trace')


# RGB, natural-language queries and retained calibration are supplied by the harness.
# Each named edge below is checked against the producing node's actual output.
PAPER_PORTS = {
    ('get_mask', 'sam2'): {'boxes': 'boxes'},
    ('sample_depth','harness'): {'grid':'depth_grid', 'masks':'masks'},
    ('sample_points','harness'): {'grid':'camera_point_map', 'masks':'masks'},
    ('camera_to_scene','points'): {'samples':'camera_points'},
    ('camera_to_scene','depth'): {'samples':'depth_samples'},
    ('camera_to_scene','pose'): {'pose':'camera_pose'},
    ('get_layout','geometry'): {'points_scene':'scene_points'},
    ('get_layout','sam3d'): {'geometry':'camera_point_map','masks':'masks'},
}
