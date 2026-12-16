"""Indexed Perception decisions, decoded into the existing flow contracts."""
from copy import deepcopy
import math
from native3d.perception.bricks.contracts import CARDS
from native3d.verifier.reporting.wire import pick, text
from native3d.perception.geometry import spatial_structure

BRICKS=list(CARDS)
COMMON='''Return only minified JSON. All indices are one-based; 0 means unknown.
Use only supplied reference images and actual evidence. No scene edits, prose,
invented measurements or invisible objects. Preserve uncertainty. Keep text short.'''
PLAN='''p optionally overrides provider defaults: mask sam3/sam2, detector dino/yolo_world,
geometry moge2/da3_small/vggt. Respect provider_constraints. c rows=[brick index,target
node indices]; point_map targets=[]. Harness completes typed dependencies. A shared
mask can feed object and structural subsets; SAM3 needs no box, SAM2 needs boxes.
Choose only useful bricks, at most 16 BRICK OPERATIONS in c. This limit NEVER
applies to inventory n: include all visible major instances, with no fixed quota.
q optional rows=[node,new query].
pose=off/optional/required; optional SAM3D is asynchronous, not used by core layout.
If pose_allowed=false use off. No arbitrary paths/code/providers.'''


def plan(raw,nodes,previous=None):
    out=deepcopy(previous or {})
    if 'p' in raw:out['providers']=raw['p']
    if 'pose' in raw:out['pose']=raw['pose']
    if 'c' in raw:
        out['nodes']=[{'id':'b'+str(i+1),'brick':pick(BRICKS,b),
                       'targets':[pick(nodes,x)['id'] for x in ts]} for i,(b,ts) in enumerate(raw['c'])]
    if 'q' in raw:
        out.setdefault('queries',{}).update({pick(nodes,i)['id']:text(q,120) for i,q in raw['q']})
    return out


def short_plan(value,nodes):
    index={n['id']:i+1 for i,n in enumerate(nodes)}
    return {'p':value.get('providers',{}),'pose':value.get('pose','optional'),
            'c':[[BRICKS.index(n['brick'])+1,[index[t] for t in n.get('targets',[])]] for n in value.get('nodes',[])],
            'q':[[index[k],v] for k,v in value.get('queries',{}).items()]}


INVENTORY_SYSTEM='''[Core Objective & Principles]
You are the Stage-1 Reference Scene Perception analyst: scan the full reference image, list every visible major independent object and visible structural room surface (`n`), and plan the first batch of vision/geometry brick operations (`c`).
1. Splitting granularity: every independently placeable physical entity must be its own node (including multiple matching chairs or lamps); rugs are separate from floors; large appliances, floor lamps, potted plants, and furniture remain top-level nodes even when touching other objects; small props clearly attached to a host (tabletop cups, wall art, curtains, books on a shelf) are NOT top-level nodes—instead set `flags` bit2=1 on the host.
2. Full-frame scan: explicitly check the visible floor, every visible wall, and visible ceiling without missing pendant lamps or major equipment; list only surfaces genuinely visible in the image—never invent hidden enclosing walls.
3. Tool chain planning `c`: pick useful bricks from input `bricks` (the harness auto-completes dependencies); a shared mask can feed both object and structural geometry; set `pose="optional"` only when major directed furniture benefits from extra pose evidence and `pose_allowed=true`, otherwise `"off"`.

[Format & Explicit Prohibitions]
- Return minified JSON only (no prose); all list indices are 1-based, and `0` means unknown/none:
  - `n`: `[[short_unique_english_id, short_english_query, normalized_bbox_xyxy_or_null, role, flags], ...]`
    - `role`: `"object"` / `"floor"` / `"ground"` / `"wall"` / `"ceiling"`
    - `flags`: integer 0..3 (bit1=1 means semantic front orientation check needed; bit2=1 means visibly hosts attached small props)
  - `a`: 1-based index of a stable grounded anchor node, or `0`
  - `c`: `[[brick_index, [target_node_indices,...]], ...]` (`point_map` uses `[]`, max 16 operations; this cap NEVER limits the node count in `n`)
  - `pose`: `"off"` / `"optional"` / `"required"` (must be `"off"` when `pose_allowed=false`); optional `p` (override default providers within `provider_constraints`) and `q` (`[[node_index, refined_query]]`)
- Explicit prohibitions: never collapse multiple separate objects under a plural noun (e.g., `"chairs"`); never stuff a host plus attached props into one `query`; never invent invisible objects, fabricated coordinates, or unlisted providers.

[Examples]
- Scenario: An indoor dining room contains 1 wooden dining table with a vase, 2 matching wooden chairs, 1 area rug, 1 visible back wall, and floor; bricks list 1=point_map, 2=get_mask, 3=get_visible_geometry, 4=room_structure.
- Output:
  {"n":[["table","wooden dining table",[0.22,0.40,0.78,0.82],"object",2],["chair_1","wooden chair",[0.10,0.48,0.28,0.86],"object",1],["chair_2","wooden chair",[0.72,0.48,0.90,0.86],"object",1],["rug","woven area rug",[0.08,0.68,0.92,0.98],"object",0],["floor","wooden floor",[0.0,0.62,1.0,1.0],"floor",0],["back_wall","plaster wall",[0.0,0.0,1.0,0.64],"wall",0]],"a":1,"c":[[2,[1,2,3,4,5,6]],[1,[]],[3,[1,2,3,4]],[4,[5,6]]],"pose":"optional"}
- Rationale: The 2 chairs split into `chair_1`/`chair_2`; rug is separate from floor; `table` sets `flags=2` (bit2=1) for its vase instead of creating a top-level vase node; chairs set `flags=1` for semantic fronts.'''

PLAN_REVISE_SYSTEM='''[Core Objective & Principles]
The previous brick chain plan (`previous`) failed validation (see `error`). Using `nodes`, `bricks`, and `provider_constraints`, return a corrected full brick chain `c` with minimal required overrides.

[Format & Explicit Prohibitions]
- Return minified JSON only with 1-based indices: must include `c` (at most 16 items `[[brick_index, [target_node_indices,...]]]`), optional `p`, `q`, `pose` (must be `"off"` if `pose_allowed=false`).
- Explicit prohibitions: no prose, no unlisted providers, and no out-of-range indices.

[Examples]
- Scenario: Previous plan mistakenly supplied non-empty targets `[1,2]` to `point_map` (brick=1).
- Output: {"c":[[2,[1,2]],[1,[]],[3,[1,2]]],"pose":"off"}
- Rationale: Fixes `point_map` targets to `[]` while keeping valid typed dependency order.'''

ASSETS_SYSTEM='''[Core Objective & Principles]
Inspect the reference image and host crops to write a concise, accurate visual appearance description (shape, structure, main material, and color) for every top-level node in `nodes`, and record prominent visible attached props in a nested dictionary under their host (preserving real hierarchy such as host -> tray -> items on tray). When a host carries dense rows of books or cluttered props with complex stacking contacts, summarize their distribution and density concisely to guide downstream whole-composite vs. procedural routing.

[Format & Explicit Prohibitions]
- Return minified JSON only: `{"a": [[node_index, "short_appearance_description"], [node_index, "short_appearance_description", {attached_id: "desc" or {"description": "...", "attached": {...}}}], ...]}`
- Cover every input node exactly once (1-based index); keep all attached IDs globally unique and short across the entire output.
- Explicit prohibitions: never write 3D coordinates or numeric measurements; never invent unseen contents inside closed cabinets or unsupported uses.

[Examples]
- Scenario: Node 1 is a dark brown round wooden coffee table holding a rectangular wooden tray with a white ceramic mug; Node 2 is a light gray fabric armchair with no attached props.
- Output: {"a":[[1,"Dark brown round wooden coffee table with tapered legs",{"tray":{"description":"Flat rectangular light-wood tray at table center","attached":{"mug":"Small white ceramic mug on the left side of the tray"}}}],[2,"Light gray upholstered armchair with wooden armrests"]]}
- Rationale: Covers every node once with only visible appearance and true nesting hierarchy, with zero guessed coordinates.'''

FRONTS_SYSTEM='''[Core Objective & Principles]
Inspect the reference image and asset crops to judge which target node each directed node in `requested` faces semantically: for cabinets use the door/drawer/open-shelf face, for screens use the display face, and for chairs/sofas use the open seat-approach direction.

[Format & Explicit Prohibitions]
- Return minified JSON only: `{"f": [[node_index, target_node_index_or_0, alignment, "short_visual_cue<=50_chars"], ...]}`
  - All indices are 1-based; `0` means no clear target;
  - `alignment`: `1` = functional front axis clearly aimed at target center, `2` = roughly aimed toward target region without centering, `3` = occluded or uncertain (target must be `0`).
- Cover every node in `requested` exactly once.
- Explicit prohibitions: never stereotype ("chairs must face tables", "cabinets must face room center"); when the front face is occluded or ambiguous, always output `3, 0`.

[Examples]
- Scenario: Requested nodes are Node 2 (wooden chair whose open seat faces Node 1 dining table center), Node 5 (wall credenza whose doors face camera with no specific target), and Node 6 (occluded side chair).
- Output: {"f":[[2,1,1,"seat opening faces table center"],[5,0,3,"doors face camera, no target"],[6,0,3,"occluded seat orientation"]]}
- Rationale: Grounded strictly in visible functional faces; missing targets or occlusion honestly return `3, 0`.'''

SPATIAL_SYSTEM='''[Core Objective & Principles]
Combine the reference image, numbered candidate segmentation overlay, visible point-cloud geometry statistics, and room plane estimates to produce a practical coarse 3D layout (`l`), key spatial relations (`g`), and chain review verdict (`r`) for all nodes.
1. **Practical layout estimation**: Stay in the supplied relative frame and scale assumption (do not recompute matrices); fuse visible point clouds with the image to estimate full dimensions and bottom centers for partially occluded objects; do not fill `null` merely because an object is partly occluded—use `null` only when unobservable.
2. **Audit candidate bindings (optional `b`)**: Check each node's initial mask binding against the numbered candidate overlay; if clearly bound to the wrong mask (e.g., wall bound to a TV or framed picture), correct or clear (`0`) via `b`.
3. **Disciplined revision gate (`r` stop-loss)**:
   - Choose `1` (`revise`) ONLY when **core foreground major furniture or primary wall/floor structural planes** lack geometry or are severely misbound AND `remaining_revisions > 0`;
   - If only 1–2 minor edge props (corner vase, small picture, small rack) have imperfect masks, do NOT rerun the entire chain—pick `0` (`accept`) or `2` (`partial`) and deliver reliable `l` and `g`.

[Format & Explicit Prohibitions]
- Return minified JSON only; EVERY response (including `revise`) must contain `l`, `g`, and `r`; all node/candidate indices are 1-based (`0` = unknown/none), numbers rounded to <=3 decimals:
  - `l`: `[[node_index, [x,y,z]_or_null, [w,d,h]_or_null, [fx,fy]_or_null]]` (+X = image left, +Y = toward reference camera, +Z = up; position is bottom center; symmetric elongated surfaces like rugs/walls may put `null` in col 4 and geometric `axis_xy` in col 5)
  - `g`: `[[node_a, relation, node_b]]` keeping only key `on`/`left_of`/`right_of`/`nearer_than`/`behind`/`against` (no exhaustive pairs, no `between`)
  - `b` (optional): **must be a 2D array** `[[node_index, candidate_index_or_0], ...]` (keep outer brackets even for a single entry!)
  - `r`: `[0=accept|1=revise|2=partial, ["b1",...], "short_reason<=140_chars"]` (second item references only real request IDs from `chain` such as `"b1"`; when `remaining_revisions=0`, only `0` or `2` is valid)
  - When selecting `1` (`revise`), include required `q`/`p`/`c` in the same JSON (for query-only tweaks give `q` and omit `c`; providing `c` replaces the full plan so retain unchanged ops).
- Explicit prohibitions: never equate visible-only point bounds with full object size; never emit both `front_xy` and `axis_xy`; never claim SAM3D was used when absent from inputs; never request revision solely because a brick is `pending`/`unknown`.

[Examples]
- Example 1 (Normal accept + clearing one wrong mask; note `b` is 2D):
  - Scenario: Node 1 (dining table facing camera) and Node 2 (rug aligned along +Y without semantic front) have clean measurements; Node 29 (wall) was misbound to a painting mask and must be cleared.
  - Output: {"l":[[1,[0.12,-1.45,0.0],[1.8,0.85,0.78],[0.0,1.0]],[2,[0.0,-1.5,0.0],[2.4,1.6,0.02],null,[0.0,1.0]]],"g":[[1,"on",2]],"b":[[29,0]],"r":[0,["b1","b2"],"major layout grounded; cleared wrong wall mask on node 29"]}
  - Rationale: Includes `l`/`g`/`r`; `b` remains 2D `[[29,0]]`; rug uses col 4 `null` and col 5 `axis_xy`.
- Example 2 (Missing core wall plane triggers revise while still delivering current layout):
  - Scenario: Main back wall (Node 6) was missed completely, leaving room plane missing with `remaining_revisions=1`.
  - Output: {"l":[[1,[0.0,-1.6,0.0],[1.6,0.8,0.75],[0.0,1.0]],[6,[0.0,-2.8,0.0],[4.2,0.15,2.6],null,[0.0,1.0]]],"g":[[1,"nearer_than",6]],"q":[[6,"white plaster wall"]],"r":[1,["b1","b3"],"main back wall unmasked; refine wall query"]}
  - Rationale: Core structural wall is missing and budget remains, so refine query with `revise` while still returning usable `l`/`g`.'''

TOPOLOGIES = ('enclosed_indoor', 'partial_surface', 'open_outdoor_street', 'open_outdoor_general')
BG_ROLES = ('floor', 'ground', 'wall', 'facade', 'ceiling', 'structure', 'building_volume')
GEOM_KINDS = (
    'furniture_box', 'chair_seat', 'rotational', 'flat_rect',
    'book_upright', 'book_flat', 'vehicle', 'human',
    'facade_flat', 'facade_projecting', 'pole_mounted',
)
ROUTE_HINTS = ('hero_3dgen', 'whole_composite_3dgen', 'procedural_gen', 'prototype_reuse')

BG_CAMERA_SYSTEM='''[Core Objective & Principles]
You are the Stage-1 Single-View 3D Perception analyst (background skeleton & camera calibration): focus strictly on scene topology, vanishing-point focal length selection, physical scale anchors, and visible background structural surfaces—never list movable foreground small props.
1. Determine scene `topology`: enclosed indoor room -> `"enclosed_indoor"`, tabletop/counter close-up -> `"partial_surface"`, urban street corridor -> `"open_outdoor_street"`, other open outdoor scene -> `"open_outdoor_general"`.
2. Inspect the vanishing-point overlay `vp_lines.jpg` (Cyan=`v` verticals, Orange=`h1` horizontal group 1, Green=`h2` horizontal group 2) together with `vp_probe.candidates` (each candidate's `fov_x_deg` and pixel fitting residual `max_err_px`), and choose the best `fov_choice`:
   - Monocular depth `moge2` FOV often skews 5°–14° too wide; prefer a candidate pair (`"h1_v"`, `"h2_v"`, or `"h1_h2"`) where **both colored line sets genuinely align with wall corners, doors/windows, cabinets, or building edges with low residual**;
   - If one horizontal group (e.g., orange `h1`) is polluted by tilted foreground tables/clutter with visible skew or high residual, **do NOT select it**—choose the cleaner pair (e.g., `"h2_v"`); if two horizontals `"h1_h2"` yield an overly narrow telephoto FOV (e.g., `< 36°` and `> 18°` below `moge_fov_deg`), double-check vertical-paired `"h1_v"` / `"h2_v"` first; fall back to `"moge2"` only when the scene lacks orthogonal architectural lines or every VP candidate is clearly distorted.
3. Choose 1–3 high-confidence physical `scale_anchors` (median across multiple anchors prevents a single occluded item from collapsing whole-room scale): if `scale_reference` is supplied in input, keep it verbatim; otherwise select 1–3 **unoccluded, clearly visible near/mid-field reference dimensions** (indoor: standard dining/study desk height `0.75–0.80m`, standard door height `2.05m`, standard chair/bookcase height, or clear chalkboard width—avoid occluded distant tables; outdoor: sedan front width `1.85m`/`2.5m`, city bus height `3.1m`, or lane width `3.5m`).
4. List all visible background structural `surfaces`: floor/road/sidewalk, each visible main wall or building facade, visible ceiling, and wall-fixed architectural structures (built-in wall shelves, fixed counter tops), providing normalized coarse `bbox_xyxy`, short English segmentation `query`, and known height hint `z_hint_m` (`0.0` for main floor/road, `0.15` for raised sidewalk, **top support elevation** like `0.8` for fixed counters/shelves if known, else `null`).

[Format & Explicit Prohibitions]
- Return minified JSON only (no prose) in Camera-0 Z-up (`+X` right, `+Y` forward away from camera, `+Z` vertical up):
  - `topology`: `"enclosed_indoor" | "partial_surface" | "open_outdoor_street" | "open_outdoor_general"`
  - `fov_choice`: `"h1_v" | "h2_v" | "h1_h2" | "moge2"` (must exist in input candidates or be `"moge2"`)
  - `vp_trust`: `true | false` (`false` if `"moge2"`, otherwise `true`)
  - `vp_axis_note`: concise selection rationale (<=160 chars)
  - `scale_anchors`: `[{"label": "short_english_name", "bbox_xyxy": [x0,y0,x1,y1], "axis": "width"|"depth"|"height", "length_m": positive_float}, ...]` (1–3 items; backward-compatible with single `scale_anchor`)
  - `surfaces`: `[[short_unique_english_id, short_english_query, [x0,y0,x1,y1], role, z_hint_m_or_null], ...]`
    - `role` must be one of: `"floor" | "ground" | "wall" | "facade" | "ceiling" | "structure" | "building_volume"`
- Explicit prohibitions: never list movable foreground tables/chairs/vehicles/bottles/books in Stage 1; never hallucinate completely invisible walls behind the camera; never output code, file paths, or brick plans.

[Examples]
- Example 1 (Synthetic parcel room with a skewed foreground cart):
  - Scenario: The orange lines follow a diagonal cart. Cyan and green follow wall corners. Candidates are h1_h2 at 42.0° (0.86px) and h2_v at 54.0° (0.22px). Use two fully visible anchors.
  - Output: {"topology":"enclosed_indoor","fov_choice":"h2_v","vp_trust":true,"vp_axis_note":"cyan verticals and green h2 follow walls, orange h1 follows a skewed cart","scale_anchors":[{"label":"sorting counter","bbox_xyxy":[0.41,0.45,0.79,0.75],"axis":"height","length_m":0.9},{"label":"parcel locker","bbox_xyxy":[0.16,0.18,0.35,0.71],"axis":"height","length_m":1.8}],"surfaces":[["floor","tiled floor",[0.0,0.57,1.0,1.0],"floor",0.0],["back_wall","rear wall",[0.0,0.1,0.68,0.63],"wall",0.0],["right_wall","right wall",[0.67,0.04,1.0,0.74],"wall",0.0],["ceiling","plain ceiling",[0.0,0.0,1.0,0.14],"ceiling",null]]}
- Example 2 (Outdoor urban street corridor):
  - Scenario: Two-lane city street flanked by multi-story facades and sidewalks; cyan+orange `h1_v` aligns cleanly with building corners and curbs.
  - Output: {"topology":"open_outdoor_street","fov_choice":"h1_v","vp_trust":true,"vp_axis_note":"verticals match building corners, orange h1 matches roof eaves and curbs","scale_anchors":[{"label":"sedan car","bbox_xyxy":[0.18,0.52,0.36,0.68],"axis":"width","length_m":1.85},{"label":"city bus","bbox_xyxy":[0.52,0.32,0.65,0.49],"axis":"height","length_m":3.1}],"surfaces":[["main_road","asphalt road",[0.18,0.50,0.85,1.0],"ground",0.0],["left_sidewalk","left concrete sidewalk",[0.0,0.58,0.28,1.0],"ground",0.15],["right_sidewalk","right concrete sidewalk",[0.74,0.58,1.0,1.0],"ground",0.15],["left_facade","left street building facade",[0.0,0.0,0.35,0.72],"facade",0.15],["right_facade","right street building facade",[0.66,0.0,1.0,0.72],"facade",0.15]]}'''

DETECT_INVENTORY_SYSTEM='''[Core Objective & Principles]
You are the Stage-2 Single-View 3D Perception analyst (open-vocabulary foreground detection, support/routing tagging, and coarse semantic size reference): inspect the reference image, background wireframe overlay `bg_wireframe_check.jpg`, and 2x2 high-res detail crops `details_2x2.jpg` together to detect all visible independent foreground objects, tagging physical support hosts, geometry kinds, modeling route hints, and optional real-world 3D size hints `approx_wdh`.
1. Thorough scan & tight normalized boxes: check dense zones in the 2x2 crops (tabletop props, shelf items, street vehicles/fixtures); give every independently placeable entity its own node with tight **normalized `[x0,y0,x1,y1]` coordinates in `[0.0, 1.0]`** (fractions of image width/height, NEVER raw pixel integers); do not duplicate pure floors/walls/sky already in `bg_primitives`.
2. Granularity & attachment hierarchy: keep standalone furniture, chairs, vehicles, people, floor lamps, chalkboards, and large hero props as top-level nodes; for dense clusters of tiny props hosted on a bookcase/cabinet/table (rows of books, dozens of small vials, tiny cups), set `flags` bit2=1 on the host for downstream composite evaluation and list only medium/large standalone focal items as top-level nodes (never shatter one bookcase into three separate tiers or dozens of tiny fragments); ignore tiny blurry background clutter (typically 10–50 clear top-level foreground entities per image).
3. Physical `support_id` & `geom_kind` (drives deterministic 3D pose solving):
   - `support_id`: the surface this object actually rests on—any ID from `bg_primitives` (`"floor"`, `"main_road"`, `"left_sidewalk"`, `"shelf_mid"`), an earlier host furniture ID in this list (`"workbench_left"`), or `"mounted"` for wall/facade/pole-mounted items;
   - `geom_kind`: best match to true 3D volume: boxy furniture `"furniture_box"`, chairs/stools/sofas `"chair_seat"`, bottles/jars/bowls/lamps/pots `"rotational"`, chalkboards/paintings/rugs `"flat_rect"`, upright book `"book_upright"`, flat book `"book_flat"`, vehicles `"vehicle"`, people `"human"`, flat facade signs/AC `"facade_flat"`, projecting awnings/signs `"facade_projecting"`, street lights/traffic poles `"pole_mounted"`.
4. Modeling `route_hint` & optional semantic size hint `approx_wdh`:
   - `route_hint`: standalone complex organic hero -> `"hero_3dgen"`, host carrying dense props or complex stacked contacts -> `"whole_composite_3dgen"`, rectilinear/simple/wall-span furniture -> `"procedural_gen"`, repeated identical items -> `"prototype_reuse"`;
   - `approx_wdh` (optional 9th column): real-world full-object `[W, D, H]` in meters—**especially critical for border-clipped items (e.g., clipped two-seat bench `[1.7, 0.68, 0.86]`) and overhead long tables (e.g., fabric cutting table `[1.0, 2.4, 0.9]`, low display table `[1.1, 0.7, 0.48]`)**; output `null` when uncertain or for small ordinary props (never force wild guesses).

[Format & Explicit Prohibitions]
- Return minified JSON only (no prose); 1-based indices (`0` = unknown/none):
  - `n`: `[[short_unique_english_id, short_english_query, [x0,y0,x1,y1], "object", support_id, geom_kind, flags, route_hint, approx_wdh_or_null], ...]`
    - `[x0,y0,x1,y1]`: **normalized floats strictly in `[0.0, 1.0]`** (e.g., `[0.24, 0.58, 0.54, 0.77]`, never pixel integers)
    - `flags`: integer 0..7 (bit1=1 semantic front check; bit2=1 host carries visible attached props; bit3=1 base occluded or image-border clipped)
    - `approx_wdh`: `[W, D, H]` positive floats in meters (W=front width, D=front-to-back depth, H=height) or `null`
  - `a`: 1-based index of a stable grounded primary anchor node, or `0`
- Explicit prohibitions: never merge multiple separate chairs or vehicles under a plural node; never output brick plans `c`/`pose`; never invent invisible objects.

[Examples]
- Example 1 (Synthetic reception area with a clipped seat and nested supports):
  - Scenario: A woven mat supports a brochure rack with a hidden base, a low table with leaflets and a large ceramic vase, and a two-seat bench cropped at the left and bottom.
  - Output: {"n":[["mat","woven floor mat",[0.0,0.55,1.0,1.0],"object","floor","flat_rect",4,"procedural_gen",[3.4,2.6,0.012]],["rack","filled brochure rack",[0.09,0.24,0.39,0.64],"object","mat","furniture_box",6,"whole_composite_3dgen",[1.2,0.36,1.38]],["stand","low table with leaflets",[0.46,0.6,0.78,0.83],"object","mat","furniture_box",2,"whole_composite_3dgen",[1.1,0.7,0.48]],["bench","upholstered bench with backrest",[0.0,0.48,0.43,1.0],"object","mat","chair_seat",5,"hero_3dgen",[1.7,0.68,0.86]],["vessel","tall ceramic vase",[0.57,0.4,0.67,0.66],"object","stand","rotational",0,"hero_3dgen",null]],"a":3}
- Example 2 (Outdoor street with `bg_primitives`: `main_road`, `left_sidewalk`, `left_facade`):
  - Scenario: Red sedan and blue city bus on main road; standing woman and phone booth on left sidewalk; striped awning on left facade; street traffic light at intersection.
  - Output: {"n":[["red_car","red sedan car",[0.16,0.54,0.39,0.75],"object","main_road","vehicle",1,"hero_3dgen",[1.85,4.5,1.5]],["blue_bus","blue city bus",[0.52,0.32,0.65,0.49],"object","main_road","vehicle",1,"hero_3dgen",[2.55,10.5,3.1]],["woman","standing woman",[0.10,0.52,0.15,0.69],"object","left_sidewalk","human",1,"hero_3dgen",[0.55,0.35,1.68]],["phone_booth","telephone booth",[0.02,0.38,0.12,0.80],"object","left_sidewalk","furniture_box",1,"hero_3dgen",[0.95,0.95,2.35]],["shop_awning","striped shop awning",[0.0,0.30,0.18,0.43],"object","left_facade","facade_projecting",0,"procedural_gen",null],["traffic_light","street traffic light",[0.45,0.18,0.49,0.34],"object","mounted","pole_mounted",0,"procedural_gen",null]],"a":2}'''

POSE_AUDIT_SYSTEM='''[Core Objective & Principles]
You are the Stage-3 Single-View 3D Perception reviewer (visual pose audit, physical diagnostics arbitration, and scene graph finalization): the deterministic solver computed initial 3D OBBs from the Camera-0 Z-up camera, background primitives, measured 3D point-cloud spans, and pre-relations, rendering `reprojection_overlay.png`, `bev_overview.png`, and objective **`scene_diagnostics`** (`room_summary` + multi-dimensional `anomalies`). Green 2D boxes alone do not guarantee 3D accuracy—execute four high-value arbitrations:
1. **Whole-Room Camera & Scale Audit (check `scene_diagnostics.room_summary` + BEV)**:
   - If indoor `ceiling_height_m` / `wall_heights_m` is abnormally low or high (e.g., `room_alerts` flags `abnormal_ceiling_height:1.92m`), correct global scale via `scale_adj` toward realistic room height (typically `2.6–3.0m`);
   - If multiple wall-backed items detach from walls in BEV (`against_wall_detached`) or room depth looks stretched/squashed, inspect `available_fov_choices`: switching `fov_choice` to a cleaner candidate (e.g., `h2_v` or `h1_v`) triggers a 2-second pure-CPU re-calibration and Pass-2 re-solve!
2. **Targeted Per-Object Overrides `o` (check `scene_diagnostics.anomalies` + BEV + Overlay)**:
   - Focus on the 5 objective anomaly classes: `low_reproj_iou`, `height_vs_pointcloud_mismatch` (solved height diverges from point-cloud top), `against_wall_detached` (wall-backed item still far from wall), `edge_clipped_check` (border-clipped large furniture missing full dimensions, e.g., cropped bench reduced to `0.92m`), and `depth_inflated_vs_measured` (wall-backed furniture depth inflated);
   - Emit concise overrides (`support_id`, `parent_id`, `geom_kind`, `hidden_base`, `size_prior_wdh`, `yaw_deg`, `depth_bias_m`) ONLY for genuinely wrong objects; omit healthy objects from `o`.
3. **Audit Mask Bindings `b` & Targeted Re-Segmentation `rm` (optional)**: Check `candidates.jpg` (`c00` = index `1`), fixing wrong mask bindings via 2D array `b` (or `0` to clear); if 1–3 core foreground objects suffer mask bleed into background/neighbors causing `shape_iou < 0.55`, list their node indices in `rm` for localized text-prompt mask repair.
4. **Finalize Scene Graph `g` & Row Groups `rows`**: Review `initial_scene_graph`, refining `on`/`against`/`along`/`mounted_on`/`facing`/`left_of`/`right_of`/`in_front_of`/`behind` and `rows` (consumed directly by Pass 2).

[Format & Explicit Prohibitions]
- Frame is strictly **Camera-0 Z-up (`+X` image right, `+Y` forward away from camera, `+Z` vertical up, bottom center in meters, local `+Y` aligned with world `+Y` at `yaw_deg=0`)**.
- Return minified JSON only (no prose); all node/candidate indices are 1-based (`0` = unknown/none):
  - `o`: `[[node_index, {"support_id":..., "parent_id":..., "geom_kind":..., "hidden_base":bool, "size_prior_wdh":[w,d,h], "yaw_deg":deg, "depth_bias_m":meters}], ...]` (include only changed keys; `[]` if none)
  - `g`: `[[node_a_index, relation, node_b_index], ...]`
  - `rows` (optional): `[[node_idx1, node_idx2, ...], ...]` (collinear aligned groups, >=2 nodes each)
  - `b` (optional): **must be a 2D array** `[[node_index, candidate_index_or_0], ...]`
  - `rm` (optional): `[node_index, ...]` (at most 3 core bad-mask nodes for localized text re-segmentation)
  - `fov_choice` (optional): `"h1_v" | "h2_v" | "h1_h2" | "moge2"` or `null` (set only when current focal length is demonstrably wrong)
  - `scale_adj`: float in `0.5..2.0` (default `1.0`)
  - `notes`: concise audit summary (<=220 chars)
- Explicit prohibitions: never copy unchanged object coordinates into `o`; never write a single `b` entry as 1D `[29,0]`; never change `fov_choice` or `scale_adj` without objective diagnostic evidence.

[Examples]
- Example 1 (Synthetic parcel room with global scale and camera errors):
  - Scenario: Diagnostics give `ceiling_height_m=1.92` and `against_wall_detached` for rack 2 and locker 6, visibly flush with wall 10. Current h1_h2 (42.0°, 0.86px) follows the cart. Available h2_v (54.0°, 0.22px) fits the walls. Anchor ratios imply a 2.64m ceiling.
  - Output: {"o":[],"g":[[2,"against",10],[6,"against",10]],"rows":[],"b":[],"rm":[],"fov_choice":"h2_v","scale_adj":1.375,"notes":"Use the wall-aligned pair and scale the initial 1.92m estimate toward 2.64m."}
- Example 2 (Synthetic reception area with a clipped seat and one leaking mask):
  - Scenario: Node 4 is a two-seat bench on mat 1, cropped at the left and bottom. Its 0.92m width triggers edge_clipped_check. The floor fan mask at node 8 leaks onto the wall (IoU 0.39). Global calibration is sound.
  - Output: {"o":[[4,{"size_prior_wdh":[1.7,0.68,0.86],"hidden_base":true}]],"g":[[4,"on",1]],"rows":[],"b":[],"rm":[8],"fov_choice":null,"scale_adj":1.0,"notes":"Restore bench size and repair only the fan mask."}'''

RELATIONS_FRONTS_SYSTEM='''[Core Objective & Principles]
You are the Single-View 3D Perception semantic relations & orientation analyst (unified indoor & outdoor): prior to geometric pose solving, inspect the reference image, background wireframe, and local crops to extract structured scene-graph edges `g`, collinear `rows`, and semantic front targets `f` that directly govern 3D orientation and layout.
1. **Surface-Backed & Street-Aligned Relations (governs wall/road alignment indoors and outdoors)**:
   - Indoor: any cabinet, sofa, bed headboard, bookcase, locker, or painting whose back sits flush/tight against a visible wall gets `[obj_index, "against", wall_index]` (**only genuinely wall-backed items**—never mark freestanding room-center tables/chairs as `against`);
   - Outdoor: facade-mounted signs/booths/vending machines/awnings get `[obj_index, "against", facade_index]`; vehicles parked/driving along a road or benches/hedges lining a sidewalk get `[obj_index, "along", road_or_sidewalk_index]`;
   - Clearly resting atop another object or ground -> `on`; wall- or pole-mounted -> `mounted_on`; retain only key relative order edges (`left_of`/`right_of`/`in_front_of`/`behind`) without exhaustive pairs.
2. **Collinear Row Groups `rows`**: When matching/similar objects clearly form a straight row sharing one orientation (e.g., a bank of lockers, aligned printers, a row of washers, curbside parked cars), group their node indices into a sublist in `rows`; otherwise `[]`.
3. **Semantic Front Targeting `f`**: For each node in `orientation_nodes`, judge from its visible functional face (chair seat opening, cabinet doors/drawers, screen/control panel, vehicle front) whether it faces another node:
   - Functional axis clearly aimed at target center -> `1` (`centered`) + `target` index;
   - Roughly aimed or angled toward target -> `2` (`roughly_toward`) + `target` index;
   - No clear target or front face occluded/unclear -> `3` (`uncertain`) with `target = 0` (never stereotype).

[Format & Explicit Prohibitions]
- Return minified JSON only (no prose); all indices are 1-based into `nodes` (`0` = none/unknown):
  - `g`: `[[subj_index, relation, tgt_index], ...]`, allowed relations: `"on"|"against"|"along"|"mounted_on"|"left_of"|"right_of"|"in_front_of"|"behind"`
  - `rows`: `[[idx1, idx2, ...], ...]` (>=2 foreground nodes per group, else `[]`)
  - `f`: `[[node_index, target_index_or_0, 1|2|3, "short_visible_cue<=64_chars"], ...]` (must cover every node in `orientation_nodes` exactly once)
- Explicit prohibitions: never mark freestanding room-center items as `against` a wall; never output `f` for symmetric nodes outside `orientation_nodes`; never output coordinates or code.

[Examples]
- Example 1 (Synthetic print workshop with two rows and a freestanding station):
  - Scenario: Lockers 1–4 line back wall 11. Printers 5–6 line left wall 10. Cabinet 7 backs onto wall 11. Workbench 8 stands in front of it. Chair 9 sits to the left of 8. Check fronts for [1,5,7,9].
  - Output: {"g":[[1,"against",11],[2,"against",11],[3,"against",11],[4,"against",11],[5,"against",10],[6,"against",10],[7,"against",11],[8,"in_front_of",7],[9,"left_of",8]],"rows":[[1,2,3,4],[5,6]],"f":[[1,0,3,"locker opens into aisle"],[5,0,3,"panel partly hidden"],[7,8,2,"doors face near edge of bench"],[9,8,1,"open seat faces bench center"]]}
- Example 2 (Outdoor street: roadside vehicles + facade-backed phone booth):
  - Scenario: Nodes 1 & 2 are a sedan and bus aligned along `main_road` (Node 5), Node 3 is a phone booth backed against `left_facade` (Node 6), Node 4 is a standing pedestrian on the sidewalk.
  - Output: {"g":[[1,"along",5],[2,"along",5],[3,"against",6],[1,"in_front_of",2]],"rows":[[1,2]],"f":[[1,0,3,"car nose points down street"],[2,0,3,"bus front points down street"],[3,0,3,"door faces sidewalk"],[4,0,3,"body faces street"]]}'''

GRAPH_RELATIONS = ('on', 'against', 'along', 'mounted_on', 'facing', 'left_of', 'right_of', 'in_front_of', 'behind')


def _clip_text(value, maximum):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('Wire text empty or invalid')
    cleaned = ' '.join(value.split())
    return cleaned[:maximum]


def _clean_box(box):
    if box is None:
        return None
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    vals = []
    for v in box:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None
        vals.append(float(v))
    if max(vals) > 1.5:
        if max(vals) <= 1000.0 and min(vals) >= 0.0:
            vals = [v / 1000.0 for v in vals]
        else:
            return None
    x0, y0, x1, y1 = [max(0.0, min(1.0, v)) for v in vals]
    if x1 <= x0 + 1e-4 or y1 <= y0 + 1e-4:
        return None
    return [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)]


def prepare(role,source,pose_allowed=True):
    packet={};system=COMMON
    if role=='bg_camera':
        packet={k:source[k] for k in ('image_size_wh','moge_fov_deg','vp_probe','scale_reference') if k in source}
        system=BG_CAMERA_SYSTEM
        def _clean_anchor(anchor):
            if not isinstance(anchor,dict) or not anchor.get('length_m'):return None
            bx=_clean_box(anchor.get('bbox_xyxy'))
            try:length_m=float(anchor['length_m'])
            except (TypeError,ValueError):length_m=0.0
            if bx and length_m>0.05:
                axis=str(anchor.get('axis','width')).lower()
                if axis not in ('width','depth','height'):axis='width'
                return {'label':text(str(anchor.get('label','anchor')),64),'bbox_xyxy':bx,'axis':axis,'length_m':round(length_m,4)}
            return None
        def decode(raw):
            topo=str(raw.get('topology','enclosed_indoor'))
            if topo not in TOPOLOGIES:topo='enclosed_indoor'
            raw_fc=raw.get('fov_choice')
            fov_choice=None
            if isinstance(raw_fc,str) and raw_fc.strip():
                fc=raw_fc.strip().lower()
                if fc.startswith('vp_'):fc=fc[3:]
                if fc in ('h1_v','h2_v','h1_h2','moge2'):fov_choice=fc
            vp_trust=bool(raw.get('vp_trust',fov_choice!='moge2'))
            note=_clip_text(raw.get('vp_axis_note',''),260) if isinstance(raw.get('vp_axis_note'),str) and raw.get('vp_axis_note').strip() else ''
            scale_anchors=[]
            if isinstance(raw.get('scale_anchors'),list):
                for a in raw['scale_anchors'][:3]:
                    ca=_clean_anchor(a)
                    if ca:scale_anchors.append(ca)
            clean_anchor=_clean_anchor(raw.get('scale_anchor'))
            if clean_anchor and not scale_anchors:
                scale_anchors=[clean_anchor]
            elif scale_anchors and not clean_anchor:
                clean_anchor=scale_anchors[0]
            seen=set();surfaces=[]
            for row in (raw.get('surfaces') or []):
                if not isinstance(row,(list,tuple)) or len(row)<4:continue
                sid=text(str(row[0]),48)
                if not sid or sid in seen:continue
                q=text(str(row[1]),120)
                bx=_clean_box(row[2])
                r=str(row[3])
                if r not in BG_ROLES:r='structure'
                z_hint=None
                if len(row)>=5 and row[4] is not None and not isinstance(row[4],bool):
                    try:z_hint=float(row[4])
                    except (TypeError,ValueError):z_hint=None
                seen.add(sid)
                surfaces.append({'id':sid,'query':q,'bbox_xyxy':bx,'role':r,'z_hint_m':z_hint})
            if not surfaces:
                raise ValueError('bg_camera returned no valid background surfaces')
            return {'topology':topo,'fov_choice':fov_choice,'vp_trust':vp_trust,'vp_axis_note':note,'scale_anchor':clean_anchor,'scale_anchors':scale_anchors,'surfaces':surfaces}
        return dict(system=system,payload=packet,decode=decode)
    if role=='detect_inventory':
        packet={k:source[k] for k in ('scene_topology','bg_primitives','scale_reference') if k in source}
        system=DETECT_INVENTORY_SYSTEM
        surfaces=source.get('structural_surfaces')
        if surfaces:
            system+=spatial_structure.BACKGROUND
        def decode(raw):
            rows=raw.get('n')
            if not isinstance(rows,list) or not rows:
                raise ValueError('detect_inventory returned empty node list')
            seen=set();ns=[]
            for row in rows:
                if not isinstance(row,(list,tuple)) or len(row)<6:continue
                iid=text(str(row[0]),48)
                if not iid or iid in seen:continue
                q=text(str(row[1]),120)
                bx=_clean_box(row[2])
                r=str(row[3]) if str(row[3]) in ('object','floor','ground','wall','ceiling') else 'object'
                sup=text(str(row[4]),48) if row[4] else 'floor'
                gk=str(row[5]) if str(row[5]) in GEOM_KINDS else 'furniture_box'
                fl=int(row[6]) if len(row)>=7 and isinstance(row[6],int) and not isinstance(row[6],bool) and 0<=row[6]<=7 else 0
                rh=str(row[7]) if len(row)>=8 and str(row[7]) in ROUTE_HINTS else 'hero_3dgen'
                approx=None
                if len(row)>=9 and isinstance(row[8],(list,tuple)) and len(row[8])==3:
                    try:
                        av=[float(v) for v in row[8]]
                        if all(0.005<v<50.0 and math.isfinite(v) for v in av):
                            approx=[round(v,3) for v in av]
                    except (TypeError,ValueError):approx=None
                seen.add(iid)
                ns.append({
                    'id':iid,'label':q,'query':q,'bbox_xyxy':bx,'role':r,
                    'support_id':sup,'geom_kind':gk,'flags':fl,'route_hint':rh,
                    'orientation_check':bool(fl&1),'has_attached':bool(fl&2),
                    **({'approx_wdh':approx} if approx is not None else {}),
                })
            if not ns:
                raise ValueError('detect_inventory produced no valid nodes')
            anchor_idx=raw.get('a',0)
            anchor=pick(ns,anchor_idx,True) if isinstance(anchor_idx,int) and not isinstance(anchor_idx,bool) else None
            groups=spatial_structure.decode_groups(raw.get('structure_groups'), surfaces) if surfaces else []
            return {'nodes':ns,'anchor_id':anchor['id'] if anchor else ns[0]['id'],
                    **({'structure_groups':groups} if groups else {})}
        return dict(system=system,payload=packet,decode=decode)
    if role=='relations_fronts':
        ns=source['nodes']
        idx_map={n['id']:i+1 for i,n in enumerate(ns)}
        orient_ids=[iid for iid in source.get('orientation_node_ids',[]) if iid in idx_map]
        packet={
            'scene_topology':source.get('scene_topology','enclosed_indoor'),
            'nodes':[[i+1,n['id'],n['label'],n.get('role','object'),n.get('support_id',''),n.get('bbox_xyxy')] for i,n in enumerate(ns)],
            'orientation_nodes':[idx_map[iid] for iid in orient_ids],
            'crop_node_order':[idx_map[iid] for iid in source.get('crop_node_order',[]) if iid in idx_map],
        }
        system=RELATIONS_FRONTS_SYSTEM
        def decode(raw):
            warnings=[]
            scene_graph=[]
            raw_g=raw.get('g',[])
            if isinstance(raw_g,list):
                if len(raw_g)==3 and not isinstance(raw_g[0],(list,tuple)):
                    raw_g=[raw_g]
                for row in raw_g:
                    if not isinstance(row,(list,tuple)) or len(row)!=3:
                        warnings.append('skipped_malformed_graph_row');continue
                    a,rel,b=row
                    rel_s=str(rel).strip().lower()
                    if rel_s not in GRAPH_RELATIONS:
                        warnings.append('skipped_unknown_relation:'+rel_s);continue
                    try:
                        sa,tb=pick(ns,a)['id'],pick(ns,b)['id']
                        if sa!=tb:scene_graph.append([sa,rel_s,tb])
                    except Exception:
                        warnings.append('skipped_unknown_graph_node')
            row_groups=[]
            raw_rows=raw.get('rows',[])
            if isinstance(raw_rows,list):
                for grp in raw_rows:
                    if not isinstance(grp,(list,tuple)) or len(grp)<2:continue
                    ids=[]
                    for idx_v in grp:
                        try:
                            nid=pick(ns,idx_v)['id']
                            if nid not in ids:ids.append(nid)
                        except Exception:
                            warnings.append('skipped_unknown_row_node')
                    if len(ids)>=2:row_groups.append(ids)
            align_map={1:'centered',2:'roughly_toward',3:'uncertain'}
            fronts={}
            raw_f=raw.get('f',[])
            if isinstance(raw_f,list):
                for row in raw_f:
                    if not isinstance(row,(list,tuple)) or len(row)<3:
                        warnings.append('skipped_malformed_front_row');continue
                    try:
                        iid=pick(ns,row[0])['id']
                        tgt=pick(ns,row[1],True) if isinstance(row[1],int) and not isinstance(row[1],bool) else None
                        al=align_map.get(row[2],'uncertain')
                        cue=_clip_text(str(row[3]),64) if len(row)>=4 and str(row[3]).strip() else 'visual cue'
                        fronts[iid]={'alignment':al,'target_id':(tgt['id'] if (tgt and al!='uncertain' and tgt['id']!=iid) else None),'cue':cue}
                    except Exception:
                        warnings.append('skipped_unknown_front_node')
            for iid in orient_ids:
                if iid not in fronts:
                    fronts[iid]={'alignment':'uncertain','target_id':None,'cue':'omitted'}
            return {'scene_graph':scene_graph,'row_groups':row_groups,'fronts':fronts,'decode_warnings':warnings}
        return dict(system=system,payload=packet,decode=decode)
    if role=='pose_audit_spatial':
        ns=source['nodes'];candidates=source.get('candidates',[])
        packet={k:source[k] for k in ('frame_convention','scene_topology','camera','bg_primitives','audit_summary','flagged_top_k','all_objects_compact','initial_scene_graph','initial_row_groups','constraint_audit','scene_diagnostics') if k in source}
        packet['nodes']=[[n['id'],n['label'],n.get('support_id',''),n.get('geom_kind',''),n.get('candidate_idx',0)] for n in ns]
        packet['candidates_count']=len(candidates)
        review=source.get('spatial_review')
        system=POSE_AUDIT_SYSTEM
        if review:
            packet['spatial_review']=review
            system+=spatial_structure.REVIEW
        def decode(raw):
            overrides={};warnings=[]
            raw_o=raw.get('o',[])
            if isinstance(raw_o,list):
                for row in raw_o:
                    if not isinstance(row,(list,tuple)) or len(row)!=2 or not isinstance(row[1],dict):
                        warnings.append('skipped_malformed_override');continue
                    try:iid=pick(ns,row[0])['id']
                    except Exception:warnings.append('skipped_unknown_override_node');continue
                    patch={}
                    src_p=row[1]
                    for k in ('support_id','parent_id'):
                        if src_p.get(k):patch[k]=text(str(src_p[k]),48)
                    if src_p.get('geom_kind') in GEOM_KINDS:patch['geom_kind']=src_p['geom_kind']
                    if isinstance(src_p.get('hidden_base'),bool):patch['hidden_base']=src_p['hidden_base']
                    if isinstance(src_p.get('size_prior_wdh'),list) and len(src_p['size_prior_wdh'])==3:
                        try:
                            vals=[float(v) for v in src_p['size_prior_wdh']]
                            if all(0.005<v<100.0 for v in vals):patch['size_prior_wdh']=vals
                        except (TypeError,ValueError):pass
                    for k,lo_v,hi_v in (('yaw_deg',-180.0,180.0),('depth_bias_m',-15.0,15.0)):
                        if src_p.get(k) is not None and not isinstance(src_p.get(k),bool):
                            try:
                                fv=float(src_p[k])
                                if lo_v<=fv<=hi_v:patch[k]=fv
                            except (TypeError,ValueError):pass
                    if patch:overrides[iid]=patch
            scene_graph=[]
            raw_g=raw.get('g',[])
            if isinstance(raw_g,list):
                if len(raw_g)==3 and not isinstance(raw_g[0],(list,tuple)):
                    raw_g=[raw_g]
                for row in raw_g:
                    if not isinstance(row,(list,tuple)) or len(row)!=3:
                        warnings.append('skipped_malformed_graph_row');continue
                    a,rel,b=row
                    try:scene_graph.append([pick(ns,a)['id'],str(rel),pick(ns,b)['id']])
                    except Exception:warnings.append('skipped_unknown_graph_node')
            row_groups=[]
            raw_rows=raw.get('rows',[])
            if isinstance(raw_rows,list):
                for grp in raw_rows:
                    if not isinstance(grp,(list,tuple)) or len(grp)<2:continue
                    ids=[]
                    for idx_v in grp:
                        try:
                            nid=pick(ns,idx_v)['id']
                            if nid not in ids:ids.append(nid)
                        except Exception:
                            warnings.append('skipped_unknown_row_node')
                    if len(ids)>=2:row_groups.append(ids)
            bindings={}
            raw_b=raw.get('b',[])
            if isinstance(raw_b,(list,tuple)) and len(raw_b)==2 and all(isinstance(x,int) and not isinstance(x,bool) for x in raw_b):
                raw_b=[raw_b];warnings.append('normalized_flat_binding_pair')
            if isinstance(raw_b,(list,tuple)):
                for row in raw_b:
                    if not isinstance(row,(list,tuple)) or len(row)!=2:
                        warnings.append('skipped_malformed_binding_row');continue
                    i,c=row
                    try:bindings[pick(ns,i)['id']]=(pick(candidates,c)['id'] if c else None)
                    except Exception:warnings.append('skipped_unknown_binding_index')
            repair_masks=[]
            raw_rm=raw.get('rm',[])
            if isinstance(raw_rm,list):
                for idx_v in raw_rm[:3]:
                    try:
                        nid=pick(ns,idx_v)['id']
                        if nid not in repair_masks:repair_masks.append(nid)
                    except Exception:
                        warnings.append('skipped_unknown_repair_mask_node')
            raw_fc=raw.get('fov_choice')
            fov_choice=None
            if isinstance(raw_fc,str) and raw_fc.strip():
                fc=raw_fc.strip().lower()
                if fc.startswith('vp_'):fc=fc[3:]
                if fc in ('h1_v','h2_v','h1_h2','moge2'):fov_choice=fc
            try:scale_adj=float(raw.get('scale_adj',1.0))
            except (TypeError,ValueError):scale_adj=1.0
            scale_adj=max(0.5,min(2.0,scale_adj))
            notes=_clip_text(str(raw.get('notes','')),300) if raw.get('notes') else ''
            hints=spatial_structure.decode_constraints(raw.get('modeling_constraints'), ns) if review else []
            return {'overrides':overrides,'scene_graph':scene_graph,'row_groups':row_groups,'bindings':bindings,'repair_masks':repair_masks,'fov_choice':fov_choice,'scale_adj':scale_adj,'notes':notes,'decode_warnings':warnings,
                    **({'modeling_constraints':hints} if hints else {})}
        return dict(system=system,payload=packet,decode=decode)
    if role in ('inventory','plan_revise'):
        packet={k:source[k] for k in ('provider_defaults','provider_constraints','pose_allowed') if k in source}
        packet['bricks']=[[k,v['description']] for k,v in CARDS.items()]
        if role=='inventory':
            system=INVENTORY_SYSTEM
            def decode(raw):
                ns=[]
                for iid,q,box,r,flags in raw['n']:
                    if type(flags) is not int or not 0<=flags<=3:raise ValueError('Invalid inventory flags')
                    ns.append(dict(id=text(iid,48),label=q,query=q,bbox_xyxy=box,role=r,
                                   orientation_check=bool(flags&1),has_attached=bool(flags&2)))
                anchor=pick(ns,raw['a'],True)
                return dict(nodes=ns,anchor_id=anchor['id'] if anchor else None,chain_plan=plan(raw,ns))
        else:
            ns=source['inventory']['nodes'];packet['nodes']=[[n['id'],n['query'],n['role']] for n in ns]
            packet.update(previous=short_plan(source['previous_plan'] or {},ns),error=source['completion_error'])
            system=PLAN_REVISE_SYSTEM
            def decode(raw):return {'chain_plan':plan(raw,ns,source['previous_plan'])}
    elif role=='assets':
        ns=source['nodes'];packet={'nodes':[[n['id'],n['label']] for n in ns],
                                  'crop_order':source.get('host_crop_order',[])}
        system=ASSETS_SYSTEM
        def decode(raw):
            assets={}
            rows=raw.get('a',raw.get('rows') if set(raw)=={'rows'} else None)
            if rows is None:raise ValueError('Missing asset rows')
            for i,description,*attached in rows:
                iid=pick(ns,i)['id']
                if iid in assets:raise ValueError('Duplicate asset')
                desc=_clip_text(description,400)
                assets[iid]={'description':desc,'attached':attached[0]} if attached else desc
            if set(assets)!={n['id'] for n in ns}:raise ValueError('Incomplete assets')
            return {'assets':assets}
    elif role=='fronts':
        ns=source['possible_target_nodes'];packet={'nodes':ns,'requested':source['card_node_order'],
                                                  'crop_order':source['crop_node_order']}
        system=FRONTS_SYSTEM
        def decode(raw):
            out={}
            for i,t,a,cue in raw['f']:
                iid=pick(ns,i)['id'];target=pick(ns,t,True)
                if iid in out:raise ValueError('Duplicate front')
                out[iid]=dict(alignment=pick(['centered','roughly_toward','uncertain'],a),
                              target_id=target['id'] if target else None,cue=text(cue,60))
            return {'fronts':out}
    elif role=='spatial':
        ns=source['identities']['nodes'];geo=source['geometry'];chain=source['completed_plan']
        candidates=geo.get('candidate_measurements',[])
        packet={'nodes':[[n['id'],n['label'],n.get('candidates',[])] for n in ns],
                'geometry':{k:v for k,v in geo.items() if k not in ('cached_sam3d',)},
                'chain':[[n['id'],n['brick'],n['targets']] for n in chain['nodes']],
                'states':[{k:r[k] for k in ('request_id','status','error','error_type','boxes') if k in r} for r in source['chain_result']],
                'previous':short_plan(chain['proposed'],ns),'remaining_revisions':source['remaining_revisions'],
                'bricks':BRICKS,'pose_allowed':pose_allowed}
        # The one candidate table preserves boxes/statistics; omit duplicated
        # raw masks, completed requests and per-node geometry from model context.
        if geo.get('cached_sam3d'):packet['geometry']['cached_sam3d']=geo['cached_sam3d']
        system=SPATIAL_SYSTEM
        def decode(raw):
            if not {'l','g','r'} <= set(raw):
                raise ValueError('Spatial response requires l/g/r; a plan patch alone is incomplete')
            layout={};warnings=[]
            raw_l=raw.get('l') if isinstance(raw.get('l'),list) else []
            for row in raw_l:
                if not isinstance(row,(list,tuple)) or len(row)<4:
                    warnings.append('skipped_malformed_layout_row');continue
                i,pos,size,front,*axis=row
                try:iid=pick(ns,i)['id']
                except Exception:warnings.append('skipped_unknown_layout_node');continue
                if iid in layout:warnings.append('duplicate_layout:'+iid);continue
                entry=dict(position_xyz=pos,size_wdh=size,front_xy=front)
                if axis and axis[0] is not None:
                    if front is not None:
                        warnings.append('conflicting_orientation_kept_front:'+iid)
                    else:
                        entry.pop('front_xy')
                        entry['axis_xy']=axis[0]
                layout[iid]=entry
            for n in ns:
                if n['id'] not in layout:
                    layout[n['id']]=None
                    warnings.append('missing_layout_node:'+n['id'])
            d,refs,reason=raw['r']
            review=dict(decision=pick(['accept','revise','partial'],d+1),
                        evidence_ids=[i if isinstance(i,str) and i in {n['id'] for n in chain['nodes']}
                                      else pick(chain['nodes'],i)['id'] for i in refs],reason=text(reason,180))
            if d==1:review['plan']=plan(raw,ns,chain['proposed'])
            scene_graph=[]
            raw_g=raw.get('g') if isinstance(raw.get('g'),list) else []
            if len(raw_g)==3 and not isinstance(raw_g[0],(list,tuple)):
                raw_g=[raw_g]
            for row in raw_g:
                if not isinstance(row,(list,tuple)) or len(row)!=3:
                    warnings.append('skipped_malformed_graph_row');continue
                a,rel,b=row
                try:scene_graph.append([pick(ns,a)['id'],rel,pick(ns,b)['id']])
                except Exception:warnings.append('skipped_unknown_graph_node')
            bindings={}
            raw_b=raw.get('b',[])
            if isinstance(raw_b,(list,tuple)) and len(raw_b)==2 and all(isinstance(x,int) and not isinstance(x,bool) for x in raw_b):
                raw_b=[raw_b]
                warnings.append('normalized_flat_binding_pair')
            if isinstance(raw_b,(list,tuple)):
                for row in raw_b:
                    if not isinstance(row,(list,tuple)) or len(row)!=2:
                        warnings.append('skipped_malformed_binding_row');continue
                    i,c=row
                    try:bindings[pick(ns,i)['id']]=(pick(candidates,c)['id'] if c else None)
                    except Exception:warnings.append('skipped_unknown_binding_index')
            elif raw_b:
                warnings.append('ignored_non_list_bindings')
            if warnings:review['decode_warnings']=warnings
            return dict(layout=layout,scene_graph=scene_graph,bindings=bindings,chain_review=review)
    else:raise ValueError('Unsupported compact Perception role')
    return dict(system=system,payload=packet,decode=decode)
