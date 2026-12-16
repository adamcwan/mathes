"""Public MCP surface. No old main-loop tool catalog or hidden dispatch dependency."""
from __future__ import annotations
import argparse
import base64
import json
import mimetypes
import os
import asyncio
import functools
from pathlib import Path
from typing import Literal
from mcp.server.fastmcp import FastMCP
from mcp.types import TextContent, ImageContent
from pydantic import BaseModel, ConfigDict, Field, field_validator
from native3d.modeling.blender import BlenderEngine
from native3d.modeling.cameras import CameraRequest
from .service import SceneService
from .specialists import Specialists
from native3d.runtime.storage import read
from native3d.modeling.scene_contract import AssetBinding,VerificationBinding
from native3d.runtime.transport.delivery import project, DeliverySession
from native3d.runtime.execution import cancel_event
from threading import Event

PROJECT=Path(__file__).resolve().parents[1]


class DecompositionItem(BaseModel):
    instance_id: str | None = Field(default=None,pattern=r'^[A-Za-z0-9_-]{1,100}$')
    source_revision: str | None = Field(default=None,pattern=r'^R[0-9a-f]{32}$')
    model_config=ConfigDict(extra='forbid')
    asset_id: str = Field(pattern=r'^[A-Za-z0-9_-]{1,80}$')


class AssetItem(BaseModel):
    model_config=ConfigDict(extra='forbid')
    asset_id: str = Field(pattern=r'^[A-Za-z0-9_-]{1,80}$')
    description: str
    size_wdh: tuple[float,float,float]
    idempotency_key: str
    strategy: Literal['3d_gen'] = '3d_gen'
    reference_image_uri: str | None = None
    repair_of: str | None = Field(default=None, description='Optional previous Creator job or asset ID for quality correction; describe the defect and target in description.')
    required_parts: list[str] = Field(default_factory=list)

    @field_validator('size_wdh')
    @classmethod
    def positive_size(cls,value):
        if any(not 0<x<10000 for x in value):raise ValueError('size_wdh must contain positive finite metres')
        return value

class AssetReview(BaseModel):
    model_config=ConfigDict(extra='forbid')
    job_id:str
    action:Literal['accept','cancel']


class AssistedAssetItem(BaseModel):
    """Generation identity and intent; world layout is deliberately absent."""
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    asset_id:str=Field(pattern=r'^[A-Za-z0-9_-]{1,80}$')
    description:str
    idempotency_key:str
    size_wdh:tuple[float,float,float]|None=None
    reference_image_uri:str|None=None
    repair_of:str|None=Field(default=None, description='Optional previous Creator job or asset ID; description explains the defect and correction target.')
    members:list[str]=Field(default_factory=list)
    required_parts:list[str]=Field(default_factory=list)
    strategy:Literal['3d_gen']='3d_gen'

    @field_validator('size_wdh')
    @classmethod
    def positive_size(cls,value):
        if value is not None and any(not 0<x<10000 for x in value):raise ValueError('Positive finite dimensions required')
        return value

class CreatorRoute(BaseModel):
    model_config=ConfigDict(extra='forbid')
    input_mode:Literal['clean','direct','refine_mask','text']|None=None
    refine:bool|None=None
    mesh_provider:Literal['hunyuan3d','trellis','triposr','http_mesh']|None=None
    mask_path:str|None=None
    locked_fields:list[Literal['input_mode','refine','mesh_provider','mask_path']]|None=None


class RoutedAssetItem(AssistedAssetItem):
    creator_route:CreatorRoute|None=None


class AssetImport(BaseModel):
    model_config=ConfigDict(extra='forbid')
    job_id:str
    placement:dict|None=None
    target_size_wdh:tuple[float,float,float]|None=None
    fit_mode:Literal['uniform_width','axis_wdh']|None=None
    fit_to_plan_size:bool|None=None
    pending_front_yaw_deg:float|None=None


def content(result,detail='summary',include_images=True,operation=None,session=None,force_images=False):
    result=project(result,detail,operation=operation)
    from native3d.runtime.transport.wire import transport_content
    return transport_content(result,operation=operation,include_images=include_images,session=session,
                             force_images=force_images or detail=='full')


def build_server(service):
    from native3d.runtime.transport.wire import ToolJournal
    journal=ToolJournal(service.runs_root)
    delivery_session=DeliverySession()
    def deliver(result,**kwargs):
        return content(result,session=delivery_session,**kwargs)
    native=getattr(service.specialists,'config',{}).get('specialist_execution')=='host_native'
    from native3d.runtime.profiles import enabled
    assisted=enabled(service)
    assisted_role=os.environ.get('NATIVE3D_TOOL_ROLE','host') if assisted else None
    if assisted_role not in (None,'host','perception'):raise ValueError('Unknown assisted tool role')
    api_verifier=getattr(service.specialists,'config',{}).get('verification',{}).get('mode')=='api_fixed'
    mathes=getattr(service.specialists,'config',{}).get('verification',{}).get('compact',{}).get('advisor_mode')=='mathes_v1'
    mcp=FastMCP('native-agent-3d',instructions=(
        'Read the installed agentic-3d-reconstruction skill. Use reference node IDs for actual instance tags. '
        'Creator uses configured providers. '+('Verifier returns unified Top6 with batch suggestions. ' if mathes else 'Verifier returns at most 6 visual and 4 numerical problems. ')+
        'The service never edits the working scene.'))
    fine_grained=assisted_role=='host' and getattr(service.specialists,'config',{}).get('decomposition',{}).get('enabled',False)
    def tool(fn):
        if assisted:
            allowed=({'initialize','get_context','create_asset_batch','get_asset_batch','await_asset_batch','manage_asset',
                     'verify_scene','read_artifact','finish','get_runtime_status','fit_camera','fit_lighting'} if assisted_role=='host' else
                     {'begin_perception','review_perception','inspect_reference_batch','get_specialist_task','submit_perception','get_runtime_status'})
            if fine_grained:allowed.update({'decompose_asset_batch','get_decomposition_batch'})
            if fn.__name__ not in allowed:return fn
            if fn.__name__=='verify_scene' and getattr(service.specialists,'config',{}).get('expert_chains',{}).get('verifier',{}).get('enabled'):
                fn.__annotations__['checks']=list[Literal['geometry3d','physics','visual','semantic','collision','floating',
                    'visual_check','check_collision','check_floating','check_semantic']]|None
            if fn.__name__=='create_asset_batch':
                cfg=getattr(service.specialists,'config',{})
                item_type=RoutedAssetItem if cfg.get('expert_chains',{}).get('creator',{}).get('enabled') else AssistedAssetItem
                fn.__annotations__['items']=list[item_type]|None
                if not getattr(service,'supports_construction_plan',False):
                    import inspect
                    sig=inspect.signature(fn)
                    fn.__signature__=sig.replace(parameters=[p for p in sig.parameters.values() if p.name!='construction_plan'])
                    fn.__annotations__.pop('construction_plan',None)
                from native3d.creator.batch import configured_job_budget
                budget_hint=(' Respect execution_profile.creator_run_max_jobs (hard per-run cap including repair_of); over-budget batches are rejected.'
                             if configured_job_budget(getattr(getattr(service,'specialists',None),'config',{})) is not None else '')
                fn.__doc__=('Submit prototypes or host-with-props assemblies with optional construction_plan. Plan is routing metadata only, never automatic placement. Plan fields: layout_choice=adopt|adapt|reject, layout_reason for changes, optional scene_from_reference rigid Z-up 4x4, routes[{instance_id,route:cache|generate|reuse|procedural|missing|embedded,asset_id?,reason?,represented_by?}]. Use reference IDs for instances, prototype IDs for asset_id. ' if getattr(service,'supports_construction_plan',False) else 'Submit prototypes or host-with-props assemblies; no construction_plan or layout registration is required. ')+ 'Follow construction_policy for 3D/assembly preference. members labels fused contents, not independently movable geometry. Use the active cache/import recipe and await SAME batch.' + budget_hint
            elif fn.__name__=='await_asset_batch':
                fn.__doc__='Wait for the SAME batch and deliver keep asset packages, measured dimensions, front evidence and contact sheets. NEVER imports or edits your scene. Do not use scene post_checks/render_view. A blocked item does not hide other ready assets. Timeout never authorizes resubmission.'
            elif fn.__name__=='finish':
                fn.__doc__='Export the actual scene_path snapshot without hidden verification. Partial/not-run checks are disclosed and never marked fully verified. Does not change your working file.'
            elif fn.__name__=='verify_scene':
                fn.__doc__='Verify the saved scene against the compact Perception report. Resolve reference node IDs through stable tags or first-call root/part bindings. Return up to six visual and four numerical recommendations; only the primary issue receives a focus method. Two local observers, one global evidence review and focus run internally. Multiple actual repair targets are supported. Completed execution is distinct from coverage and scene quality. NEVER changes the working scene.'
                if mathes:fn.__doc__=fn.__doc__.replace('Return up to six visual and four numerical recommendations; only the primary issue receives a focus method.', 'Return unified Top6 ranked across modalities, with one batch focus method per selected issue. Full evidence remains in the linked receipt. Default to at most two reviews. After the second, save justified final repairs, inspect locally and finish with the actual scene_path. Disclose unreviewed changes.')
        if native and (fn.__name__=='perceive_scene' or (fn.__name__=='verify_scene' and not api_verifier)):return fn
        @functools.wraps(fn)
        async def asynchronous(*args,**kwargs):
            invocation=journal.start(fn.__name__,kwargs);status='returned'
            event=Event();token=cancel_event.set(event)
            try:
                from native3d.runtime.transport.wire import run_with_progress
                response=await run_with_progress(fn,args,kwargs,mcp.get_context(),invocation)
                try:
                    payload=json.loads(response[0].text)
                    invocation.update(ok=payload.get('ok'),post_actions_status=(payload.get('post_actions') or {}).get('status'),
                                      scene_version=(payload.get('context') or {}).get('current_version'),
                                      service_wait_status=((payload.get('batch') or {}).get('wait') or {}).get('status'),
                                      specialist_status=payload.get('task_status'))
                except (TypeError,IndexError,AttributeError,ValueError):pass
                return response
            except asyncio.CancelledError:
                status='cancelled';event.set();raise
            except Exception:
                status='raised';raise
            finally:
                cancel_event.reset(token)
                try:journal.finish(invocation,status)
                except OSError:pass  # Telemetry cannot roll back a committed edit.
        return mcp.tool()(asynchronous)

    def call(method,detail='summary',include_images=True,**kwargs):
        try:
            runtime=getattr(service,'runtime',None)
            if method=='initialize' and runtime is not None:
                runtime.assert_current(service.specialists.config)
            return deliver(getattr(service,method)(**kwargs),detail=detail,include_images=include_images,operation=method,
                           force_images=method=='initialize' and include_images)
        except Exception as exc:
            error={'ok':False,'error':str(exc),'error_type':type(exc).__name__}
            if kwargs.get('run_id'):
                error['run_id']=kwargs['run_id']
                try:
                    p=service.paths(kwargs['run_id'])
                    if p.state.is_file():error['run_root']=str(p.root)
                except ValueError:pass
            return deliver(error,operation=method)

    @tool
    def get_runtime_status():
        """Read this process's loaded Verifier profile, configuration/code fingerprints and stale status. No model, GPU, render or verification call. Reconnect when consistent=false; no hot reload."""
        return call('get_runtime_status',include_images=False)

    @tool
    def fit_camera(run_id:str,scene_path:str,perception_ref:str|None=None,reference_image:str|None=None,mode:Literal['occlusion_v1','legacy']|None=None,anchors:list[dict]|None=None,evidence_overrides:dict|None=None):
        """Default camera fitting entry. Reuse cached depth/masks and current saved geometry; structure or object initialization, staged pose/focal refinement, first-hit visibility and real previews. Returns a separate candidate and patch; never edits your scene. Compare structure, subjects and crop tradeoffs before applying through your editor. Optional anchors/evidence_overrides are retained correspondence data, not approval fields. Legacy mode returns old cached camera evidence only."""
        return call('fit_camera',run_id=run_id,scene_path=scene_path,perception_ref=perception_ref,reference_image=reference_image,mode=mode,anchors=anchors,evidence_overrides=evidence_overrides)

    @tool
    def fit_lighting(run_id:str,scene_path:str,perception_ref:str|None=None,reference_image:str|None=None,mode:Literal['occlusion_v1','legacy']|None=None,evidence_overrides:dict|None=None):
        """Fit existing light energies and limited warmth at a fixed camera/material/exposure. Reuses scene and reference evidence; tests an actual rerender on held-out regions. Returns a separate candidate/patch, with rejected_holdout when it regresses. No model or asset generation. Light position/size search is not supported in this version; no automatic scene edits."""
        return call('fit_lighting',run_id=run_id,scene_path=scene_path,perception_ref=perception_ref,reference_image=reference_image,mode=mode,evidence_overrides=evidence_overrides)

    @tool
    def initialize(run_id:str,goal:str='',reference_image:str|None=None,source_blend:str|None=None,include_reference:bool=False):
        """Create/resume an isolated run; returns version, artifact/recovery entries. Metadata only by default. include_reference displays the reference as actual image content. Experts receive frozen reference images on begin. Paths must be absolute."""
        return call('initialize',include_images=include_reference,run_id=run_id,goal=goal,reference_image=reference_image,source_blend=source_blend)

    @tool
    def get_context(run_id:str,targets:list[str]|None=None,issue_ids:list[str]|None=None,all_issues:bool=False,full_graph:bool=False,recommendation_limit:int=10,result_detail:Literal["summary","full"]="summary",known_revision:str|None=None):
        """Read compact scene facts/dual memory. targets/issue_ids scope the working set without expanding the full graph. Reuse context_revision as known_revision for the SAME query; unchanged returns metadata only. result_detail=full, all_issues or full_graph explicitly expands. Use receipt collections for paging."""
        expanded=result_detail=='full' or all_issues or full_graph
        return call('get_context',detail='full' if expanded else 'summary',run_id=run_id,targets=targets,issue_ids=issue_ids,all_issues=all_issues,full_graph=full_graph,recommendation_limit=recommendation_limit,known_revision=None if expanded else known_revision)

    @tool
    def execute_code(run_id:str,intent:str,based_on_version:int,idempotency_key:str,code:str|None=None,addresses_issue_ids:list[str]|None=None,timeout_seconds:int=300,code_path:str|None=None,bindings_path:str|None=None,post_checks:Literal['contacts']|None=None,render_view:Literal['official']|None=None):
        """One edit+FULL binding-table transaction, one version. bindings_path may be produced by the script. Optional contacts/official render observe the committed snapshot without a VLM. Inspect edit_status and post_actions separately: observation failure NEVER authorizes replaying an edit. Resume via observation_id; identical edit retries remain idempotent."""
        return call('execute_code',run_id=run_id,code=code,intent=intent,based_on_version=based_on_version,idempotency_key=idempotency_key,addresses_issue_ids=addresses_issue_ids,timeout_seconds=timeout_seconds,code_path=code_path,bindings_path=bindings_path,post_checks=post_checks,render_view=render_view)

    @tool
    def perceive_scene(run_id:str,goal:str='',targets:list[str]|None=None,scope:Literal['scene','local']='scene'):
        """Default: whole-reference inventory, relations, layout, camera/structure hypotheses and uncertainties, plus an indexed BEV hypothesis for host review. Local scope requires target IDs. Never edits the scene or commits the target graph."""
        return call('perceive_scene',run_id=run_id,goal=goal,targets=targets,scope=scope)

    @tool
    def set_target_graph(run_id:str,graph:dict|None=None,source:str='',notes:str='',graph_path:str|None=None):
        """Commit a FULL target hypothesis from specialist graph_path, or a corrected graph. The parent need not read full JSON. Preserve raw Perception output; document source/notes. Returns graph_version and a BEV when layout is supplied. Invalidates prior verification; recalibrate before four-way checks."""
        return call('set_target_graph',run_id=run_id,graph=graph,source=source,notes=notes,graph_path=graph_path)

    @tool
    def register_assets(run_id:str,based_on_version:int,idempotency_key:str,bindings:list[AssetBinding]|None=None,bindings_path:str|None=None):
        """Commit FULL logical memberships without mesh joining: bindings=[{instance_id,objects:[actual Blender names]}] OR an absolute run-local bindings_path containing that list/{bindings:[...]}. Field is objects, not parts/object_names. Optional evidence-backed front_world/front_local and structural_role. Use the current scene version."""
        return call('register_assets',run_id=run_id,bindings=[b.model_dump(mode='json') for b in bindings] if bindings is not None else None,bindings_path=bindings_path,based_on_version=based_on_version,idempotency_key=idempotency_key)

    @tool
    def calibrate_camera(run_id:str,target_version:int,anchors:list[dict]|None=None,max_evaluations:int=Field(default=80,ge=20,le=400)):
        """Host-only projected-box camera fit with fixed geometry. Anchors identify instance_id and declare scale provenance. Returns an approximate candidate; inspect images/residuals before acceptance. No asset edits."""
        return call('calibrate_camera',run_id=run_id,target_version=target_version,anchors=anchors,max_evaluations=max_evaluations)

    @tool
    def accept_camera(run_id:str,calibration_id:str,based_on_version:int,idempotency_key:str,reason:str):
        """Explicitly accept a current ready camera candidate as a versioned scene edit. Never called by Verifier."""
        return call('accept_camera',run_id=run_id,calibration_id=calibration_id,based_on_version=based_on_version,idempotency_key=idempotency_key,reason=reason)

    @tool
    def create_asset(run_id:str,items:list[AssetItem]):
        """Submit 1..3 independent exploratory Creator jobs. Dimensions are [width,depth,height] metres. Candidates are not automatically imported."""
        return call('create_asset',run_id=run_id,items=[i.model_dump() for i in items])

    @tool
    def set_build_plan(run_id:str,graph_version:int,idempotency_key:str,plan:dict|None=None,plan_path:str|None=None):
        """Confirm a versioned build plan: units[{id,route:creator|procedural|reuse,includes,excludes,reuse_of,instances,group_size_wdh,fit_mode}], explicit scene_from_reference rigid 4x4, auto_import=true. Layout comes from the reviewed graph; positions refer to HOST bottom centres. No provider calls or scene edits. plan_path is a run-local JSON alternative. Creator owns included members; do not build them twice."""
        return call('set_build_plan',run_id=run_id,graph_version=graph_version,idempotency_key=idempotency_key,plan=plan,plan_path=plan_path)

    @tool
    def create_asset_batch(run_id:str,idempotency_key:str,items:list[AssetItem]|None=None,deadline_seconds:int=5400,plan_id:str|None=None,construction_plan:dict|None=None):
        """Submit plan_id OR legacy items once; plan-backed batches authorize qualified auto-import at explicit await handoff. Up to three independent Creator pipelines, each with existing quality gates. Returns a durable batch receipt, NEVER a generated result. Use await_asset_batch instead of polling individual assets."""
        extra={'construction_plan':construction_plan} if construction_plan is not None else {}
        return call('create_asset_batch',run_id=run_id,items=[i.model_dump() for i in items] if items is not None else None,idempotency_key=idempotency_key,deadline_seconds=deadline_seconds,plan_id=plan_id,**extra)

    @tool
    def get_asset_batch(run_id:str,batch_id:str,include_previews:bool=False,wait_seconds:float=0,result_detail:Literal["summary","full"]="summary"):
        """Resume/query one batch, waiting at most 30 seconds. Compact complete item list, actual generation modes, verdicts, failures and full manifest. include_previews returns readable contact-sheet images. Completion does not imply acceptance/import."""
        return call('get_asset_batch',detail=result_detail,run_id=run_id,batch_id=batch_id,include_previews=include_previews,wait_seconds=wait_seconds)

    if fine_grained:
        @tool
        def decompose_asset_batch(run_id:str,source_batch_id:str,items:list[DecompositionItem],idempotency_key:str):
            """Submit only reviewed and accepted assemblies from await_asset_batch by asset_id. Returns immediately. Import the originals and continue modeling. No scene changes or new asset generation."""
            return call('decompose_asset_batch',run_id=run_id,source_batch_id=source_batch_id,items=[i.model_dump(exclude_none=True) for i in items],idempotency_key=idempotency_key)

        @tool
        def get_decomposition_batch(run_id:str,decomposition_id:str):
            """Read optional part readiness once at a regular build checkpoint. No waiting, polling, implicit apply or retry."""
            return call('get_decomposition_batch',run_id=run_id,decomposition_id=decomposition_id)

    @tool
    def await_asset_batch(run_id:str,batch_id:str,timeout_seconds:int=Field(default=600,ge=0,le=3000),include_previews:bool=True,post_checks:Literal['contacts']|None=None,render_view:Literal['official']|None=None):
        """Await a batch in the service worker thread WITHOUT model polling or holding scene locks. Other MCP tools remain responsive. Returns once generation settles, batch deadline is reached, or this wait times out (still running). Default waits up to 600 seconds, bounded by the batch deadline. Zero is only an already-settled handoff. If the host orchestration yields, suspend via one long host wait; do not resume every minute. Cancellation preserves jobs and stops the pending handoff before import. For auto_import plans, settled candidates are accepted/imported atomically; later explicit accepts import incrementally. No background scene writes or new generation retries. Legacy items batches remain explicit."""
        return call('await_asset_batch',run_id=run_id,batch_id=batch_id,timeout_seconds=timeout_seconds,include_previews=include_previews,post_checks=post_checks,render_view=render_view)

    @tool
    def resume_scene_observation(run_id:str,observation_id:str,retry_failed:bool=False):
        """Read/finish post-edit/import observation only. retry_failed=true retries failed checks/render, max3 attempts per stage; completed stages are reused. Never edits, imports, generates, calibrates or runs a visual verifier. Reports frozen observed_version/current_version and recovery state."""
        return call('resume_scene_observation',run_id=run_id,observation_id=observation_id,retry_failed=retry_failed)

    @tool
    def review_asset_batch(run_id:str,batch_id:str,decisions:list[AssetReview]):
        """Explicitly accept/cancel selected candidates together. Revise verdicts retain their evidence; the host decides. No scene edits and no new generation. Failed/unfinished jobs cannot be accepted."""
        return call('review_asset_batch',run_id=run_id,batch_id=batch_id,decisions=[d.model_dump() for d in decisions])

    @tool
    def import_asset_batch(run_id:str,items:list[AssetImport],based_on_version:int,idempotency_key:str,bindings:list[AssetBinding]|None=None,addresses_issue_ids:list[str]|None=None):
        """Import and place accepted/published prototypes in ONE scene transaction/version. Optional FULL logical bindings are committed atomically. Failure preserves the current scene. For repeated instances import a prototype once, then duplicate/place through a batch scene edit."""
        return call('import_asset_batch',run_id=run_id,items=[i.model_dump() for i in items],based_on_version=based_on_version,idempotency_key=idempotency_key,bindings=[b.model_dump(mode='json') for b in bindings] if bindings is not None else None,addresses_issue_ids=addresses_issue_ids)

    @tool
    def manage_asset(run_id:str,action:Literal['status','wait','accept','revise','cancel','resume'],job_id:str,instructions:str|None=None):
        """Recover/manage an existing Creator job. Resume a failed review only when its recovery card permits one review-only retry on the retained mesh; no new generation. Unknown outcomes remain blocked. Binary keep publishes on wait/batch handoff without a host quality vote. Manual acceptance is only for historical legacy policies. Prefer await_asset_batch for planned jobs."""
        return call('manage_asset',run_id=run_id,action=action,job_id=job_id,instructions=instructions)

    @tool
    def import_asset(run_id:str,job_id:str,based_on_version:int,idempotency_key:str,placement:dict|None=None):
        """Import a published Creator asset through a versioned scene transaction."""
        return call('import_asset',run_id=run_id,job_id=job_id,based_on_version=based_on_version,idempotency_key=idempotency_key,placement=placement)

    @tool
    def verify_scene(run_id:str,target_version:int|None=None,scope:Literal['scene','local']='scene',targets:list[str]|None=None,
                     questions:list[str]|None=None,views:list[CameraRequest]|None=None,
                     view_policy:Literal['requested_only','requested_plus_auto']='requested_plus_auto',max_views:int=3,compare_version:int|None=None,
                     checks:list[Literal['geometry3d','physics','visual','semantic']]|None=None,
                     scene_path:str|None=None,perception_ref:str|None=None,target_overrides_path:str|None=None,
                     addresses_issue_ids:list[str]|None=None,asset_bindings:list[VerificationBinding]|None=None,asset_bindings_path:str|None=None,repair_attempts:list[dict]|None=None,resume_review_of:str|None=None,recommendation_dispositions:list[dict]|None=None,geometry3d_request:dict|None=None):
        """Verify the actual saved scene. Optional repair_attempts name issue_ids and actual method; baseline_ref is an optional source override. The service links comparison images, snapshots, evidence IDs and repair status. Do not supply images, success claims or a duplicate disposition list. Deferred/not_adopted explanations remain optional and legacy-compatible; omitted items are unreported, not failed. Legacy mode returns up to six visual and four numerical recommendations with primary-only focus. mathes_v1 returns unified Top6 with optional batch suggestions. Suggestions do not restrict repair methods or related edit objects in evidence_revision_v1. Actual repairs retain original issue_ids and actual instance_ids/steps. A not_executed record with failure_reason and retained basis_refs/source_refs reports an infeasible suggestion separately; the harness links its proposal and reviews utility, without counting a scene edit. In mathes_v1 optional attempt_id, actual_operation, parameters, motivation and execution_status preserve actual-edit provenance; suggestions are not attempts. Execution references are optional and bound from saved journals/snapshots by the harness; both execution_ref and execution_refs are accepted. Partial coverage is disclosed; no automatic edits, calibration or rollback. Resume a known original result before resubmitting an unknown request."""
        return call('verify_scene',run_id=run_id,target_version=target_version,scope=scope,targets=targets,questions=questions,
                    views=[v.model_dump() for v in views] if views else None,view_policy=view_policy,max_views=max_views,compare_version=compare_version,checks=checks,
                    scene_path=scene_path,perception_ref=perception_ref,target_overrides_path=target_overrides_path,addresses_issue_ids=addresses_issue_ids,
                    asset_bindings=[b.model_dump(mode='json') for b in asset_bindings] if asset_bindings is not None else None,asset_bindings_path=asset_bindings_path,repair_attempts=repair_attempts,resume_review_of=resume_review_of,recommendation_dispositions=recommendation_dispositions,geometry3d_request=geometry3d_request)

    @tool
    def rollback(run_id:str,target_version:int,based_on_version:int,idempotency_key:str,reason:str):
        """Restore a known checkpoint as a NEW scene version. Preserves failed-method history; requires re-verification."""
        return call('rollback',run_id=run_id,target_version=target_version,based_on_version=based_on_version,idempotency_key=idempotency_key,reason=reason)

    @tool
    def sync_scene(run_id:str,based_on_version:int,idempotency_key:str):
        """Inspect external changes to scene/current.blend and import them as an unverified new version."""
        return call('sync_scene',run_id=run_id,based_on_version=based_on_version,idempotency_key=idempotency_key)

    @tool
    def read_artifact(run_id:str,artifact_id:str,offset:int=Field(default=0,ge=0),max_chars:int=Field(default=6000,ge=1,le=24000),json_pointer:str|None=None,item_offset:int=Field(default=0,ge=0),item_limit:int=Field(default=20,ge=1,le=50)):
        """Explicitly view an indexed image again or read bounded text. Accepts full_receipt_artifact_id. For receipt collections use json_pointer plus item_offset/item_limit; finish text next_offset before next_item_offset. No global read cursor or hidden client state."""
        try:
            p=service.paths(run_id);s=read(p.state)
            if artifact_id in s['artifacts']:a=s['artifacts'][artifact_id]
            else:
                import re
                if not re.fullmatch(r'R[0-9a-f]{24}',artifact_id):raise KeyError('Unknown artifact ID')
                path=p.root/'state/receipts'/(artifact_id+'.json')
                if not path.is_file():raise KeyError('Unknown receipt ID')
                a={'artifact_id':artifact_id,'path':str(path),'kind':'receipt','scene_version':None}
            path=Path(a['path']).resolve();path.relative_to(p.root)
            if a['kind']=='segmentation_mask':a={**a,'kind':'image'}  # Display only when explicitly requested.
            result={'ok':True,'artifacts':[a]}
            if path.suffix.lower() in ('.json','.md','.txt','.log','.py','.yaml','.toml'):
                raw=path.read_text(encoding='utf-8')
                if json_pointer is not None:
                    value=json.loads(raw)
                    if json_pointer and not json_pointer.startswith('/'):raise ValueError('JSON pointer must start with /')
                    for part in json_pointer.split('/')[1:] if json_pointer else []:
                        key=part.replace('~1','/').replace('~0','~')
                        value=value[int(key)] if isinstance(value,list) else value[key]
                    if isinstance(value,list):
                        total=len(value);value=value[item_offset:item_offset+item_limit]
                        result.update(item_count=total,item_offset=item_offset,next_item_offset=item_offset+len(value) if item_offset+len(value)<total else None)
                    raw=json.dumps(value,ensure_ascii=False);result['json_pointer']=json_pointer
                result.update(text=raw[offset:offset+max_chars],total_chars=len(raw),offset=offset,next_offset=offset+max_chars if offset+max_chars<len(raw) else None)
            return deliver(result,operation='read_artifact',force_images=True)
        except Exception as exc:return deliver({'ok':False,'error':str(exc)},operation='read_artifact')

    @tool
    def finish(run_id:str,summary:str,scene_path:str|None=None):
        """Export the current scene only after explicit successful full verification. Never invokes Verifier implicitly; includes unresolved issues."""
        return call('finish',run_id=run_id,summary=summary,scene_path=scene_path)
    if native:
        from native3d.runtime.native_tasks import NativeTasks
        from native3d.runtime.transport.native_mcp import register_native_tools
        register_native_tools(tool,NativeTasks(service),deliver)
    return mcp


def main(runtime=None):
    from native3d.verifier.runtime import load_runtime
    runtime=runtime or load_runtime()
    runtime.apply_environment()
    parser=argparse.ArgumentParser()
    parser.add_argument('--runs-root',type=Path,default=Path(os.environ.get('NATIVE3D_RUNS_ROOT',str(PROJECT/'runs'))))
    parser.add_argument('--config',type=Path)
    parser.add_argument('--verifier-profile',choices=['compact'])
    parser.add_argument('--memory-mode',choices=['dual','basic'],default='dual')
    args=parser.parse_args()
    runtime.assert_current()
    service=SceneService(args.runs_root,BlenderEngine(),Specialists(runtime.config),args.memory_mode,runtime=runtime)
    runtime.write_manifest(args.runs_root)
    build_server(service).run(transport='stdio')


if __name__=='__main__':main()
