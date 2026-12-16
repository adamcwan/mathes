"""Three-image Creator screening: reference + two opposite oblique mesh views."""
import base64
import hashlib
import json
import math
import mimetypes
from pathlib import Path
import subprocess
import tempfile

from native3d.creator.review.cache import digest,file_digest,review_key
from native3d.runtime.execution import remaining_timeout
from native3d.runtime.storage import read,write,locked

PROTOCOL='quick_three_v1'
class QuickReviewInputError(ValueError):
    """Local preflight failed before any reviewer request was sent."""

SYSTEM='''Perform a quick basic check of ONE generated asset against its reference.
KEEP a recognizable usable asset. REJECT only wrong identity, a clearly missing major
structure, duplicated main bodies or visibly unusable geometry. Ignore small style,
texture and proportion differences. Do not score, write a report or propose edits.
Choose the semantic front: A=+Y, B=+X, C=-Y, D=-X; none if unclear or symmetric.
For chairs it is the seat approach side; for cabinets the drawer/door side.
P is viewed from +X,+Y: its left visible face is +X, right face +Y.
Q is viewed from -X,-Y: its left visible face is -X, right face -Y.
Return decision, front and issues only. For keep, issues=[]; for reject, give at most
two brief evidenced major errors. Call submit_asset_and_front once.'''


def enabled(verifier):
    return getattr(getattr(verifier,'config',None),'review_mode','full')==PROTOCOL


def schema():
    return {'type':'function','function':{'name':'submit_asset_and_front',
        'description':'Basic asset screening and semantic front, no numerical scores.',
        'parameters':{'type':'object','properties':{
            'decision':{'type':'string','enum':['keep','reject']},
            'front':{'type':'string','enum':['A','B','C','D','none']},
            'issues':{'type':'array','maxItems':2,'items':{'type':'string','maxLength':160}}},
            'required':['decision','front','issues'],'additionalProperties':False}}}


def validate(raw):
    if not isinstance(raw,dict) or set(raw)!={'decision','front','issues'}:raise ValueError('Expected decision/front/issues')
    if raw['decision'] not in ('keep','reject') or raw['front'] not in ('A','B','C','D','none'):raise ValueError('Invalid quick decision/front')
    issues=raw['issues']
    if not isinstance(issues,list) or len(issues)>2 or any(not isinstance(i,str) or not i.strip() or len(i)>160 for i in issues):raise ValueError('Invalid quick issues')
    if (raw['decision']=='keep' and issues) or (raw['decision']=='reject' and not issues):raise ValueError('Keep has no issues; reject requires an evidenced error')
    return raw


def report(arguments):
    from assets.contracts import VisualVerificationReport
    raw=validate({k:v for k,v in arguments.items() if k!='review_protocol'})
    scores={k:None for k in ('sofa_identity','part_completeness','proportion_and_layout',
        'reference_similarity','material_and_style','multi_view_consistency','render_legibility','confidence','average_score')}
    return VisualVerificationReport(**scores,delivery_policy='binary_v1',assessment_status='complete',
        delivery_decision=raw['decision'],verdict='pass' if raw['decision']=='keep' else 'fail',
        blocking_findings=raw['issues'],raw={'review_protocol':PROTOCOL,**raw})


def render(front,picker,blender_command,source,working,out_dir,**kwargs):
    from dataclasses import asdict
    from PIL import Image
    from assets import front_yaw_picker
    from native3d.creator.local import managed_run
    from tools.scene.axis_overlay import annotate_orientation_image
    from state.tool_result import ImageRef
    source=Path(source);before=file_digest(source)
    if before!=front['source_sha256']:raise ValueError('Quick review source changed')
    key=digest({'source':before,'protocol':PROTOCOL,'renderer':file_digest(__file__),
        'picker':file_digest(front_yaw_picker.__file__),'config':asdict(picker.config),'resolution':384})
    folder=Path(front.get('job_root') or Path(front['folder']).parent)/'b'/key[:10]
    paths={label:folder/(label+'.png') for label in 'PQ'}
    with locked(folder/'render.lock',timeout=remaining_timeout(120)):
        old=read(folder/'render.json',{})
        if not (old.get('key')==key and all(p.is_file() and file_digest(p)==old.get('image_sha256',{}).get(label) for label,p in paths.items())):
            code=picker.build_render_script(folder,views=[{'label':'P','theta':math.pi/4},
                {'label':'Q','theta':5*math.pi/4}],resolution=(384,384))
            with tempfile.TemporaryDirectory(prefix='ca3d_basic_') as td:
                script=Path(td)/'render.py';script.write_text(code,encoding='utf-8')
                result=managed_run([str(blender_command),'--background',str(source),'--python',str(script)],
                    capture_output=True,text=True,encoding='utf-8',errors='replace',stdin=subprocess.DEVNULL,
                    timeout=remaining_timeout(120),creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            if result.returncode or front_yaw_picker.RENDER_OK not in result.stdout:raise RuntimeError('Basic two-view render failed: '+result.stderr[-400:])
            for label,path in paths.items():
                with Image.open(path) as im:im.verify()
                annotate_orientation_image(path, 'P: left +X | right +Y' if label=='P' else 'Q: left -X | right -Y')
            write(folder/'render.json',{'key':key,'image_sha256':{k:file_digest(p) for k,p in paths.items()}})
            calls=1
        else:calls=0
    if file_digest(source)!=before:raise ValueError('Basic render changed source')
    front.update(image_paths={k:str(v) for k,v in paths.items()},image_sha256={k:file_digest(p) for k,p in paths.items()},
        bundle_signature=key,bundle_receipt=str(folder/'render.json'),render_invocations_this_call=calls)
    write(Path(front['folder'])/'joint_front_views.json',front)
    return [ImageRef(path=str(p),camera_id=k,pass_name='beauty') for k,p in paths.items()]


def review_target(job,folder):
    """Use the submitted reference, or the exact retained mesh conditioning view.

    Text-led jobs are valid inputs. A generated conditioning view is not GT and
    must never be presented as evidence of original-photo fidelity.
    """
    if job.reference_images:
        path=Path(job.reference_images[0].uri)
        if not path.is_file():raise ValueError('Submitted Creator reference is unreadable')
        return 'reference',path
    root=next((p for p in Path(folder).resolve().parents if p.name==job.job_id and (p/'generator/reference_operation.json').is_file()),None)
    if root is None:raise ValueError('Cannot locate owned Creator conditioning evidence')
    operation=read(root/'generator/reference_operation.json',{})
    mask_id=operation.get('mask_id')
    if not mask_id or Path(mask_id).name!=mask_id:raise ValueError('Missing retained mesh conditioning identity')
    manifest=read(root/'generator/masks'/mask_id/'multiview_manifest.json',{})
    primary=manifest.get('primary_view');raw=manifest.get('view_paths',{}).get(primary)
    if not raw:raise ValueError('Missing retained mesh conditioning image')
    path=Path(raw).resolve()
    path.relative_to((root/'generator/masks'/mask_id).resolve())
    if not path.is_file() or file_digest(path)!=manifest.get('view_sha256',{}).get(primary):
        raise ValueError('Retained mesh conditioning image changed or missing')
    return 'generated_conditioning_not_original_reference',path


def assess(verifier,job,front_paths,folder):
    from native3d.creator.review.joint import JointAssessment
    try:
        if set(front_paths)!=set('PQ'):raise ValueError('Quick review needs P/Q views')
        target_role,target=review_target(job,folder)
    except (ValueError,OSError) as exc:
        raise QuickReviewInputError(str(exc)) from exc
    evidence=[];parts=[{'type':'text','text':'Target: '+job.description}]
    if target_role!='reference':
        parts.append({'type':'text','text':'No original reference was submitted. The following image is the generated conditioning image used for this mesh. Check basic identity/structure against the text and this image; do not claim fidelity to the original scene photo.'})
    for role,path in [(target_role,target),*front_paths.items()]:
        path=Path(path);payload=path.read_bytes()
        evidence.append({'role':role,'path':str(path),'sha256':hashlib.sha256(payload).hexdigest()})
        mime=mimetypes.guess_type(str(path))[0] or 'image/png'
        parts.extend([{'type':'text','text':role},{'type':'image_url','image_url':{'url':'data:'+mime+';base64,'+base64.b64encode(payload).decode()}}])
    task={'protocol':PROTOCOL,'policy':file_digest(__file__),'description':job.description}
    key=review_key(verifier,task,[e['path'] for e in evidence],image_sha256s=[e['sha256'] for e in evidence])
    folder=Path(folder);path=folder/((key or digest(evidence))[:12]+'.json')
    with locked(path.with_suffix('.lock'),timeout=remaining_timeout(120)):
        old=read(path,{}) if key else {}
        if old.get('key')==key and old.get('raw_digest')==digest(old.get('raw')):
            normalized=old['raw'];calls=0
        else:
            decision=verifier.backend.decide(messages=[{'role':'system','content':SYSTEM},{'role':'user','content':parts}],tools=[schema()])
            if decision.tool!='submit_asset_and_front':raise ValueError('Expected basic review result')
            raw=validate(dict(decision.arguments));calls=1
            normalized={'quality':{'review_protocol':PROTOCOL,**raw},'front':{'choice':raw['front'],'reason':''}}
            if any(file_digest(e['path'])!=e['sha256'] for e in evidence):raise ValueError('Basic evidence changed during review')
            if key:write(path,{'key':key,'raw':normalized,'raw_digest':digest(normalized),'evidence':evidence})
        quality=report(normalized['quality'])
        return JointAssessment(quality,normalized['front']['choice'],'',normalized,calls,evidence,str(path) if key else None)
