import ast
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest

import native3d.creator_render_bundle as bundle
from native3d.creator_joint_flow import prepare_front
from native3d.creator_review_cache import file_digest
from native3d.specialists import legacy_imports

legacy_imports()
from assets.front_yaw_picker import FrontYawPicker


def fixture(tmp_path,monkeypatch):
    source=tmp_path/'source.blend';source.write_bytes(b'unchanged-mesh')
    exe=tmp_path/'fake-blender';exe.write_bytes(b'no-process-created')
    picker=FrontYawPicker(None,blender_command=exe)
    front={'source_sha256':file_digest(source),'folder':str(tmp_path/'front')}
    calls=[]
    def render(args,**kw):
        script=Path(args[-1]).read_text(encoding='utf-8');calls.append(script)
        syntax=ast.parse(script)
        assert len([x for x in syntax.body if isinstance(x,ast.Expr) and isinstance(x.value,ast.Call)
                    and getattr(x.value.func,'id',None)=='exec'])==2
        assert 'bpy.ops.wm.open_mainfile(filepath=' in script
        for stmt in syntax.body:
            if not (isinstance(stmt,ast.Expr) and isinstance(stmt.value,ast.Call)
                    and getattr(stmt.value.func,'id',None)=='exec'):continue
            content=stmt.value.args[0].args[0].value
            parsed=ast.parse(content)
            path=next(x.value.args[0].value for x in parsed.body if isinstance(x,ast.Assign)
                      and any(getattr(t,'id',None)=='out_dir' for t in x.targets))
            folder=Path(path)
            names=[x+'.png' for x in 'ABCD'] if 'CA3D_FRONT_PICK_RENDER_OK' in content else [f'v{i:02d}/beauty.png' for i in range(4)]
            for i,name in enumerate(names):
                p=folder/name;p.parent.mkdir(parents=True,exist_ok=True)
                Image.new('RGB',(32,32),(i*30,80,50)).save(p)
        return SimpleNamespace(returncode=0,stdout='CA3D_FRONT_PICK_RENDER_OK\nCA3D_ASSET_RENDER_OK\nCA3D_REVIEW_BUNDLE_OK',stderr='')
    monkeypatch.setattr(bundle,'managed_run',render)
    args=(front,picker,exe,source,tmp_path/'working.blend',tmp_path/'ordinary-vfy')
    kw={'views':[{'location':[i,4,2],'lens_mm':50} for i in range(4)]}
    return args,kw,calls


def test_eight_views_one_process_and_recovery_cache(tmp_path,monkeypatch):
    args,kw,calls=fixture(tmp_path,monkeypatch)
    images=bundle.render_review_bundle(*args,**kw)
    assert len(images)==4 and len(calls)==1
    front=args[0]
    assert set(front['image_paths'])==set('ABCD') and front['render_invocations_this_call']==1
    before=[file_digest(p) for p in front['image_paths'].values()]
    again=bundle.render_review_bundle(*args,**kw)
    assert [x.path for x in images]==[x.path for x in again]
    assert len(calls)==1 and front['render_invocations_this_call']==0
    assert before==[file_digest(p) for p in front['image_paths'].values()]
    assert args[3].read_bytes()==b'unchanged-mesh'


def test_changed_views_get_new_evidence_without_overwriting_old(tmp_path,monkeypatch):
    args,kw,calls=fixture(tmp_path,monkeypatch)
    old=bundle.render_review_bundle(*args,**kw)
    hashes={x.path:file_digest(x.path) for x in old}
    kw['views'][0]['location']=[5,4,2]
    new=bundle.render_review_bundle(*args,**kw)
    assert len(calls)==2 and new[0].path!=old[0].path
    assert all(file_digest(p)==h for p,h in hashes.items())


def test_missing_evidence_recovers_local_render_only(tmp_path,monkeypatch):
    args,kw,calls=fixture(tmp_path,monkeypatch)
    old=bundle.render_review_bundle(*args,**kw)
    Path(old[0].path).write_bytes(b'corrupt')
    new=bundle.render_review_bundle(*args,**kw)
    assert len(calls)==2 and Path(old[0].path).read_bytes()==b'corrupt'
    assert new[0].path!=old[0].path


def test_partial_render_does_not_become_complete_bundle(tmp_path,monkeypatch):
    args,kw,calls=fixture(tmp_path,monkeypatch)
    monkeypatch.setattr(bundle,'managed_run',lambda *a,**kw:SimpleNamespace(returncode=1,stdout='CA3D_FRONT_PICK_RENDER_OK',stderr='failed'))
    with pytest.raises(RuntimeError,match='E_JOINT_RENDER_INCOMPLETE'):
        bundle.render_review_bundle(*args,**kw)
    assert not list((tmp_path/'front').rglob('render.json'))


def test_source_change_rejected_before_new_process(tmp_path,monkeypatch):
    args,kw,calls=fixture(tmp_path,monkeypatch)
    args[3].write_bytes(b'different-mesh')
    with pytest.raises(RuntimeError,match='E_JOINT_EVIDENCE_STALE'):
        bundle.render_review_bundle(*args,**kw)
    assert not calls


def test_fused_front_preparation_defers_actual_render(tmp_path,monkeypatch):
    args,_,_=fixture(tmp_path,monkeypatch)
    front,picker,exe,source,_,_=args
    monkeypatch.setattr(picker,'render_four_views',lambda *a:pytest.fail('Front must wait for the quality render'))
    sub=SimpleNamespace(config=SimpleNamespace(fused_review_rendering=True),front_yaw_picker=picker,
        store=SimpleNamespace(job_dir=lambda _:tmp_path/'job'))
    result=prepare_front(sub,SimpleNamespace(job_id='j'),source,tmp_path)
    assert result['deferred_joint_review'] and result['image_paths']=={}
    assert result['render_invocations_this_call']==0
