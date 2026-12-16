"""Ownership behavior without Blender; real raster replay is run separately."""
from importlib.util import spec_from_file_location,module_from_spec
from pathlib import Path
from types import SimpleNamespace,ModuleType
import sys
import pytest


class Object(dict):
    def __init__(self,name,children=(),**tags):
        super().__init__(tags);self.name=name;self.children=list(children);self.type='EMPTY'
    @property
    def children_recursive(self):
        return [o for child in self.children for o in [child,*child.children_recursive]]


@pytest.fixture
def scripts(monkeypatch):
    vase_mesh=Object('VaseMesh',native3d_instance_id='vase')
    vase=Object('Vase',[vase_mesh],native3d_instance_id='vase')
    table_mesh=Object('TableMesh',native3d_instance_id='table')
    table=Object('Table',[table_mesh,vase],native3d_instance_id='table')
    objects={o.name:o for o in (table,table_mesh,vase,vase_mesh)}
    bpy=SimpleNamespace(data=SimpleNamespace(objects=objects),context=SimpleNamespace(
        scene=SimpleNamespace(objects=list(objects.values())),evaluated_depsgraph_get=lambda:None))
    mathutils=ModuleType('mathutils');mathutils.Vector=object
    bvh=ModuleType('mathutils.bvhtree');bvh.BVHTree=object
    monkeypatch.setitem(sys.modules,'bpy',bpy);monkeypatch.setitem(sys.modules,'mathutils',mathutils)
    monkeypatch.setitem(sys.modules,'mathutils.bvhtree',bvh)
    root=Path(__file__).resolve().parents[1]/'native3d'
    def load(name):
        spec=spec_from_file_location('native3d.'+name,root/(name+'.py'));module=module_from_spec(spec)
        monkeypatch.setitem(sys.modules,spec.name,module);spec.loader.exec_module(module);return module
    raster=load('geometry_raster_blender');current=load('geometry_current_blender')
    return SimpleNamespace(raster=raster,current=current,objects=objects)


def test_exact_nested_members_do_not_capture_another_owner(scripts):
    assets={'1':['Table','TableMesh'],'2':['Vase','VaseMesh']}
    resolved,mapping=scripts.raster.resolve_assets(assets,'exact')
    assert resolved==assets and mapping['TableMesh']==1 and mapping['VaseMesh']==2
    assert scripts.objects['Vase'] in scripts.objects['Table'].children


def test_legacy_roots_still_expand_unbound_children(scripts):
    resolved,mapping=scripts.raster.resolve_assets({'1':['Table']})
    assert set(resolved['1'])==set(scripts.objects) and set(mapping.values())=={1}


@pytest.mark.parametrize('mode,assets',[('exact',{'1':['TableMesh'],'2':['TableMesh']}),('roots',{'1':['Table'],'2':['Vase']})])
def test_real_conflict_names_object_and_both_owners(scripts,mode,assets):
    with pytest.raises(ValueError,match="Overlapping asset bindings: object .* belongs to 'table' and 'vase'"):
        scripts.raster.resolve_assets(assets,mode,{'1':'table','2':'vase'})


@pytest.mark.parametrize('mode,assets,match',[
    ('typo',{'1':['Table']},'Unknown asset membership mode'),
    ('exact',{'1':['Missing']},'Unknown asset object: Missing'),
    ('exact',{'0':['Table']},'Asset IDs must be positive')])
def test_invalid_membership_is_not_silently_reinterpreted(scripts,mode,assets,match):
    with pytest.raises(ValueError,match=match):scripts.raster.resolve_assets(assets,mode)


@pytest.mark.parametrize('native_tags',[False,True])
def test_export_reuses_exact_members_for_raster_and_pose(scripts,tmp_path,monkeypatch,native_tags):
    captured={}
    def probe(request,out):captured.update(request);return {}
    monkeypatch.setattr(scripts.current,'probe',probe)
    bindings=[{'instance_id':'table','objects':['Table','TableMesh'],'root_object':'Table'},
              {'instance_id':'vase','objects':['Vase','VaseMesh']},
              {'instance_id':'concept','objects':[],'representation':'embedded','represented_by':'table'}]
    request={'membership_mode':'exact','bindings':bindings,'use_native_tags':native_tags}
    scripts.current.export_current(request,tmp_path)
    assert captured['membership_mode']=='exact'
    assert captured['assets']['1']==['Table','TableMesh']
    assert captured['assets']['2']==['Vase','VaseMesh']
    if not native_tags:
        assert bindings[0]['resolved_objects']==captured['assets']['1']
        assert bindings[1]['resolved_objects']==captured['assets']['2']
        assert captured['assets']['3']==[]


def test_export_legacy_root_object_resolves_once(scripts,tmp_path,monkeypatch):
    captured={}
    monkeypatch.setattr(scripts.current,'probe',lambda r,o:captured.update(r) or {})
    row={'instance_id':'assembly','root_object':'Table'}
    scripts.current.export_current({'bindings':[row]},tmp_path)
    assert captured['membership_mode']=='exact'
    assert set(row['resolved_objects'])==set(scripts.objects)==set(captured['assets']['1'])
