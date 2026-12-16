"""Explicit high-effort experiments must survive runtime and request adapters."""
from copy import deepcopy
import json
import pytest
from native3d.verifier_runtime import ROOT, _validate
from native3d.asset_cache_identity import intent
from test_shared_asset_cache import library


@pytest.mark.parametrize('name', ['deployed_codex_compact.json'])
def test_active_configs_preserve_user_verifier_exception_and_other_roles_high(name):
    config=json.loads((ROOT/'configs'/name).read_text('utf-8'))
    actual=_validate(config,'compact')
    expected={'visual_region_1':('gpt-6.1-sol',1024),'visual_region_2':('gpt-6.1-sol',1024),
              'visual_overview':('gpt-6.1-sol',4096),
              'visual_plausibility':('gpt-6.1-sol',1024),'visual_global':('gpt-6.1-sol',2048),
              'visual_global_priority':('gpt-6.1-sol',2048),'effect':('gpt-6.1-sol',512),
              'taxonomy':('gpt-5.6-sol',2048),'global_advice':('gpt-6.1-sol',3072)}
    assert {n:(r['model'],r['max_output_tokens']) for n,r in actual['roles'].items()}==expected
    assert {n:r['reasoning_effort'] for n,r in actual['roles'].items()}=={
        'visual_region_1':'low','visual_region_2':'low','visual_plausibility':'low',
        'visual_overview':'high',
        'visual_global':'low','visual_global_priority':'medium','effect':'low',
        'taxonomy':'low','global_advice':'low',
    }
    assert config['verification']['parallel']['recommendation_decay']=={'enabled':True,'weight':10}
    def check(value):
        if isinstance(value,dict):
            if str(value.get('model','')).startswith('gpt-'):
                assert value['model']=='gpt-6.1-sol' and value['reasoning_effort']=='high'
            if 'effort' in value:assert value['effort']=='high'
            for child in value.values():check(child)
        elif isinstance(value,list):
            for child in value:check(child)
    check({k:v for k,v in config.items() if k!='verification'})


@pytest.mark.parametrize('budget', [0,-1,True,'8192'])
def test_runtime_rejects_invalid_budget_without_pinning_a_quality_preset(budget):
    config=json.loads((ROOT/'configs/deployed_codex_compact.json').read_text('utf-8'))
    config['verification']['observer_apis']['taxonomy']['max_output_tokens']=budget
    with pytest.raises(ValueError,match='taxonomy'):_validate(config,'compact')


def test_cache_judge_receives_configured_high_budget(library):
    x=library
    x.cache.cfg['api'].update(model='gpt-6.1-sol',reasoning_effort='high',max_output_tokens=4096)
    assert x.cache.lookup(intent(x.spec,x.context),'high_model','j')
    api=x.calls[0][1]
    assert (api['model'],api['reasoning_effort'],api['max_output_tokens'])==('gpt-6.1-sol','high',4096)


def test_creator_correction_does_not_reset_high_reasoning_budget(tmp_path):
    from native3d.creator_correction import diagnose
    seen=[]
    def request(*args):
        seen.append(args[-1])
        return {'result':{'mode':'inspect','cause':'uncertain','change':'inspect','preserve':'scene','provider':''}}
    ev={'images':[],'old_description':'bench','old_provider':'hunyuan3d',
        'previous_correction':None,'image_roles':[]}
    cfg={'verification':{'api':{'model':'gpt-6.1-sol','reasoning_effort':'high',
                              'max_output_tokens':8192,'timeout_seconds':150}}}
    diagnose({'description':'inspect bench'},ev,cfg,tmp_path,['hunyuan3d'],request=request)
    assert seen[0]['max_output_tokens']==8192 and seen[0]['reasoning_effort']=='high'
