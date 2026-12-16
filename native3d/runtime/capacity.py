"""Account capacity, request-level admission and per-run budgets are distinct."""
from contextlib import contextmanager, ExitStack
import hashlib
from pathlib import Path
import time
from native3d.runtime.execution import remaining_timeout


def _positive(n,key,upper=None):
    if type(n) is not int or n<1 or (upper and n>upper):
        raise ValueError(f'{key} must be a positive integer'+(f' <= {upper}' if upper else ''))
    return n


def summary(c, *, installed=False):
    """Use the same account identity and group rules as the persistent pool."""
    from native3d.creator.resources import configured_accounts
    meta=c.get('mathes',{})
    batch=c['creator_batch']
    result={}
    for stage in ('image','mesh'):
        ceiling=batch[stage+'_stage_slots']
        if stage=='mesh' and c['generation']['mesh_provider'] in ('triposr','trellis'):
            n=meta.get('limits',{}).get('local_gpu',1)
            result[stage]=dict(source='local_gpu',effective=n)
            continue
        if installed:
            accounts=configured_accounts(c,stage=stage)
        else:
            rows=meta.get('pools',{}).get(stage,c.get('creator_resources',{}).get('accounts',[]))
            accounts=[{'id':row['id'],'quota_group':row.get('quota_group') or row['id'],
                       'limits':{'mesh':row.get('mesh_slots',3),'image':row.get('image_slots',6)}} for row in rows]
        groups={}
        seen=set()
        for a in accounts:
            group=a['quota_group']
            if not isinstance(a['id'],str) or not a['id'] or a['id'] in seen:
                raise ValueError('Missing or duplicate account ID in '+stage)
            seen.add(a['id'])
            limits=a['limits']
            if any(type(v) is not int or v<0 for v in limits.values()):
                raise ValueError('Invalid account capacity')
            if groups.setdefault(group,limits)!=limits:
                raise ValueError('Inconsistent capacity for aliases of one quota group')
        slots=_positive(sum(v[stage] for v in groups.values()),stage+' account capacity')
        amount=min(slots,ceiling) if ceiling is not None else slots
        result[stage]=dict(source='provider',configured=meta.get('limits',{}).get(stage,ceiling),
                           account_capacity=slots,effective=amount)
    from native3d.creator.batch import configured_job_budget
    dispatch = configured_job_budget(c) or batch.get('run_max_jobs')
    if dispatch is not None:
        _positive(dispatch,'run_max_jobs')
        for row in result.values():
            row['dispatcher']=dispatch
            row['effective']=min(row['effective'],dispatch)
    return result


def apply(c):
    meta=c['mathes']
    limits=meta['limits']
    _positive(limits.get('verifier_mesh_workers',4),'verifier_mesh_workers',8)
    _positive(limits.get('local_gpu',1),'local_gpu',32)
    _positive(limits.get('local_blender',3),'local_blender',32)
    batch=c['creator_batch']
    caps=summary(c)
    for name in ('mesh','image'):
        k=name+'_stage_slots'
        if batch[k] is None:batch[k]=caps[name]['effective']
        _positive(batch[k],k)
    # Keep the original dispatcher size for the reference configuration.
    # An explicit run budget always wins over a higher concurrency target.
    ceiling=max(x['effective'] for x in caps.values())
    if ceiling>32 and 'run_max_jobs' not in batch and not batch.get('run_job_budget',{}).get('enabled'):
        batch['run_max_jobs']=ceiling
    if 'run_max_jobs' in batch:_positive(batch['run_max_jobs'],'run_max_jobs')
    if batch.get('scheduling_protocol')!='stage_queues_v1':
        raise ValueError('User configurations require stage_queues_v1')
    vc=c['verification']
    def bind(api,lane):
        cap=limits.get(lane)
        provider_cap=api.get('max_concurrency')
        api['request_limits']=[]
        for key,count in ((lane,cap),('provider_'+str(api.get('provider_id')),provider_cap)):
            if count is None:continue
            suffix=hashlib.sha256(key.encode()).hexdigest()[:16]
            api['request_limits'].append((str(Path(meta['workspace'])/'limits'/suffix),_positive(count,key)))
        if not api['request_limits']:api.pop('request_limits')
    for api in (c['asset_generator'],c['asset_verifier'],c['clean_view_gate'],c['creator_correction']['api'],c['asset_cache']['api']):
        bind(api,'creator_llm')
    if c.get('decomposition',{}).get('enabled'):
        bind(c['decomposition']['api'],'creator_llm')
    bind(c['perception'],'perception_llm')
    bind(vc['api'],'verifier_llm')
    for row in vc['observer_apis'].values():
        if 'provider_id' in row:
            bind(row,'verifier_llm')
            row.setdefault('request_limits',[])
    if limits.get('local_gpu',1)>1:
        c['runtime']['MATHES_GPU_SLOTS']=str(limits['local_gpu'])
    return c


@contextmanager
def admission(api,timeout):
    """Queue time is charged to the original request budget, including on cancellation."""
    if not api.get('request_limits'):
        yield timeout
        return
    from .inference import inference_slot
    from native3d.runtime.execution import check_cancelled
    end=time.monotonic()+remaining_timeout(float(timeout))
    def remaining():
        check_cancelled()
        left=end-time.monotonic()
        if left<=0:raise TimeoutError('Request admission deadline reached')
        return remaining_timeout(left)
    with ExitStack() as stack:
        for directory,count in api['request_limits']:
            stack.enter_context(inference_slot(Path(directory),count,remaining()))
        yield remaining()
