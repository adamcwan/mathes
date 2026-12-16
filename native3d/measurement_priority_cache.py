"""Reuse adjudicated physical impact only with matching geometry dependencies."""
import hashlib,json


def signature(state,row,version):
    stored=state.get('versions',{}).get(str(version),{})
    manifest=state.get('manifest',{}) if version==state.get('version') else stored.get('manifest',{})
    bindings=state.get('asset_bindings',[]) if version==state.get('version') else stored.get('asset_bindings',[])
    by={b['instance_id']:b for b in bindings};objects=manifest.get('objects',{});facts=[]
    for iid in row.get('objects',[]):
        b=by.get(iid)
        if not b or b.get('represented_by'):return None
        names=set(b.get('objects',[]))
        for _ in range(len(objects)+1):
            more={name for name,o in objects.items() if o.get('parent') in names}-names
            if not more:break
            names.update(more)
        parts=[]
        for name in sorted(names):
            o=objects.get(name,{})
            if o.get('type')=='MESH':
                if not o.get('geometry_sha256'):return None
                parts.append([name,o['geometry_sha256'],o.get('matrix_world'),o.get('visible'),o.get('parent')])
        if not parts:return None
        facts.append([iid,sorted(b.get('objects',[])),parts])
    if not facts:return None
    return hashlib.sha256(json.dumps([row.get('kind'),facts],sort_keys=True).encode()).hexdigest()


def current_impacts(state):
    out={};cache={};ref=state.get('reference_sha256') or state.get('recommendation_closure',{}).get('reference_sha256')
    for report in reversed(state.get('reports',[])):
        # Do not import pre-fair-scoring heuristic magnitudes into the new queue.
        if report.get('stale') or report.get('snapshot',{}).get('reference_sha256')!=ref:continue
        if report.get('coverage',{}).get('review_workset',{}).get('protocol')!='fair_review_v1':continue
        if report.get('snapshot',{}).get('graph_version')!=state.get('graph_version'):continue
        rows={r['issue_id']:r for r in report.get('issues',[])}
        for rating in report.get('repair_experience',{}).get('priority_assessments',[]):
            iid=rating.get('issue_id');row=rows.get(iid,{})
            if iid in out or not row.get('kind','').startswith('physics'):continue
            version=report.get('verified_version');key=(iid,version)
            current_key=(iid,state['version'])
            if key not in cache:cache[key]=signature(state,row,version)
            if current_key not in cache:cache[current_key]=signature(state,row,state['version'])
            if cache[key] and cache[key]==cache[current_key]:
                out[iid]={'score':rating['score'],'verification_id':report['verification_id'],
                          'source_version':version,'geometry_dependencies_sha256':cache[key]}
    return out
