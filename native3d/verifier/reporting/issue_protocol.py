"""Deterministic identity and evidence cards, independent of model verdicts."""
from __future__ import annotations
import copy
import hashlib
import json
from native3d.modeling.scene_contract import stable_issue


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def snapshot_identity(state):
    manifest=state['manifest']
    from native3d.runtime.storage import digest
    from pathlib import Path
    reference=state.get('reference_image')
    return {'scene_version':state['version'],'graph_version':state.get('graph_version',0),
            'registry_sha256':fingerprint(state.get('asset_bindings',[])),
            'camera_sha256':fingerprint({'active':manifest.get('active_camera'),'camera':manifest.get('cameras',{}).get(manifest.get('active_camera'))}),
            'reference_sha256':digest(Path(reference)) if reference else None}


SUPPORT_RELATIONS={'on','on_top_of','supported_by','hang','mounted_on','against'}


def canonical_key(issue):
    """Only merge predicates with the same meaning, never all errors on an asset."""
    kind=issue.get('kind','visual');m=issue.get('measurement') or {};objects=issue.get('objects',[])
    relation=m.get('relation')
    if kind=='physics_support_gap' or (kind=='semantic_relation' and (m.get('gap_m') is not None or m.get('support_absence_confirmed'))):
        relation=relation or 'on'
        relation={'on_top_of':'on','supported_by':'on','hangs_on':'mounted_on','hangs_from':'hang'}.get(relation,relation)
        # Support is directed. Do not merge a-on-b with b-on-a.
        return 'support_contact',tuple(objects),relation
    if kind.startswith('visual') and m.get('predicate'):
        # Explicit predicate avoids description-dependent IDs. Unlocalized findings
        # retain their IDs instead of collapsing unrelated unnamed objects.
        scope=m.get('finding_key')
        return kind,tuple(sorted(objects)),str(m['predicate'])+'|'+str(scope) if scope else str(m['predicate']) if objects else str(issue.get('issue_id'))
    return None


def merge_candidates(rows,history=()):
    groups={};aliases={}
    for raw in rows:
        row=copy.deepcopy(raw);key=canonical_key(row)
        iid=row.get('issue_id') or stable_issue(row.get('kind','visual'),row.get('objects',[]),row.get('description',''))
        row['issue_id']=iid;token=key or ('id',iid)
        if token not in groups:
            older=next((i for i in history if (key and canonical_key(i)==key) or i.get('issue_id')==iid),None)
            identity=(key[2]+'|'+repr(key[1])) if key and key[0]=='support_contact' else key[2] if key else None
            chosen=older['issue_id'] if older else (stable_issue(key[0],list(key[1]),identity) if key else iid)
            row.update(issue_id=chosen,aliases=sorted(set(row.get('aliases',[])+[iid])-{chosen}),
                       source_findings=[copy.deepcopy(raw)])
            groups[token]=row
        else:
            item=groups[token];item['source_findings'].append(copy.deepcopy(raw))
            item['aliases']=sorted(set(item['aliases']+[iid]+row.get('aliases',[]))-{item['issue_id']})
            item['evidence_ids']=sorted(set(item.get('evidence_ids',[])+row.get('evidence_ids',[])))
            item['confidence']=max(item.get('confidence',0),row.get('confidence',0))
        aliases[iid]=groups[token]['issue_id']
    # Different predicates/object scopes can resolve to one historical identity.
    # Consolidate AFTER historical matching, not just before it. Otherwise an
    # impossible N-row / N-1-identity adjudication contract reaches the model.
    unique={}
    for item in groups.values():
        iid=item['issue_id']
        if iid not in unique:
            unique[iid]=item;continue
        prior=unique[iid]
        for key in ('objects','aliases','evidence_ids'):
            prior[key]=sorted(set(prior.get(key,[])+item.get(key,[]))-{iid} if key=='aliases' else set(prior.get(key,[])+item.get(key,[])))
        prior['source_findings']+=item.get('source_findings',[])
        prior['confidence']=max(prior.get('confidence',0),item.get('confidence',0))
    return list(unique.values()),aliases


def issue_card(row):
    keys=('issue_id','aliases','kind','objects','description','severity','status','confidence','evidence_ids','recommendation','actionability','evidence_class','repair_group_id','evidence_currency','last_observed_version','recheck_reason')
    card={k:row[k] for k in keys if k in row}
    card['description']=card.get('description','')[:450]
    if 'recommendation' in card:card['recommendation']=card['recommendation'][:500]
    m=row.get('measurement') or {}
    card['measurement']={k:m[k] for k in ('gap_m','relation','facing_angle_deg','difference_deg','registration_status',
            'reference_visible_count','current_visible_count','predicate','finding_key','source_task','camera_depth_delta_m','horizontal_depth_delta_m',
            'reference_observation','current_observation',
            'gap_lower_bound_m','measurement_basis','base_coverage_ratio','near_contact_fraction','centre_proxy_margin_m',
            'base_samples','completed_base_samples','far_or_missing_support_samples','support_absence_confirmed',
            'min_sampled_support_gap_m','max_sampled_support_gap_m','support_search_distance_m','sampling_basis',
            'support_evidence_scope','mesh_clearance_threshold_m','invalid_support_samples','risk_flags') if k in m}
    if row.get('resolution_evidence'):
        resolution=row['resolution_evidence'];current=resolution.get('measurement',{});measured=current.get('measurement',current)
        card['resolution_evidence']={'branch':resolution.get('branch'),'current_measurement':{
            k:measured[k] for k in ('gap_m','relation','facing_angle_deg','difference_deg','current_count','satisfied') if k in measured},
            'explanation':str(current.get('explanation',''))[:400]}
    return card


def compact_graph(graph,targets=None):
    if not graph:return None
    selected=set(targets or [])
    edges=graph.get('relations',[])
    if selected:
        edges=[e for e in edges if selected.intersection((e['subject'],e['target']))]
        selected.update(x for e in edges for x in (e['subject'],e['target']))
    choose=lambda x:not selected or x['instance_id'] in selected
    return {k:graph[k] for k in ('graph_version','summary','coordinate_frame','units','scene','coverage','uncertainties','layout_review','count_constraints') if k in graph} | {
        'inventory':[x for x in graph.get('inventory',[]) if choose(x)],'relations':edges,
        'estimated_layout':[x for x in graph.get('estimated_layout',[]) if choose(x)],
        'omitted_history':bool(graph.get('refinement_history'))}
