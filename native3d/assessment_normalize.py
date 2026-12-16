"""Deterministic public-protocol recovery. No inference, verdicts or scene writes."""
from copy import deepcopy
import json


def unique_rows(rows, key='issue_id'):
    """Identical duplicates are idempotent; conflicting keys affect only that key."""
    groups={}; errors=[]
    for row in rows or []:
        if not isinstance(row,dict) or not isinstance(row.get(key),str):
            errors.append({'error':'invalid_row_key'});continue
        groups.setdefault(row[key],[]).append(row)
    good=[]
    for ident,values in groups.items():
        signatures={json.dumps(v,sort_keys=True,ensure_ascii=False) for v in values}
        if len(signatures)==1:good.append(deepcopy(values[0]))
        else:errors.append({'id':ident,'error':'conflicting_duplicate'})
    return good,errors


def normalize_fields(result,schema):
    """Keep raw content separately; normalize aliases, never rewrite known values."""
    notes=[]
    def visit(value,definition,path):
        if not isinstance(definition,dict):return deepcopy(value)
        if isinstance(value,dict) and definition.get('type')=='object':
            value=deepcopy(value);props=definition.get('properties',{})
            # In categorized findings predicate is a redundant display label;
            # category/aspect supply identity and the full observations remain.
            label=value.get('predicate');limit=props.get('predicate',{}).get('maxLength')
            if isinstance(label,str) and isinstance(limit,int) and len(label)>limit and (
                    value.get('category') in props.get('category',{}).get('enum',[]) and
                    value.get('aspect') in props.get('aspect',{}).get('enum',[])):
                value['predicate']=label[:limit]
                notes.append({'path':path+'/predicate','original_chars':len(label),
                    'display_chars':limit,'raw_preserved':'response.json'})
            for alias,canonical in [('current_observation','current_cues'),('reference_observation','reference_cues')]:
                if alias in value and alias not in props and canonical in props:
                    extra=value.pop(alias)
                    if canonical not in value or value[canonical]==extra:
                        value[canonical]=extra;notes.append({'path':path,'alias':alias,'canonical':canonical})
                    else:
                        notes.append({'path':path,'error':'alias_conflict','field':alias,'raw_supplement':extra})
                        if 'verdict' in props and 'uncertain' in props['verdict'].get('enum',[]):value['verdict']='uncertain'
            if definition.get('additionalProperties') is False:
                for k in set(value)-set(props):
                    notes.append({'path':path+'/'+k,'error':'supplement_preserved','raw_supplement':value.pop(k)})
            return {k:visit(v,props.get(k,{}),path+'/'+k) for k,v in value.items()}
        if isinstance(value,list) and definition.get('type')=='array':
            return [visit(v,(definition.get('prefixItems') or [])[i] if i<len(definition.get('prefixItems',[])) else definition.get('items',{}) or {},path+'/'+str(i)) for i,v in enumerate(value)]
        return value
    return visit(result,schema,''),notes


def concise_schema(schema):
    """Evidence routing and evidence grade belong to the service, not the model."""
    out=deepcopy(schema)
    def visit(d):
        if not isinstance(d,dict):return
        props=d.get('properties',{})
        if 'outcome' in props and ('issue_id' in props or 'repair_slot' in props):
            for key in ('evidence_ids','evidence_level'):
                props.pop(key,None)
                d['required']=[k for k in d.get('required',[]) if k!=key]
        for v in d.values():
            if isinstance(v,dict):visit(v)
            elif isinstance(v,list):
                for a in v:visit(a)
    visit(out)
    methods=out.get('properties',{}).get('method_proposals',{}).get('items',{})
    if methods:methods['required']=['issue_id','method','reason']
    return out
