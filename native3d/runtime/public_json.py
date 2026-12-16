"""Recover and normalize structured model responses."""

import json
import re
from copy import deepcopy


def _score_literals(text, extra_fields=()):
    """Recover only unquoted, exact English integer score literals; no inference."""
    small='zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split()
    words={w:i for i,w in enumerate(small)}
    tens=['twenty','thirty','forty','fifty','sixty','seventy','eighty','ninety']
    for value,word in enumerate(tens,2):
        words[word]=value*10
        for i,w in enumerate(small[1:10],1):
            words[word+'-'+w]=value*10+i;words[word+' '+w]=value*10+i
    words['one hundred']=100
    edits=[]
    for _ in range(3):
        try:json.loads(text);break
        except json.JSONDecodeError as exc:
            prefix=text[:exc.pos]
            fields='|'.join(re.escape(k) for k in ('impact_score','current_impact_score','support_score',*extra_fields))
            if not re.search(r'"(?:'+fields+r')"\s*:\s*$',prefix):break
            quoted=False;escaped=False
            for ch in prefix:
                if quoted:
                    if escaped:escaped=False
                    elif ch=='\\':escaped=True
                    elif ch=='"':quoted=False
                elif ch=='"':quoted=True
            if quoted:break
            m=re.match(r'([A-Za-z]+(?:[- ][A-Za-z]+)?)\s*(?=[,}])',text[exc.pos:])
            if not m or m.group(1).lower() not in words:break
            token=m.group(1);value=words[token.lower()]
            edits.append({'offset':exc.pos,'from':token,'to':value,'reason':'exact_english_integer_score_literal'})
            text=text[:exc.pos]+str(value)+text[exc.pos+len(token):]
    return text,edits


def _tuple_score_literal(text, schema, error):
    """Exact lexical conversion only at a schema-declared 0..100 tuple score.

    Never rewrite quoted strings, asset references, arbitrary English prose or
    non-score columns. Full response/schema validation still follows.
    """
    stack=[];quoted=False;escaped=False
    for pos,ch in enumerate(text[:error.pos]):
        if quoted:
            if escaped:escaped=False
            elif ch=='\\':escaped=True
            elif ch=='"':quoted=False
            continue
        if ch=='"':quoted=True
        elif ch in '[{':stack.append((ch,pos))
        elif ch in ']}':
            if stack:stack.pop()
    if quoted or len(stack)!=3 or [x[0] for x in stack]!=['{','[','[']:return None
    match=re.search(r'"([^"\\]+)"\s*:\s*$',text[:stack[1][1]])
    if not match:return None
    spec=schema.get('properties',{}).get(match[1],{}).get('items',{})
    prior=text[stack[2][1]+1:error.pos].rstrip()
    if prior.endswith(','):prior=prior[:-1]
    try:column=len(json.loads('['+prior+']'))
    except json.JSONDecodeError:return None
    cols=spec.get('prefixItems',[])
    if column>=len(cols):return None
    col=cols[column]
    if col.get('type') not in ('number','integer') or col.get('minimum')!=0 or col.get('maximum')!=100:return None
    word=re.match(r'([A-Za-z]+(?:[- ][A-Za-z]+)?)\s*(?=[,\]])',text[error.pos:])
    if not word:return None
    converted,edits=_score_literals('{"s":'+word[1]+'}',('s',))
    if not edits:return None
    value=json.loads(converted)['s']
    fixed=text[:error.pos]+str(value)+text[error.pos+len(word[1]):]
    return fixed,{'offset':error.pos,'from':word[1],'to':value,'reason':'exact_schema_tuple_score_literal',
                  'field':match[1],'column':column}


def load_assessment_json(text, schema):
    def pairs(items):
        out={}
        for k,v in items:
            if k in out and out[k]!=v:raise ValueError('Conflicting duplicate JSON key: '+k)
            out[k]=v
        return out
    decoder=json.JSONDecoder(object_pairs_hook=pairs)
    try:return json.loads(text,object_pairs_hook=pairs),[]
    except json.JSONDecodeError as original:
        recovered=_tuple_score_literal(text,schema,original)
        if recovered:
            obj,edits=load_assessment_json(recovered[0],schema)
            return obj,[recovered[1],*edits]
        numeric=set()
        def collect(node):
            if isinstance(node,dict):
                for k,v in node.get('properties',{}).items():
                    types=v.get('type',[]);types=[types] if isinstance(types,str) else types
                    if k in ('s','score') and ('number' in types or 'integer' in types):numeric.add(k)
                for v in node.values():collect(v)
            elif isinstance(node,list):
                for v in node:collect(v)
        collect(schema)
        fixed,score_edits=_score_literals(text,numeric)
        if score_edits:
            obj,other_edits=load_assessment_json(fixed,schema)
            return obj,score_edits+other_edits
        try:
            obj,end=decoder.raw_decode(text)
            if isinstance(obj,dict) and text[end:].strip()=='}':
                return obj,[{'offset':end,'remove':'}','reason':'unique_complete_object_with_surplus_close'}]
        except json.JSONDecodeError:pass
        # A common public response closes its final row but omits the enclosing
        # top-level array before the next object property. Insert only that ].
        # Strings/numbers/keys/rows are untouched and strict schema validation
        # still follows. Truncation, missing values and other errors fail closed.
        stack=[];quoted=False;escaped=False;edits=[];keys=set(schema.get('properties',{}));decoder=json.JSONDecoder()
        for i,ch in enumerate(text):
            if quoted:
                if escaped:escaped=False
                elif ch=='\\':escaped=True
                elif ch=='"':quoted=False
                continue
            if ch=='"':quoted=True;continue
            if ch==',' and stack==['{','[']:
                j=i+1
                while j<len(text) and text[j].isspace():j+=1
                try:key,end=decoder.raw_decode(text,j)
                except json.JSONDecodeError:continue
                k=end
                while k<len(text) and text[k].isspace():k+=1
                if isinstance(key,str) and key in keys and k<len(text) and text[k]==':':
                    edits.append({'offset':i,'insert':']','reason':'close_top_level_array_before_next_property'});stack.pop()
            if ch in '{[':stack.append(ch)
            elif ch in '}]':
                expected='{' if ch=='}' else '['
                if not stack or stack[-1]!=expected:raise original
                stack.pop()
        if not edits or len(edits)>2 or stack or quoted:raise original
        fixed=text
        for edit in reversed(edits):fixed=fixed[:edit['offset']]+edit['insert']+fixed[edit['offset']:]
        try:return json.loads(fixed,object_pairs_hook=pairs),edits
        except json.JSONDecodeError:raise original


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
