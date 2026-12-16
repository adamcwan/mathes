"""Conservative delimiter-only recovery of public model JSON; never invent data."""
import json
import re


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
