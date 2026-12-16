"""CPU-only paired windows. Boxes nominate evidence; they never certify visibility.

No detector, segmenter, learned geometry, model call or scene write is performed.
"""
from pathlib import Path
import math
import re
import numpy as np
from PIL import Image, ImageDraw
from native3d.runtime.storage import write

PROTOCOL = 'fixed_visual_windows_v1'


def protected_subject(item):
    """Coverage routing by asset semantics, never problem/method classification."""
    return item.get('importance')=='primary' and (item.get('direction_sensitive') is True or bool(re.search(
        r'\b(car|vehicle|chair|armchair|seat|sofa|couch|kiosk|cabinet|cupboard|machine|boat|ship|workbench)\b',
        str(item.get('category','')).lower())))


def box(value):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        b = [float(x) for x in value]
    except (TypeError, ValueError, OverflowError):
        return None
    if not all(math.isfinite(x) for x in b) or not (0 <= b[0] < b[2] <= 1 and 0 <= b[1] < b[3] <= 1):
        return None
    return b


def fraction(b, window):
    x0,y0,x1,y1=b; a,c,d,e=window
    return max(0,min(x1,d)-max(x0,a))*max(0,min(y1,e)-max(y0,c))/max(1e-12,(x1-x0)*(y1-y0))


def current_raster_bounds(bounds):
    """Clip projected boxes for viewing; preserve raw geometry elsewhere."""
    out={};clipped=[]
    for key,value in bounds.items():
        if not isinstance(value,(list,tuple)) or len(value)!=4:continue
        try:b=[float(v) for v in value]
        except (TypeError,ValueError):continue
        if not all(math.isfinite(v) for v in b) or b[0]>=b[2] or b[1]>=b[3]:continue
        visible=[max(0.,b[0]),max(0.,b[1]),min(1.,b[2]),min(1.,b[3])]
        if not box(visible):continue
        out[key]=visible
        if visible!=b:clipped.append(key)
    return out,clipped


def canvas(image, long_side):
    ratio = long_side / max(image.size)
    return image.resize(tuple(max(1, round(v*ratio)) for v in image.size), Image.Resampling.LANCZOS)


def choose_windows(size, items, *, count=3, width=512, height=384):
    """Greedy weighted maximum coverage, then two coordinate-exchange passes.

    Fixed aspect windows fit small/portrait canvases by padding on export, not
    by stretching pixels. The objective counts each asset at most once.
    """
    W,H=size; w,h=min(width,W),min(height,H)
    def centered(x,y):
        x=max(0,min(W-w,round(x-w/2)));y=max(0,min(H-h,round(y-h/2)))
        return (x,y,x+w,y+h)
    step=max(16,min(w,h)//6)
    xs=sorted(set(range(0,max(1,W-w+1),step))|{W-w})
    ys=sorted(set(range(0,max(1,H-h+1),step))|{H-h})
    candidates={(x,y,x+w,y+h) for x in xs for y in ys}
    usable=[i for i in items if box(i.get('reference_bbox_xyxy'))]
    for i in usable:
        b=i['reference_bbox_xyxy'];candidates.add(centered((b[0]+b[2])*W/2,(b[1]+b[3])*H/2))
    # Graph-free fallback: fixed overlapping spatial coverage. Do not pretend
    # this is semantic density or run another model to manufacture boxes.
    if not usable:
        positions=[(.25,.67),(.75,.67),(.75,.27)] if W>=H else [(.35,.25),(.65,.65),(.35,.85)]
        result=[]
        for x,y in positions:
            b=centered(x*W,y*H)
            if b not in result:result.append(b)
        return result[:count], {'semantic_coverage':'unknown_no_reference_boxes','objective':None}
    candidates=sorted(candidates); norm=[[a/W,b/H,c/W,d/H] for a,b,c,d in candidates]
    q=np.array([[fraction(i['reference_bbox_xyxy'],c) for i in usable] for c in norm])
    weights=np.array([min(3.,max(.25,float(i.get('visual_weight',2. if i.get('importance')=='primary' else 1.)))) for i in usable])
    # Many facade/shelf components must not multiply a host's local attention
    # budget. They remain individual coverage entries and image evidence.
    parents={i.get('parent_id') for i in usable if i.get('parent_id')}
    for parent in parents:
        children=[j for j,i in enumerate(usable) if i.get('parent_id')==parent]
        total=float(weights[children].sum())
        if total>4.:weights[children]*=4./total
    # Oversized structure belongs to the whole-image observer. Partial facade
    # coverage must not dominate fully inspectable foreground hosts.
    weights*=np.where(q.max(axis=0)<.8,.25,1.)
    # Prefer substantial containment: 20% slivers are poor direction evidence.
    utility=q*q+.5*(q>=.8)
    protected=np.array([protected_subject(i) for i in usable]) & (q.max(axis=0)>=.8)
    # A lexicographic coverage constraint: manufacturing/seat/entry primary
    # hosts cannot lose to any number of small decorative components.
    protection=(float(weights.sum())*2+1)*protected
    def objective(values):return (values*weights).sum(axis=1)+((values>=1.14)*protection).sum(axis=1)
    chosen=[]; best=np.zeros(len(usable))
    for _ in range(min(count,len(candidates))):
        gains=objective(np.maximum(best,utility))-objective(best[None,:])[0]
        if chosen:gains[chosen]=-1
        j=int(gains.argmax());chosen.append(j);best=np.maximum(best,utility[j])
    for _ in range(2):
        for k in range(len(chosen)):
            rest=[v for n,v in enumerate(chosen) if n!=k]
            base=utility[rest].max(axis=0) if rest else np.zeros(len(usable))
            scores=objective(np.maximum(base,utility))
            if rest:scores[rest]=-1
            chosen[k]=int(scores.argmax())
    return [candidates[j] for j in chosen], {'semantic_coverage':'reference_box_proxy','objective':round(float((utility[chosen].max(axis=0)*weights).sum()),5),
        'weight_policy':'bounded_parent_attention_v2_protected','protected_instance_ids':[i['instance_id'] for j,i in enumerate(usable) if protected[j]]}


def overview_images(reference, current, folder):
    images = []
    for label, path in [('reference', reference), ('current', current)]:
        with Image.open(path) as image:
            image.thumbnail((768, 768), Image.Resampling.LANCZOS)
            out = Path(folder) / (label + '_overview.png')
            image.convert('RGB').save(out)
            images.append(str(out.resolve()))
    return images


def split_windows(size, items, bounds):
    """Choose one balanced seam maximizing same-side containment in both images."""
    w, h = size
    length = max(size)
    matches = [(box(i.get('reference_bbox_xyxy')), bounds.get(i['instance_id'])) for i in items]
    matches = [(b, c) for b, c in matches if b]
    def score(pos):
        v = pos / length
        intervals = [(0, 0, v, 1), (v, 0, 1, 1)] if w >= h else [(0, 0, 1, v), (0, v, 1, 1)]
        total = 0.
        for b, c in matches:
            ref = max(fraction(b, region) for region in intervals)
            paired = max(min(fraction(b, region), fraction(c, region)) for region in intervals) if c else ref
            total += (ref**2 + 2 * paired**2) / 3
        return total / max(1, len(matches)) - .2 * abs(v - .5)
    pos = max(sorted({round(length * (64 + i) / 160) for i in range(33)}), key=score)
    windows = ([(0, 0, pos, h), (pos, 0, w, h)] if w >= h else
               [(0, 0, w, pos), (0, pos, w, h)])
    return windows, {'axis': 'x' if w >= h else 'y', 'split': pos / length,
                     'semantic_coverage': 'reference_box_proxy' if matches else 'unknown_no_reference_boxes',
                     'objective': round(score(pos), 5), 'reference_box_count': len(matches)}


def assign_regions(pairs, items, bounds, clipped):
    """One owner per localized object. A crop boundary cannot prove absence."""
    handoff = []
    for p in pairs:
        p['owner_ids'] = []
    for i in items:
        iid = i['instance_id']
        b, c = box(i.get('reference_bbox_xyxy')), bounds.get(iid)
        if not b and not c:
            handoff.append(iid)
            continue
        def containment(p):
            ref = fraction(b, p['reference_roi']) if b else 0.
            cur = fraction(c, p['current_roi']) if c else 0.
            return min(ref, cur), ref, cur
        owner = max(pairs, key=containment)
        paired, ref, cur = containment(owner)
        owner['owner_ids'].append(iid)
        if paired < .8 or iid in clipped:
            handoff.append(iid)
    return handoff


def prepare_regions(reference, current, graph, folder, *, current_bounds=None, config=None, bounds_source='scene_projected_bounds', hints=None):
    cfg=config or {};folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    long_side=int(cfg.get('long_side',1280));width=int(cfg.get('width',512));height=int(cfg.get('height',384));count=int(cfg.get('count',3))
    if not (256<=long_side<=2048 and 128<=width<=long_side and 128<=height<=long_side and 1<=count<=6):
        raise ValueError('Invalid fixed visual window dimensions/count')
    ref=canvas(Image.open(reference).convert('RGB'),long_side);cur=canvas(Image.open(current).convert('RGB'),long_side)
    items=graph.get('inventory',[]);by_id={i['instance_id']:i for i in items};bounds,scene_clipped=current_raster_bounds(current_bounds or {})
    split = cfg.get('local_strategy') == 'adaptive_split'
    if split:
        hints = hints or {}
        boxes = hints.get('boxes', {})
        items = [{**i, 'reference_bbox_xyxy': box(i.get('reference_bbox_xyxy')) or box(boxes.get(i['instance_id']))}
                 for i in items]
        by_id = {i['instance_id']: i for i in items}
        windows, meta = split_windows(ref.size, items, bounds)
        meta['sidecar_status'] = hints.get('status', 'no_sidecar')
    else:
        windows,meta=choose_windows(ref.size,items,count=count,width=width,height=height)
    global_paths=[]
    for name,im in [('reference',ref),('current',cur)]:
        p=folder/(name+'_full.png');im.save(p);global_paths.append(str(p.resolve()))
    locator=Image.new('RGB',(ref.width+cur.width,max(ref.height,cur.height)+26),'white');locator.paste(ref,(0,26));locator.paste(cur,(ref.width,26));draw=ImageDraw.Draw(locator)
    draw.text((4,4),'REFERENCE | CURRENT: context locators, not aligned pixels',fill='black')
    pairs=[]
    for n,r in enumerate(windows):
        rid='R'+str(n+1);nr=[r[0]/ref.width,r[1]/ref.height,r[2]/ref.width,r[3]/ref.height]
        members=[i['instance_id'] for i in items if box(i.get('reference_bbox_xyxy')) and fraction(i['reference_bbox_xyxy'],nr)>=.2]
        matched=[{**by_id[i],'reference_bbox_xyxy':bounds[i]} for i in members if box(bounds.get(i))]
        if split:
            c = tuple(round(v * dim) for v, dim in zip(nr, cur.size * 2))
            mapping = 'shared_normalized_partition'
            width, height = max(r[2]-r[0], c[2]-c[0]), max(r[3]-r[1], c[3]-c[1])
        elif matched:
            opts,_=choose_windows(cur.size,matched,count=1,width=width,height=height);c=opts[0];mapping=bounds_source
        else:
            # Same normalized context is a search region, not an instance match.
            cx=(nr[0]+nr[2])*cur.width/2;cy=(nr[1]+nr[3])*cur.height/2
            x=max(0,min(max(0,cur.width-width),round(cx-width/2)));y=max(0,min(max(0,cur.height-height),round(cy-height/2)))
            c=(x,y,min(cur.width,x+width),min(cur.height,y+height));mapping='normalized_search_only'
        nc=[c[0]/cur.width,c[1]/cur.height,c[2]/cur.width,c[3]/cur.height]
        paths=[]
        for side,im,roi in [('reference',ref,r),('current',cur,c)]:
            crop=im.crop(roi);out=Image.new('RGB',(width,height),'white');out.paste(crop,(0,0))
            p=folder/(rid+'_'+side+'.png');out.save(p);paths.append(str(p.resolve()))
        pair_image=Image.new('RGB',(2*width,height+22),'white');pair_draw=ImageDraw.Draw(pair_image)
        pair_draw.text((4,3),rid+' REFERENCE | CURRENT (different original coordinates)',fill='black')
        for j,p in enumerate(paths):
            with Image.open(p) as crop:pair_image.paste(crop,(j*width,22))
        pair_path=folder/(rid+'_pair.png');pair_image.save(pair_path)
        draw.rectangle((r[0],r[1]+26,r[2]-1,r[3]+25),outline='red',width=3);draw.text((r[0]+4,r[1]+29),rid,fill='red')
        draw.rectangle((ref.width+c[0],c[1]+26,ref.width+c[2]-1,c[3]+25),outline='red',width=3);draw.text((ref.width+c[0]+4,c[1]+29),rid,fill='red')
        current_partial=[i for i in members if box(bounds.get(i)) and fraction(bounds[i],nc)<.8]
        reference_partial=[i for i in members if fraction(by_id[i]['reference_bbox_xyxy'],nr)<.8]
        pairs.append({'region_id':rid,'reference_roi':nr,'current_roi':nc,'image_paths':paths,'pair_path':str(pair_path.resolve()),'instance_ids':members,
                      'mapping':mapping,'current_partial_ids':current_partial,'reference_partial_ids':reference_partial,
                      'matching_limit':'A search window never proves identity or absence; clipping by this window is not scene clipping.'})
    locator_path=folder/'locators.png';locator.save(locator_path)
    coverage=[]
    for i in items:
        b=box(i.get('reference_bbox_xyxy'))
        f=max((fraction(b,p['reference_roi']) for p in pairs),default=0) if b else None
        coverage.append({'instance_id':i['instance_id'],'bbox_fraction':round(f,3) if f is not None else None,
                         'status':'unknown' if f is None else 'full_bbox' if f>=.8 else 'partial_bbox' if f>0 else 'not_covered'})
    result={'protocol':PROTOCOL,'window_size':[width,height],'reference_canvas':list(ref.size),'current_canvas':list(cur.size),
            'global_images':global_paths,'locator_path':str(locator_path.resolve()),'regions':pairs,'coverage':coverage,'current_scene_clipped_ids':scene_clipped,
            'coverage_gaps':[c['instance_id'] for c in coverage if c['status'] in ('not_covered','unknown')],**meta,
            'protected_coverage_gaps':[c['instance_id'] for c in coverage if c['instance_id'] in meta.get('protected_instance_ids',[]) and c['status']!='full_bbox'],
            'limits':['Bounding-box coverage is not visibility, matching, direction evidence or a verification pass.',
                      'Full-image inspection retains responsibility for large and uncovered assets.'],'sam_calls':0}
    if split:
        result.update(protocol='paired_partition_v1', window_size=None,
                      handoff_ids=assign_regions(pairs, items, bounds, scene_clipped))
    write(folder/'visual_regions.json',result);return result
