"""Limited upright seating-front cue; no model calls."""
import numpy as np

def seating_front(points):
    """Category-specific coarse-shape cue, not a universal semantic-front model.

    Compare upper height at opposite sides. A tall back and low seating opening
    provide direction; symmetric/ambiguous profiles remain unknown.
    """
    p=np.asarray(points,float)
    if p.ndim!=2 or p.shape[1]!=3:return {'status':'unknown','reason':'invalid_point_shape'}
    p=p[np.isfinite(p).all(1)]
    if len(p)<32:return {'status':'unknown','reason':'insufficient_shape_samples'}
    low,high=np.percentile(p,[1,99],axis=0)
    height=high[2]-low[2]
    if height<1e-8 or np.min(high[:2]-low[:2])<1e-8:return {'status':'unknown','reason':'degenerate_shape'}
    candidates=[]
    for axis in [0,1]:
        profiles=[]
        for band in [.15,.2,.25]:
            width=high[axis]-low[axis]
            a=p[p[:,axis]<low[axis]+band*width]
            b=p[p[:,axis]>high[axis]-band*width]
            profiles.append((np.percentile(b[:,2],90)-np.percentile(a[:,2],90))/height)
        candidates.append({'axis':axis,'height_gap_fraction':float(np.median(profiles)),
                           'band_gaps':list(map(float,profiles))})
    best=max(candidates,key=lambda r:abs(r['height_gap_fraction']))
    if abs(best['height_gap_fraction'])<.12 or min(best['band_gaps'])*max(best['band_gaps'])<=0:
        return {'status':'unknown','profiles':candidates}
    front=np.zeros(3);front[best['axis']]=-np.sign(best['height_gap_fraction'])
    return {'status':'estimated','front_local':front.tolist(),'profiles':candidates,
            'method':'upright_seating_back_height_vs_opening','not_calibrated_confidence':True}
