"""Stable operation indices and deterministic clustering for optional similarity hints."""
import math

from .compact_policy import key

KINDS = ['root_pose', 'uniform_scale', 'quality_replacement', 'geometry_edit',
         'material_edit', 'camera', 'lighting', 'combined', 'unknown',
         'procedural_rebuild']


def vectors(b, docs, cfg, *, embed):
    cache = b['embeddings']; namespace = [cfg.get(k) for k in ('provider','base_url','model','revision')]
    if not cfg.get('model') or not cfg.get('revision'):
        raise ValueError('advisor_embedding requires an explicit model and revision')
    keys = {d['id']:key([namespace,d['text']]) for d in docs}
    missing = {keys[d['id']]:d['text'] for d in docs if keys[d['id']] not in cache}
    if missing:
        values = embed(list(missing.values()), cfg)
        if len(values) != len(missing): raise ValueError('Embedding count mismatch')
        staged = {}
        for k,v in zip(missing,values):
            if not v or any(type(x) not in (int,float) or not math.isfinite(x) for x in v):
                raise ValueError('Invalid embedding vector')
            norm = math.sqrt(sum(x*x for x in v))
            if not norm: raise ValueError('Zero embedding vector')
            staged[k] = [x/norm for x in v]
        cache.update(staged)
    out = {d['id']:cache[keys[d['id']]] for d in docs}
    if len({len(v) for v in out.values()}) > 1: raise ValueError('Embedding dimensions changed; change revision')
    return out, len(missing)


def average_linkage(ids, vecs, threshold=.28):
    """Cosine distance; average over all cross-cluster pairs, deterministic ties."""
    clusters = [[i] for i in sorted(ids)]
    distances = {(a,b):max(0.,min(2.,1-sum(x*y for x,y in zip(vecs[a],vecs[b]))))
                 for a in ids for b in ids}
    while len(clusters) > 1:
        options = [(sum(distances[a,b] for a in left for b in right)/(len(left)*len(right)), i,j)
                   for i,left in enumerate(clusters) for j,right in enumerate(clusters) if j>i]
        distance,i,j = min(options)
        if distance > threshold: break
        clusters[i] = sorted(clusters[i]+clusters[j]); clusters.pop(j)
    return clusters
