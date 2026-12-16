"""Optional run-local text clustering for the existing Global and Taxonomy reviews.

The CPU worker owns the encoder and caches. Review threads take a snapshot of
completed batches only. No waiting, network clients, ledger writes or decisions.
"""
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from threading import Lock
from time import perf_counter

from native3d.advisor.pipeline import average_linkage, vectors
from native3d.runtime.storage import write

MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
REVISION = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
FILES = {
    'tokenizer.json': 'be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037',
    'onnx/model_quint8_avx2.onnx': 'b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21',
}
MODEL_DIR = Path.home() / '.cache' / 'native3d' / 'advisor' / REVISION
ENCODER = dict(provider='onnx_cpu_mean_96_v1', model=MODEL, revision=REVISION)
PROBLEM_DISTANCE = .28
# Executed operations and abstract catalog rules can use different vocabulary.
STRATEGY_DISTANCE = .33
GLOBAL_GUIDE = ('Pairs [i,i,cosine] flag possible overlap only. Check each defect against the '
                'images, scope and evidence independently. Preserve separate conditions and return '
                'each original index. Similarity does not determine severity.')
TAXONOMY_GUIDE = ('Pairs [ref,ref,cosine] are tentative text clusters. Verify defect conditions '
                  'independently. For strategies compare actual basis, decision rule, intervention '
                  'and applicability. Split or ignore misleading pairs. Keep instance identities separate.')

# Independent of the verifier pool: its context manager must never join this work.
_WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix='advisor_cpu')


class _MiniLM:
    def __init__(self):
        def checked(name):
            data = (Path(os.environ.get('MATHES_ADVISOR_DIR', MODEL_DIR)) / name).read_bytes()
            if sha256(data).hexdigest() != FILES[name]:
                raise ValueError('Advisor encoder checksum mismatch')
            return data

        tokenizer = checked('tokenizer.json')
        weights = checked('onnx/model_quint8_avx2.onnx')
        import onnxruntime as ort
        from tokenizers import Tokenizer
        self.tokens = Tokenizer.from_buffer(tokenizer)
        self.tokens.no_padding()
        self.tokens.enable_truncation(max_length=96)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        opts.add_session_config_entry('session.intra_op.allow_spinning', '0')
        self.session = ort.InferenceSession(weights, opts, providers=['CPUExecutionProvider'])

    def __call__(self, texts, config):
        import numpy as np
        result = []
        # Quantization scales depend on the input tensor. Encode one unpadded
        # sequence at a time so a cache entry is independent of other texts.
        for text in texts:
            ids = np.asarray([self.tokens.encode(text).ids], dtype=np.int64)
            hidden = self.session.run(None, dict(input_ids=ids, attention_mask=np.ones_like(ids),
                                                 token_type_ids=np.zeros_like(ids)))[0]
            result.append(hidden[0].mean(axis=0, dtype=np.float64).tolist())
        return result


@lru_cache(maxsize=1)
def _load():
    try:
        return _MiniLM(), None
    except Exception as exc:
        # Failed setup stays disabled until the next service start.
        return None, type(exc).__name__


@lru_cache(maxsize=8)
def _cache(run):
    return {'embeddings': {}}


def _encode(run, texts):
    start = perf_counter()
    encoder, error = _load()
    if error:
        return {}, dict(error=error)
    cache = _cache(run)
    docs = [dict(id=t, text=t) for t in texts]
    result, count = vectors(cache, docs, ENCODER, embed=encoder)
    entries = cache['embeddings']
    for k in list(entries)[:-512]:
        del entries[k]
    return result, dict(encoded=count, hits=len(texts)-count, ms=round((perf_counter()-start)*1000, 2))


def _text(*parts):
    return ' '.join(' '.join(p.split())[:220] for p in parts if isinstance(p, str) and p.strip())[:480]


def _operation(a):
    return _text(a.get('mechanism'), a.get('actual_operation'), a.get('motivation'))


def _card(c):
    return _text(c.get('rule'), c.get('action'), c.get('basis'))


def _problem_ids(card):
    return set(card.get('problem_type_ids') or ()) | {card.get('problem_type_id')}


def _pairs(groups, ready, current, distance):
    """Bound average linkage per compatible family, and degree at both ends."""
    scores = {}
    for group in groups.values():
        vec = {ref: ready[t] for ref, t in group.items() if t in ready}
        anchors = current.intersection(vec)
        if len(vec) < 2 or not anchors:
            continue
        def cosine(a, b):
            return min(1., sum(x*y for x, y in zip(vec[a], vec[b])))
        # Keep current rows first and shortlist the closest catalog entries.
        ids = sorted(anchors)[:16]
        if len(ids) < 16:
            others = sorted(vec.keys() - anchors, key=lambda b: (-max(cosine(a,b) for a in ids), b))
            ids += others[:16-len(ids)]
        for cluster in average_linkage(ids, vec, threshold=distance):
            for a, b in combinations(cluster, 2):
                if a in anchors or b in anchors:
                    score = cosine(a,b)
                    if score >= 1-distance:
                        scores[a,b] = score
    degree = defaultdict(int)
    pairs = []
    for (a,b), score in sorted(scores.items(), key=lambda item: (-item[1], item[0])):
        if degree[a] >= 2 or degree[b] >= 2:
            continue
        pairs.append([a,b,round(score,3)])
        degree[a] += 1
        degree[b] += 1
        if len(pairs) == 6:
            break
    return pairs


class SimilarityHints:
    def __init__(self, run):
        self.run = run
        self.jobs = []
        self.seen = set()
        self.events = []
        self.lock = Lock()

    def _submit(self, texts):
        with self.lock:
            batch = list(dict.fromkeys(t for t in texts if t and t not in self.seen))
            if batch or not self.jobs:
                self.jobs.append(_WORKER.submit(_encode, self.run, batch))
                self.seen.update(batch)

    def prefetch(self, batch, bank, history):
        """Start loading while official rendering and effect evaluation run."""
        from native3d.advisor.strategy.taxonomy import active, invalid_reason
        try:
            texts = [_text(r.get('description')) for r in history[:24] if not r.get('objects')]
            pids = set()
            for item in batch:
                q, a = item['issue'], item['attempt']
                if invalid_reason(a) or a.get('execution_failed'):
                    continue
                texts.extend([_text(q.get('description')), _operation(a)])
                pids.add(q.get('problem_type_id'))
            self._submit(texts)
            pids.discard(None)
            if not pids:
                return
            cards = bank['strategy_types']
            catalog = [c for _, c in sorted(cards.items()) if active(c)][:80]
            self._submit(_card(c) for c in catalog if pids & _problem_ids(c))
        except Exception as exc:
            self.events.append(dict(stage='history', error=type(exc).__name__))

    def observe(self, future):
        """Only speculate on scene-level descriptions as local observers finish."""
        try:
            results = future.result()['result'].get('f', [])
            self._submit(_text(r[4]) for r in results if isinstance(r, list) and len(r) >= 6 and r[0] == -1)
        except Exception as exc:
            self.events.append(dict(stage='observer', error=type(exc).__name__))

    def _snapshot(self):
        with self.lock:
            jobs = self.jobs[:]
        ready, stats = {}, []
        for job in jobs:
            if not job.done():
                stats.append(dict(pending=True))
                continue
            try:
                vectors_by_text, meta = job.result()
                ready.update(vectors_by_text)
                stats.append(meta)
            except Exception as exc:
                stats.append(dict(error=type(exc).__name__))
        return ready, stats

    def _review(self, stage, problems, methods, attempts, guide):
        texts = {t for groups in (problems, methods) for group in groups.values() for t in group.values() if t}
        self._submit(sorted(texts))
        ready, _ = self._snapshot()
        refs = {r for group in problems.values() for r in group}
        issues = _pairs(problems, ready, refs, PROBLEM_DISTANCE)
        strategies = _pairs(methods, ready, attempts, STRATEGY_DISTANCE)
        self.events.append(dict(stage=stage, available=len(texts & ready.keys()), texts=len(texts),
                                issues=len(issues), strategies=len(strategies)))
        if issues or strategies:
            hints = {'guide': guide}
            if issues:
                hints['issues'] = issues
            if strategies:
                hints['strategies'] = strategies
            return hints

    def global_review(self, candidates, stage):
        try:
            problems = defaultdict(dict)
            for row in candidates:
                if (row.get('objects') or row.get('context_objects') or row.get('presence_conflict')
                        or row.get('repair_owner_source') or row.get('relation_scope')):
                    continue
                if row['family'] not in ('camera','lighting') and row['subtype'] != 'background_structure':
                    continue
                text = next((_text(f.get('description')) for f in row['facets'] if f.get('description')), '')
                problems[row['family']][row['i']] = text
            return self._review(stage, problems, {}, set(), GLOBAL_GUIDE)
        except Exception as exc:
            self.events.append(dict(stage=stage, error=type(exc).__name__))

    def taxonomy(self, payload, questions, attempts, bank):
        try:
            problems, methods = defaultdict(dict), defaultdict(dict)
            current = set()
            pids = {}
            for ref, desc, family in payload['q']:
                problems[family][ref] = _text(desc)
                q = questions[ref]
                iid = q.get('issue_instance_id') or bank['aliases'].get(q['issue_id'])
                pids[ref] = bank['instances'].get(iid, {}).get('problem_type_id')
            executed = {c['attempt_id'] for c in bank['attempts'].values() if c.get('executed')}
            for a in payload['a']:
                ref = a['ref']
                scope = {pids.get(q) for q in a['q']}
                if len(scope) != 1 or None in scope or attempts[ref]['attempt_id'] not in executed:
                    continue
                methods[scope.pop()][ref] = _operation(a)
                current.add(ref)
            for sid, card in payload['catalog'].items():
                for pid in methods.keys() & _problem_ids(card):
                    methods[pid][sid] = _card(card)
            return self._review('taxonomy', problems, methods, current, TAXONOMY_GUIDE)
        except Exception as exc:
            self.events.append(dict(stage='taxonomy', error=type(exc).__name__))

    def save(self, folder):
        try:
            _, stats = self._snapshot()
            write(Path(folder)/'advisor_similarity.json', dict(encoder=ENCODER, batches=stats,
                  reviews=list(self.events)))
        except OSError:
            pass  # Optional diagnostics must not change verifier success.
