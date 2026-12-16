"""Reuse a successful assessment only for byte-identical inputs and policy."""
from dataclasses import asdict,is_dataclass
import hashlib
import json
from pathlib import Path
import sys
import time

from .storage import locked,read,write,digest as path_digest
from .execution_limits import remaining_timeout


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,
                                    allow_nan=False).encode('utf-8')).hexdigest()


def file_digest(path):
    # Meshes/Blends can be large. Preserve the exact digest without loading
    # twelve entire candidates into memory concurrently.
    return path_digest(Path(path))


def review_key(reviewer,request,images,*,image_sha256s=None):
    try:
        config=asdict(reviewer.config) if is_dataclass(reviewer.config) else dict(reviewer.config)
        backend=reviewer.backend
        settings={k:getattr(backend,k) for k in ['model','base_url','reasoning_effort',
                                               'temperature','max_completion_tokens']}
        policy=Path(sys.modules[type(reviewer).__module__].__file__)
        from . import inference
        paths=[policy,Path(inference.__file__)]
        if config.get('delivery_policy')=='binary_v1':
            from . import creator_delivery
            paths.append(Path(creator_delivery.__file__))
        payload={'revision':1,'config':config,'backend':settings,'request':request,
                 'policy':[file_digest(p) for p in paths],
                 'images':list(image_sha256s) if image_sha256s is not None else [file_digest(p) for p in images]}
        return digest(payload)
    except (AttributeError,TypeError,ValueError,OSError,KeyError):
        # A remote/missing image or unknown model configuration is not a cache
        # hit. Never infer content equality from a path or URL alone.
        return None


def cached_anchor_gate(gate,*,reviewer,folder,request,on_hit=None,max_age_seconds=21600):
    folder=Path(folder)
    def run(**kwargs):
        key=review_key(reviewer,{**request,**kwargs},
                       [request['reference_image_uri'],kwargs['candidate_path']])
        if key is None:return gate(**kwargs)
        path=folder/(key[:12]+'.json')
        with locked(folder/(key[:12]+'.lock'),timeout=remaining_timeout(900)):
            old=None
            try:
                old=read(path)
                valid=bool(old and old['key']==key and 0<=time.time()-old['created_epoch']<=max_age_seconds
                           and old['report_digest']==digest(old['report']))
            except (ValueError,KeyError,TypeError,OSError):
                valid=False
            if valid:
                report=json.loads(json.dumps(old['report']))
                report['usage']={'total_tokens':0,'cached':True}
                report['review_cache']={'hit':True,'source_report_path':str(path),
                                        'source_report_digest':old['report_digest']}
                if on_hit:on_hit(report['review_cache'])
                return report
            # Never overwrite a different full key on a shortened-name collision.
            collision=bool(old and old.get('key') not in {None,key})
            report=gate(**kwargs)
            if (report.get('classification') in {'pass','borderline','hard_fail'}
                    and report.get('raw') and not report.get('error') and not collision):
                try:
                    write(path,{'key':key,'created_epoch':time.time(),'report':report,
                                'report_digest':digest(report)})
                except (ValueError,OSError):
                    pass
            return report
    return run
