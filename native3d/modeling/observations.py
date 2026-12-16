"""Recoverable, read-only post-commit contact checks and official rendering.

An observation has its own durable state. Retrying it never replays an edit,
acceptance or import, never calls a model, and never updates verification memory.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
from native3d.runtime.storage import read,write,locked,digest
from native3d.runtime.execution import check_cancelled


def signature(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


class SceneObservations:
    def __init__(self,service):self.service=service

    @staticmethod
    def validate(post_checks,render_view):
        if post_checks not in (None,'contacts'):raise ValueError('post_checks must be contacts or null')
        if render_view not in (None,'official'):raise ValueError('render_view must be official or null')

    def folder(self,run_id,oid):
        if not re.fullmatch(r'O[0-9a-f]{24}',oid):raise ValueError('Invalid observation ID')
        return self.service.paths(run_id).root/'observations'/oid

    def attach(self,run_id,base,version,post_checks,render_view,prior_checks=None):
        self.validate(post_checks,render_view)
        p=self.service.paths(run_id)
        with locked(p.lock):
            state=self.service._load(p);v=state['versions'][str(version)]
            if 'asset_bindings' not in v and state['version']!=version:
                raise ValueError('E_OBSERVATION_SNAPSHOT_UNAVAILABLE: no historical asset bindings')
            bindings=deepcopy(v.get('asset_bindings',state.get('asset_bindings',[])))
            graph=deepcopy(v.get('contact_graph',{'relations':(state.get('target_graph') or {}).get('relations',[])}))
            manifest=deepcopy(v['manifest']);sha=v['sha256']
            previous=state['versions'].get(str(v['parent']),{}) if v.get('parent') is not None else {}
            diff=base.get('diff') or self.service_diff(previous.get('manifest',{}),manifest)
            targets=self.targets(diff,bindings,manifest,graph)
            mapped={n for b in bindings for n in b['objects']}
            unmapped=[n for n in sum(diff.values(),[]) if n not in mapped and
                      manifest.get('objects',{}).get(n,{}).get('type') in ('MESH','CURVE','SURFACE','FONT')]
            spec={'version':version,'scene_sha256':sha,'post_checks':post_checks,'render_view':render_view,
              'bindings':bindings,'graph':graph,'targets':targets,'unmapped_changed_objects':sorted(set(unmapped))}
        oid='O'+signature(spec)[:24];folder=self.folder(run_id,oid);path=folder/'record.json'
        with locked(folder/'record.lock'):
            if not path.exists():
                write(path,{'observation_id':oid,**spec,'manifest':manifest,
                    'checks':{'status':'pending' if post_checks else 'not_requested','attempts':0},
                    'render':{'status':'pending' if render_view else 'not_requested','attempts':0},
                    'prior_checks':prior_checks})
        result=self.resume(run_id,oid)
        out={**base,**{k:result[k] for k in ('post_actions','observed_version','current_version','stale')}}
        out['context']=result['context'];out['edit_status']='committed'
        out['artifacts']=[*base.get('artifacts',[]),*result.get('artifacts',[])]
        return out

    @staticmethod
    def service_diff(before,after):
        from native3d.advisor.memory import scene_diff
        return scene_diff(before,after)

    @staticmethod
    def targets(diff,bindings,manifest,graph):
        from .scene_contract import asset_facts
        changed=set(sum((v for v in diff.values() if isinstance(v,list)),[]))
        selected={b['instance_id'] for b in bindings if changed.intersection(b['objects'])}
        neighbours=set(selected);facts=asset_facts(manifest,bindings)
        for edge in graph.get('relations',[]):
            if selected.intersection((edge['subject'],edge['target'])):neighbours.update((edge['subject'],edge['target']))
        for iid in selected:
            a=facts.get(iid)
            if not a:continue
            for other,b in facts.items():
                if all(a['bbox_min'][k]-.1<=b['bbox_max'][k] and b['bbox_min'][k]-.1<=a['bbox_max'][k] for k in range(3)):
                    neighbours.add(other)
        return sorted(neighbours)

    def contacts(self,p,record,folder):
        from native3d.perception.evidence_cache import mesh_probe
        from native3d.verifier.geometry.measurements import physics_checks
        prior=record.get('prior_checks') or {};version=record['version']
        reusable=(prior.get('scene_sha256')==record['scene_sha256'] and
                  prior.get('bindings_sha256')==signature(record['bindings']) and
                  prior.get('relations_sha256')==signature(record['graph'].get('relations',[])))
        prior_path=Path(prior.get('report_path',''))
        if reusable and prior_path.is_file() and prior.get('report_sha256')==digest(prior_path):
            report=read(prior_path)
            if report.get('status')=='completed':
                report=deepcopy(report);report['reused_post_import_checks']=True;return report
        wanted=set(record['targets'])
        if not wanted:
            return {'status':'partial' if record.get('unmapped_changed_objects') else 'completed','issues':[],'targets':[],
                    'unmapped_changed_objects':record.get('unmapped_changed_objects',[]),
                    'limitations':['No changed mapped geometry. Not a statement that the scene is collision-free.']}
        bindings=[b for b in record['bindings'] if b['instance_id'] in wanted]
        graph={'relations':[e for e in record['graph'].get('relations',[])
                            if e['subject'] in wanted and e['target'] in wanted]}
        measured=mesh_probe(self.service.engine,p.checkpoint(version),folder,bindings,graph,
                            record['manifest'],p.root/'state/probe_cache')
        report=physics_checks(measured);report.update(targets=sorted(wanted),scene_version=version)
        if measured.get('status')!='completed' or record.get('unmapped_changed_objects'):report['status']='partial'
        report['unmapped_changed_objects']=record.get('unmapped_changed_objects',[])
        report['limitations']=[*report.get('limitations',[]),
            'Static sampled contact evidence for changed mapped assets and neighbours; not independent Verifier adjudication.']
        return report

    def resume(self,run_id,oid,retry_failed=False):
        p=self.service.paths(run_id);folder=self.folder(run_id,oid);path=folder/'record.json'
        if not path.is_file():raise ValueError('Unknown observation ID')
        try:
            with locked(folder/'work.lock',timeout=.05):
                record=read(path)
                for stage in ('checks','render'):
                    task=record[stage]
                    if task['status']=='running':
                        task.update(status='interrupted',error='Previous worker ended before persisting completion')
                    if task['status']=='completed':
                        saved=Path(task['path'])
                        if not saved.is_file() or digest(saved)!=task['sha256']:
                            task.update(status='failed',error='E_OBSERVATION_ARTIFACT_CHANGED')
                    eligible=task['status']=='pending' or retry_failed and task['status'] in ('failed','partial','interrupted')
                    if not eligible or task['attempts']>=3:continue
                    task.update(status='running',attempts=task['attempts']+1);task.pop('error',None);write(path,record)
                    try:
                        check_cancelled()
                        if digest(p.checkpoint(record['version']))!=record['scene_sha256']:
                            raise ValueError('E_CHECKPOINT_CHANGED')
                        if stage=='checks':
                            report=self.contacts(p,record,folder/'contacts')
                            target=folder/'contacts.json';write(target,report)
                            task.update(status=report.get('status','partial'),issue_count=len(report.get('issues',[])),
                                        reused=bool(report.get('reused_post_import_checks')))
                            from native3d.verifier.reporting.issue_protocol import issue_card
                            task['findings']=[issue_card(x) for x in report.get('issues',[])[:3]]
                            for original,brief in zip(report.get('issues',[]),task['findings']):
                                measurement=original.get('measurement') or {}
                                brief['measurement'].update({k:measurement[k] for k in
                                  ('gap_lower_bound_m','measurement_basis','penetration_lower_bound_m') if k in measurement})
                                if measurement.get('witnesses'):brief['measurement']['witnesses']=measurement['witnesses'][:2]
                            task['coordinate_frame']='blender_world'
                            task['unmapped_changed_objects']=report.get('unmapped_changed_objects',[])[:12]
                        else:
                            manifest=record['manifest'];cid=manifest.get('active_camera')
                            if not cid or cid not in manifest.get('cameras',{}):
                                raise ValueError('E_OFFICIAL_CAMERA_REQUIRED: no fallback camera was chosen')
                            target=folder/'official.png';temporary=folder/'render_pending.png'
                            self.service.engine.render(p.checkpoint(record['version']),temporary,manifest['cameras'][cid],resolution=1024)
                            from PIL import Image
                            with Image.open(temporary) as im:im.verify()
                            temporary.replace(target);task.update(status='completed',camera_id=cid)
                        check_cancelled();task.update(path=str(target),sha256=digest(target))
                    except InterruptedError as exc:task.update(status='interrupted',error=str(exc))
                    except Exception as exc:task.update(status='failed',error=str(exc))
                    write(path,record)
        except TimeoutError:pass  # Another worker owns this observation, not the scene lock.
        return self.card(p,read(path),folder)

    def card(self,p,record,folder):
        with locked(p.lock):
            state=self.service._load(p);artifacts=[]
            for stage in ('checks','render'):
                task=record[stage]
                if task['status'] not in ('completed','partial') or not task.get('path'):continue
                path=Path(task['path'])
                if not path.is_file() or digest(path)!=task.get('sha256'):continue
                a=p.artifact(path,record['version'],'image' if stage=='render' else 'deterministic_checks')
                state['artifacts'][a['artifact_id']]=a;artifacts.append(a)
            self.service._save(p,state)
            statuses={record[k]['status'] for k in ('checks','render')}
            status='running' if statuses.intersection({'running','pending'}) else 'partial' if statuses.intersection({'failed','partial','interrupted'}) else 'completed'
            summary={'observation_id':record['observation_id'],'status':status,'targets':record['targets'],
                'checks':deepcopy(record['checks']),'render':deepcopy(record['render']),
                'record_path':str(folder/'record.json'),'scene_edited':False,'visual_verification_run':False,
                'recovery':{'tool':'resume_scene_observation','run_id':p.root.name,
                            'observation_id':record['observation_id'],'retry_failed':True,'max_attempts_per_stage':3}}
            return self.service._card(p,state,post_actions=summary,observed_version=record['version'],
                  current_version=state['version'],stale=state['version']!=record['version'],artifacts=artifacts)
