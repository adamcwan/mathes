"""Model-facing delivery and receipts for frozen snapshots."""

from copy import deepcopy
import hashlib
import json
import shutil
from pathlib import Path

from native3d.runtime.storage import write, digest


REVISION = 'native3d_context_v13_service_evidence_20261105'
COMMON = set(('ok run_id run_root task_id task_status submission_accepted task_root '
 'protocol_revision specialist_workflow build_plan_id artifact_index resume_packet_path '
 'status resumed current_version observed_version verified_version before_version after_version construction_policy '
 'version graph_version graph_path target_graph_path full_report_path manifest_path '
 'error error_code error_type validation_error_count validation_errors_path binding_summary target_patch_summary '
 'stale stale_dimensions retryable recovery_path next_action deadline_epoch '
 'text total_chars offset next_offset json_pointer item_offset next_item_offset item_count '
 'result_path artifact_id unchanged context_revision action_id job_id summary scene_unchanged '
 'imported_job_ids restored_version edit_status bindings_count bindings_changed observation_id execution_profile verification_status quality_status coverage limitations construction_coverage unplanned_main_ids construction_warning delivery_snapshot identity_preflight').split())
STATUS_CONTEXT = set(('current_version latest_verified verification_current latest_full_verified latest_assessed_version '
 'total_relevant_issues review_issue_count diagnostic_count ranking_version suspended_repairs geometry_module_reports').split())


def select(data, keys):
    return {k:deepcopy(v) for k,v in data.items() if k in keys}


def select_contact_metrics(rows):
    return [select(x,{'subject','target','status','surface_intrusion_ratio_estimate','surface_intrusion_ratio_interval',
        'normalized_depth_lower_bound','sample_count','target_scope'}) for x in rows[:2]]


def issue(row,methods=False):
    out=select(row, set(('issue_id kind severity status objects description recommendation confidence '
       'repair_goal_id repair_budget_id goal_attempt_limit goal_attempt_exhausted related_scope_repairs priority_score impact_score repairability_bonus qualified_failures raw_priority_score repair_attempt_count attempt_penalty failure_extra_penalty repair_selection_status impact_source impact_reason recommended_method recent_repairs repair_goal execution_evidence actionability source_branches evidence_ids ranking_reasons member_issue_ids solution_experience evidence_currency last_observed_version').split()))
    if methods:
        out['prior_methods']=[select(e,{'action_id','intent','ok','error','addresses_issue_ids'}) for e in row.get('prior_methods',[])[-3:]]
    if row.get('measurement'):
        if len(json.dumps(row['measurement'],ensure_ascii=False))<=1800:out['measurement']=deepcopy(row['measurement'])
        else:out['measurement_available']=True
    for field in ('description','recommendation'):
        if isinstance(out.get(field),str) and len(out[field])>600:
            out[field]=out[field][:600];out[field+'_excerpt']=True
    return out


def issue_list(rows, limit=6,methods=False):
    critical=[r for r in rows if r.get('severity')=='critical']
    rest=[r for r in rows if r.get('severity')!='critical']
    return [issue(r,methods=methods) for r in critical+rest[:max(0,limit-len(critical))]]


def _result(data, operation):
    if not isinstance(data,dict):return deepcopy(data)
    keys=set(('status scope summary coordinate_frame units refinement_status inventory_count '
      'uncertainty_count full_report_path graph_path task_id job_id kind stage revision '
      'submission_accepted required_stage next_stage next_revision stage_status '
      'calibration_id based_on_version initial_bbox_rmse final_bbox_rmse initial_loss final_loss '
      'optimizer_converged camera accepted_version limitations error error_code '
      'candidate_revision report_path evidence_id image_paths image_roles wait '
      'checks missing_inputs completion_status ok tool job_id data asset_id published '
      'geometry_consistency acceptance_reason next_allowed_actions').split())
    keys.update({'layout_role','relations'})
    out=select(data,keys)
    if isinstance(data.get('data'),dict):
        out['data']=select(data['data'],{'job_id','asset_id','status','revision','candidate_revision',
            'error_code','error_message','next_allowed_actions','published','delivery_decision','review_required',
            'revision_available','visual_verdict','size_wdh_m','size_source','review_recovery'})
        for field in ['delivery_policy','acceptance_authority','non_blocking_differences']:
            if field in data['data']:
                out['data'][field]=deepcopy(data['data'][field][:3] if field=='non_blocking_differences' else data['data'][field])
        if 'non_blocking_differences' in data['data']:
            out['data']['non_blocking_difference_count']=len(data['data']['non_blocking_differences'])
    if 'inventory' in data:out['inventory_count']=len(data['inventory'])
    if 'inventory_index' in data:out['inventory_count']=len(data['inventory_index'])
    if data.get('layout_role')=='suggestion_only':
        rows=data.get('inventory_index',[])
        out['asset_catalog']={'columns':['id','name','role','parent'],
            'rows':[[r.get(k) for k in ('instance_id','label','role','parent_id')] for r in rows[:60]],
            'total_count':len(rows),'omitted_count':max(0,len(rows)-60)}
        edges=data.get('relations',[])
        out['relations']=deepcopy(edges[:80]);out['relation_count']=len(edges)
        out['omitted_relation_count']=max(0,len(edges)-80)
    if 'uncertainties' in data:
        out.update(uncertainties=data['uncertainties'][:3],uncertainty_count=len(data['uncertainties']))
    for field in ('geometry_review','refinement_review'):
        if isinstance(data.get(field),dict):
            out[field]=select(data[field],{'selection','inspected_bev','refine_job_id','geometry_job_id'})
            if data[field].get('reason'):out[field]['reason']=str(data[field]['reason'])[:500]
    if isinstance(data.get('layout_review'),dict):
        out['layout_review']=select(data['layout_review'],{'status','image_paths','index_path','item_count','unknown_positions'})
    if operation in {'get_specialist_task','await_specialist_result','prepare_verification','inspect_verification_evidence'}:
        return {k:deepcopy(v) for k,v in data.items() if k not in
                {'raw','samples','history','optimization_history','reference_bundle','generation_history'}}
    if operation in {'begin_perception','review_perception','inspect_reference_batch'} and data.get('protocol')=='native_perception_fast_v1':
        return deepcopy(data)
    return out


def project(result, detail='summary', operation=None, persist=True):
    if operation in {'fit_camera','fit_lighting'}:
        return {k:deepcopy(v) for k,v in result.items() if k not in {'output_hashes'}}
    if detail=='full':return deepcopy(result)
    if detail!='summary':raise ValueError('result_detail must be summary or full')
    if result.get('projection_revision')==REVISION:return deepcopy(result)
    root=result.get('run_root') or result.get('task_root')
    if not root:return deepcopy(result)
    card=select(result,COMMON)
    from native3d.runtime.profiles import RELEASE_ID,IMPLEMENTATION_REVISION
    card['release_id']=RELEASE_ID
    card['implementation_revision']=IMPLEMENTATION_REVISION
    card['projection_revision']=REVISION
    card['operation']=operation or result.get('operation') or 'receipt'
    pointer_counts={}
    context=result.get('context')
    discovery=operation in {'initialize','get_context'}
    verifier=operation=='submit_verification' or isinstance(result.get('report'),dict)
    if isinstance(context,dict):
        card['context']=select(context,STATUS_CONTEXT)
        if discovery or verifier:
            rows=context.get('recommendations',[]) or context.get('issues',[]) or []
            card['context']['recommendations']=issue_list(rows,result.get('requested_recommendation_limit',10),
                                                        methods=operation=='get_context' and bool(result.get('retrieval_scope')))
            card['context']['recommendation_count']=len(rows)
            pointer_counts['/context/recommendations']=len(rows)
        if operation=='get_context':
            for field in ('builder_history','review_issues','diagnostics'):
                rows=context.get(field,[]) or []
                if rows:
                    card['context'][field]=deepcopy(rows[:3])
                    pointer_counts['/context/'+field]=len(rows)
    if discovery:
        card.update(select(result,{'goal','reference_image','verification_scope','calibration','context_revision','unchanged'}))
    if operation=='get_context' and result.get('retrieval_scope'):
        card['retrieval_scope']=deepcopy(result['retrieval_scope'])
        for field in ('assets','target_graph','scene_manifest'):
            if field in result:card[field]=deepcopy(result[field])
    if 'result' in result:card['result']=_result(result['result'],operation)
    if isinstance(result.get('post_actions'),dict):
        post=result['post_actions'];card['post_actions']=select(post,{'observation_id','status','reason','checks','render',
             'record_path','scene_edited','visual_verification_run','recovery'})
        card['post_actions']['targets']=post.get('targets',[])[:12]
        card['post_actions']['target_count']=len(post.get('targets',[]))
    if isinstance(result.get('results'),list):
        card['results']=[_result(row,operation) for row in result['results'][:3]]
        pointer_counts['/results']=len(result['results'])
    if isinstance(result.get('decisions'),list):
        card['decisions']=deepcopy(result['decisions'][:3]);pointer_counts['/decisions']=len(result['decisions'])
    if 'build_plan' in result:
        plan=result['build_plan'];card['build_plan']=select(plan,{'plan_id','revision','status','scene_from_reference'})
        if 'units' in plan:card['build_plan']['unit_count']=len(plan['units'])
    if 'batch' in result:
        b=result['batch'];card['batch']=select(b,set(('batch_id kind status generation_status handoff_status '
          'plan_id based_on_scene_version manifest_path wait deadline_epoch imported_count imported_instances '
          'newly_imported_count already_imported_count error_code counts scene_imported '
          'qualified_import_complete next decision_required scope_note instance_counts job_budget').split()))
        if isinstance(b.get('asset_package'),dict):card['batch']['asset_package']=deepcopy(b['asset_package'])
        rows=b.get('items',[]);exceptions=[r for r in rows if r.get('review_required') or r.get('error_code') or r.get('error') or r.get('delivery_decision')=='reject']
        selected_routes=[dict(asset_id=r['asset_id'],**r['creator_route']) for r in rows if r.get('creator_route')]
        if selected_routes:card['batch']['creator_routes']=selected_routes
        card['batch'].update(item_count=len(rows),exception_count=len(exceptions),
            exceptions=[select(r,{'asset_id','job_id','status','error_code','error','error_message','review_required','delivery_decision','review_recovery'}) for r in exceptions[:3]])
        differences=[{'asset_id':r['asset_id'],'differences':r['non_blocking_differences'][:3],
                      'difference_count':r.get('non_blocking_difference_count',len(r['non_blocking_differences'])),
                      'action_required':False} for r in rows if r.get('delivery_decision')=='keep' and r.get('non_blocking_differences')]
        if differences:
            card['batch'].update(accepted_differences=differences[:3],accepted_difference_asset_count=len(differences))
            pointer_counts['/batch/accepted_differences']=len(differences)
        rejected=[{'asset_id':r['asset_id'],'reasons':r.get('rejection_reasons',[])[:3]} for r in rows if r.get('delivery_decision')=='reject']
        if rejected:
            card['batch'].update(rejected_assets=rejected[:3],rejected_asset_count=len(rejected))
            pointer_counts['/batch/rejected_assets']=len(rejected)
        if b.get('publication_exceptions'):card['batch']['publication_exceptions']=deepcopy(b['publication_exceptions'][:3])
        pointer_counts['/batch/items']=len(rows)
        if isinstance(b.get('decision_required'),list):
            card['batch']['decision_required']=deepcopy(b['decision_required'][:3])
            card['batch']['decision_required_count']=len(b['decision_required'])
            pointer_counts['/batch/decision_required']=len(b['decision_required'])
        if isinstance(b.get('import_result'),dict):
            imported=b['import_result']
            card['batch']['import_result']=select(imported,{'ok','action_id','scene_unchanged','error','before_version','after_version','diff_counts','imported_job_ids','replayed'})
            if 'imported_instances' in imported:
                card['batch']['import_result'].update(imported_instances=imported['imported_instances'][:12],imported_instance_count=len(imported['imported_instances']))
                pointer_counts['/batch/import_result/imported_instances']=len(imported['imported_instances'])
    if 'report' in result:
        r=result['report'];keys=set(('verification_id status summary verified_version current_version scope targets checks '
           'compare_version change stale stale_dimensions elapsed_seconds limitations usage candidate_revision '
           'full_report_path issue_count candidate_decision_counts repair_experience_status repair_outcomes repair_annotation_status recommendation_closure_status recommendation_handoff coverage '
           'execution_status adjudication_status coverage_status scene_quality').split())
        if r.get('diagnostic'):keys.update(('diagnostic','diagnostic_path'))
        card['report']=select(r,keys)
        if 'geometry_module_reports' in r:card['report']['geometry_module_reports']=deepcopy(r['geometry_module_reports'])
        if 'coverage' in card['report']:
            from native3d.verifier.visual.delivery import compact_coverage
            card['report']['coverage']=compact_coverage(card['report']['coverage'])
            if isinstance(r.get('coverage'),dict) and r['coverage'].get('visual_windows'):
                from native3d.verifier.visual.delivery import visual_review_alerts
                card['report'].update(visual_review_alerts(r.get('issues',[])))
                from native3d.verifier.visual.delivery import scene_level_findings
                card['report'].update(scene_level_findings(r.get('issues',[]),(context or {}).get('recommendations'),
                    r.get('coverage',{}).get('adjudicated_issue_ids',[])))
        if isinstance(r.get('repair_experience_status'),dict):
            status=r['repair_experience_status']
            card['report']['repair_experience_status']=select(status,{'status','mode','protocol','case_count','scored_case_count','submitted_count','returned_count','pending_count','repair_receipts',
                'problem_type_count','method_type_count','reason'})
            for field in ('unreviewed_issue_ids','unclassified_issue_ids'):
                if field in status:card['report']['repair_experience_status'][field.replace('_ids','_count')]=len(status[field])
        if 'external_scene_sha256' in r:card['report']['external_scene_sha256']=r['external_scene_sha256']
        if 'current_scene_sha256' in r:card['report']['current_scene_sha256']=r['current_scene_sha256']
        if isinstance(r.get('coverage'),dict) and r['coverage'].get('review_workset'):
            coverage=r['coverage'];workset=coverage['review_workset']
            card['report']['review_workset']={k:workset[k] for k in ('protocol','caps','branches','full_evidence_retained') if k in workset}
            card['report']['selected_workset_complete']=bool(coverage.get('selected_workset_complete'))
            card['report']['reviewed_issue_count']=len(coverage.get('adjudicated_issue_ids',[]))
            card['report']['review_scope']='Prioritized workset; deferred issues are not resolved or passed.'
        card['report']['branches']={k:select(v,{'status','issue_count','report_path','coverage'}) for k,v in r.get('branches',{}).items()}
        rows=r.get('issues',[]);card['report']['issue_count']=r.get('issue_count',len(rows))
        card['report']['critical_count']=sum(x.get('severity')=='critical' for x in rows)
        card['report']['critical_alerts']=[issue(x) for x in rows if x.get('severity')=='critical']
        stopped={x['issue_id'] for x in (context or {}).get('suspended_repairs',[])}
        for alert in card['report']['critical_alerts']:
            if alert['issue_id'] in stopped:
                alert.update(actionability='disclose_only',repair_selection_status='suspended_attempt_budget',priority_score=0)
        contact_rows=[x for x in rows if x.get('kind') in ('physics_penetration','physics_surface_intersection') and x.get('status')!='resolved']
        contact_rows.sort(key=lambda x:-x.get('measurement',{}).get('penetration_lower_bound_m',0))
        card['report']['contact_alert_count']=len(contact_rows)
        card['report']['contact_index']={'columns':['issue_id','objects','depth_lower_bound_m'],
            'rows':[[x['issue_id'],x.get('objects',[]),round(x.get('measurement',{}).get('penetration_lower_bound_m',0),4)] for x in contact_rows[:24]],
            'omitted_count':max(0,len(contact_rows)-24)}
        card['report']['contact_alerts']=[{**select(x,{'issue_id','objects','severity','status','actionability','description'}),
            'penetration_lower_bound_m':x.get('measurement',{}).get('penetration_lower_bound_m'),
            'contact_metrics':select_contact_metrics(x.get('measurement',{}).get('contact_metrics',[]))} for x in contact_rows[:3]]
        stability_rows=[x for x in rows if x.get('kind')=='physics_support_stability' and x.get('status') not in ('resolved','dismissed')]
        card['report']['support_risk_count']=len(stability_rows)
        card['report']['support_risk_index']={'columns':['issue_id','objects','base_coverage','near_contact','centre_proxy_margin_m'],
            'rows':[[x['issue_id'],x.get('objects',[]),*[x.get('measurement',{}).get(k) for k in
                     ('base_coverage_ratio','near_contact_fraction','centre_proxy_margin_m')]] for x in stability_rows[:6]],
            'omitted_count':max(0,len(stability_rows)-6),'interpretation':'Static sampled risk; not certified dynamic stability.'}
        floating=[x for x in rows if x.get('kind')=='physics_support_gap' and x.get('status') not in ('resolved','dismissed')
            and (x.get('measurement') or {}).get('support_absence_confirmed') is True]
        floating.sort(key=lambda x:-(x.get('measurement',{}).get('min_sampled_support_gap_m') or .03))
        card['report']['mesh_support_alert_count']=len(floating)
        card['report']['mesh_support_alerts']=[{**select(x,{'issue_id','objects','description','status','actionability','severity','evidence_ids'}),
            'measurement':select(x.get('measurement',{}),{'gap_m','base_samples','completed_base_samples',
                'far_or_missing_support_samples','min_sampled_support_gap_m','support_absence_confirmed','support_evidence_scope'})}
            for x in floating[:5]]
        card['report']['mesh_support_omitted_count']=max(0,len(floating)-5)
        pointer_counts['/report/issues']=len(rows)
    for field in ('unresolved_issues','validation_errors'):
        if isinstance(result.get(field),list):
            rows=result[field];card[field]=issue_list(rows) if field=='unresolved_issues' else deepcopy(rows[:3])
            card[field+'_count']=len(rows);pointer_counts['/'+field]=len(rows)
            if field=='unresolved_issues':card['critical_count']=sum(x.get('severity')=='critical' for x in rows)
    if isinstance(result.get('diff'),dict):
        card['diff_counts']={k:len(v) for k,v in result['diff'].items() if isinstance(v,list)}
        card['changed_objects']={k:v[:6] for k,v in result['diff'].items() if isinstance(v,list) and v}
    for field in ('export','exports','export_path','blend_path','accepted','imported','placement','fit_mode',
                  'quality_status','acceptance_status','render_path','image_paths','evidence_ids'):
        if field in result:card[field]=deepcopy(result[field])
    if 'artifacts' in result:
        rows=result['artifacts']
        visible=[a for a in rows if a.get('kind') in ('image','reference_image')]
        visible += [a for a in rows if a.get('kind') not in ('image','reference_image')][:3]
        card['artifacts']=[select(a,{'artifact_id','kind','path','scene_version','sha256','description'}) for a in visible]
        card['artifact_count']=len(rows);pointer_counts['/artifacts']=len(rows)
    # These are specialist work packets, not parent completion cards. Retain
    # evidence needed by existing experts without changing their workflow.
    if operation in {'begin_perception','begin_verification','submit_perception_stage',
       'prepare_verification','await_specialist_result','get_specialist_task','inspect_reference',
       'inspect_reference_batch','crop_verification_pair','crop_verification_pairs',
       'inspect_verification_evidence','record_visual_findings','detect_reference_objects',
       'segment_reference_objects','estimate_reference_geometry','refine_layout','preview_layout',
       'run_scene_checks','render_verification_view'}:
        for k,v in result.items():
            if k not in card and k not in {'context','scene_summary','scene_manifest','target_graph','assets'}:
                card[k]=deepcopy(v)
    if not result.get('ok',True):
        # Errors carry a code and an external recovery record, never stdout or
        # a copy of the request. A bounded excerpt is explicitly labelled.
        value=card.get('error')
        if isinstance(value,dict):card['error']=select(value,{'code','type','message','recovery_path'})
        elif isinstance(value,str) and len(value)>1200:
            card['error']=value[:1200];card['error_excerpt']=True
    raw=json.dumps(result,ensure_ascii=False,sort_keys=True,allow_nan=False)
    rid='R'+hashlib.sha256(raw.encode()).hexdigest()[:24]
    folder=Path(root)/('state/receipts' if result.get('run_root') else 'receipts')
    path=folder/(rid+'.json')
    if persist:write(path,result)
    card['full_receipt_path']=str(path.resolve());card['full_receipt_artifact_id']=rid
    card['collections']={key:{'total':n,'artifact_id':rid,'json_pointer':key,'item_offset':0,'item_limit':20}
                         for key,n in pointer_counts.items() if n}
    card['omitted_fields']=sorted(set(result)-set(card))
    if operation=='verify_scene' and result.get('report',{}).get('compact_verifier',{}).get('io_profile')=='compact_v1':
        from native3d.verifier.reporting.wire import receipt
        return receipt(result,card)
    return card


class DeliverySession:
    """Images are remembered for one connection, never globally across hosts."""
    def __init__(self):self.sent=set()
    def allow(self,artifact,force=False):
        path=Path(artifact['path']);key=(digest(path),artifact.get('scene_version'),artifact.get('kind'))
        if not force and key in self.sent:return False
        self.sent.add(key);return True


def snapshot_receipt(paths,state,report,export):
    camera=state.get('manifest',{}).get('cameras',{}).get(state.get('manifest',{}).get('active_camera'))
    camera_hash=hashlib.sha256(json.dumps(camera,sort_keys=True).encode()).hexdigest() if camera else None
    external=state.get('external_scene',{})
    receipt={'protocol':'dhs_delivery_snapshot.v2','version':state['version'],
        'scene_path':str(export),'scene_sha256':digest(export),
        'submitted_scene_path':external.get('path'),'submitted_scene_sha256':external.get('sha256'),
        'reference_sha256':digest(Path(state['reference_image'])),'camera_sha256':camera_hash,
        'verification_id':None,'verification_status':'not_current','image_path':None,
        'image_sha256':None,'image_is_current_verified_snapshot':False}
    current=(report.get('verified_version')==state['version'] and not report.get('stale') and
             report.get('external_scene_sha256')==external.get('sha256') and bool(external.get('sha256')))
    if report:
        receipt['last_review'] = {
            'verification_id': report.get('verification_id'),
            'version': report.get('verified_version'),
            'scene_sha256': report.get('external_scene_sha256'),
            'status': report.get('status'),
            'applies_to_export': current,
        }
    else:
        receipt['verification_status'] = 'not_run'
    if current:
        receipt.update(verification_id=report.get('verification_id'),verification_status=report.get('status','unknown'))
        images=[e for e in report.get('evidence',[]) if e.get('evidence_id')=='visual_current' and e.get('path')]
        if images and Path(images[0]['path']).is_file():
            source=Path(images[0]['path']);dest=paths.root/'exports'/('verified_render_v'+str(state['version'])+source.suffix)
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source,dest)
            receipt.update(image_path=str(dest),image_sha256=digest(dest),image_is_current_verified_snapshot=True)
    if not receipt['image_path']:receipt['limitation']='No current verification image. Do not substitute an older render by filename.'
    path=paths.root/'exports/delivery_snapshot.json';write(path,receipt)
    return {**receipt,'receipt_path':str(path)}
