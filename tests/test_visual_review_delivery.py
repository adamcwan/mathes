from copy import deepcopy
import json
from native3d.delivery import project
from native3d.visual_delivery import visual_review_alerts


def row(n,kind='visual_relative_position'):
    return {'issue_id':'i'+str(n),'kind':kind,'status':'open','actionability':'review','severity':'major',
            'confidence':.9,'objects':['asset'+str(j) for j in range(80)],'description':'Visible overlap differs from reference.',
            'measurement':{'evidence_ids':['e'+str(j) for j in range(20)]}}


def test_review_alerts_and_subject_index_are_bounded_and_disclose_omissions():
    rows=[row(n,'visual_visible_face_projection' if n%2 else 'visual_relative_position') for n in range(40)]
    before=deepcopy(rows);card=visual_review_alerts(rows)
    assert rows==before and card['visual_review_count']==40
    assert len(card['visual_review_alerts'])==3 and len(card['visual_review_index']['rows'])==24
    assert card['visual_review_index']['omitted_count']==16
    assert card['visual_review_alerts'][0]['omitted_object_count']==74
    assert card['visual_review_alerts'][0]['omitted_evidence_id_count']==14
    assert len(json.dumps(card))<8500


def test_new_protocol_delivers_review_issue_without_turning_it_into_repair(tmp_path):
    source={'run_root':str(tmp_path),'report':{'status':'completed','coverage':{'visual_windows':{'protocol':'parallel_visual_windows_v1','status':'completed'}},'issues':[row(1)]}}
    before=deepcopy(source);out=project(source,persist=False,operation='verify_scene')
    assert source==before
    alert=out['report']['visual_review_alerts'][0]
    assert alert['issue_id']=='i1' and alert['actionability']=='review'
    assert 'No metric move or world rotation' in alert['limitation']


def test_legacy_report_does_not_gain_new_review_context(tmp_path):
    out=project({'run_root':str(tmp_path),'report':{'status':'partial','coverage':{},'issues':[row(1)]}},persist=False,operation='verify_scene')
    assert 'visual_review_alerts' not in out['report']
