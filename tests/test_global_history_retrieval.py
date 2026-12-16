from native3d.recommendation_closure import candidate_pair,review_context,apply


def row(i,key,predicate='camera_projection',objects=None):
    return {'issue_id':i,'kind':'visual_'+predicate,'objects':objects or [],
            'measurement':{'predicate':predicate,'finding_key':key},
            'description':'reference-relative condition','status':'open'}


def test_changed_global_key_offers_history_without_asserting_identity():
    before=row('old','GLOBAL/height_and_framing')
    current=row('new','GLOBAL/framing_and_view_angle')
    assert candidate_pair(current,before)
    ctx=review_context([before],[current],{},'ref')
    assert ctx['identity_candidates']==[{'issue_id':'new','prior_issue_id':'old'}]
    state={'version':1,'recommendation_closure':{'enabled':True},'issues':{'old':before,'new':current}}
    report={'verified_version':1,'snapshot':{'reference_sha256':'ref'},'issues':[current],
            'repair_experience':{'continuity_candidates':ctx['identity_candidates']}}
    apply(state,report,{'continuity_history':[before]})
    assert state.get('issue_continuity_links',{})=={}


def test_retrieval_stays_scoped():
    assert not candidate_pair(row('a','one'),row('b','two','lighting'))
    assert not candidate_pair(row('a','one'),row('b','two',objects=['chair']))
    assert not candidate_pair(row('a','one','shape'),row('b','two','shape'))
