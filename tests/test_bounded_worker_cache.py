"""Real recipe cache and owned IPC lifecycle with offline provider substitutes."""
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

from native3d import perception_fixed_flow
from native3d.brick_chain import complete
from native3d.perception_inventory_flow import providers
from test_bounded_perception import plan
from test_perception_inventory_flow import inventory

perception_fixed_flow.stack_modules()
from pipeline.bricks import PerceptionBricks
from pipeline.bricks_worker import BricksWorker, WorkerError


def test_revision_reuses_actual_provider_nodes_and_geometry(tmp_path,monkeypatch):
    image=tmp_path/'image.png';Image.new('RGB',(16,16)).save(image)
    counts={'geometry':0,'detector':0,'mask':0}
    def boxes(image,prompt,**kw):
        counts['detector']+=1
        return [{'instance_id':'x','label':prompt,'bbox_xyxy':[0,0,16,16]}],{}
    def masks(image,boxes,**kw):
        counts['mask']+=1
        return [{**b,'mask':np.ones((16,16),bool)} for b in boxes],{}
    def geometry(*a,**kw):
        counts['geometry']+=1
        return {'points':np.ones((16,16,3)), 'depth':np.ones((16,16)),
                'intrinsics':np.eye(3),'mask':np.ones((16,16),bool)},{}
    monkeypatch.setattr('pipeline.runners.run_grounding_dino',boxes)
    monkeypatch.setattr('pipeline.runners.run_sam2_boxes',masks)
    monkeypatch.setattr('pipeline.runners.run_moge2',geometry)
    monkeypatch.setattr(PerceptionBricks,'_heatmap',lambda *a:None)
    session=PerceptionBricks(image,tmp_path/'work')
    p=plan('sam2');p['nodes']=p['nodes'][:1]
    first=complete(p,inventory(),providers({}))
    assert all(r['status']=='completed' for r in session.run(first['requests'])['results'])
    session.provider_contexts['example']='temporary GPU context'
    session.close()
    assert not session.provider_contexts and session.nodes
    # Same geometry, changed segmentation query. Same node IDs do not mask it.
    p['queries']={'piano':'grand piano without bench'}
    second=complete(p,inventory(),providers({}))
    assert all(r['status']=='completed' for r in session.run(second['requests'])['results'])
    assert counts=={'geometry':1,'detector':2,'mask':2}
    session.close()


def test_mask_evidence_content_cannot_overwrite_previous_revision(tmp_path):
    image=tmp_path/'image.png';Image.new('RGB',(8,8)).save(image)
    session=PerceptionBricks(image,tmp_path/'work')
    a=np.ones((8,8),bool);b=a.copy();b[2,2]=False
    common={'instance_id':'x','label':'same','bbox_xyxy':[0,0,8,8]}
    first=session._mask_rows([{**common,'mask':a}])[0]['mask_path']
    contents=Path(first).read_bytes()
    second=session._mask_rows([{**common,'mask':b}])[0]['mask_path']
    assert first!=second and Path(first).read_bytes()==contents


@pytest.mark.parametrize('bad_ack',[False,True])
def test_release_protocol_preserves_owned_process_or_stops_it(tmp_path,bad_ack):
    image=tmp_path/'image.png';Image.new('RGB',(8,8)).save(image)
    script=tmp_path/'worker.py'
    script.write_text('''import sys,json
print(json.dumps({'type':'ready'}),flush=True)
for line in sys.stdin:
 r=json.loads(line)
 if r.get('shutdown'):break
 if r.get('release_models'):
  print(json.dumps({'id':r['id'],'released':BAD_ACK is False}),flush=True);continue
 print(json.dumps({'id':r['id'],'value':{'packet':{'results':[{'status':'completed'}]}}}),flush=True)
'''.replace('BAD_ACK',repr(bad_ack)),encoding='utf-8')
    worker=BricksWorker(image,tmp_path/'work',command=[sys.executable,str(script)])
    try:
        worker.run([{'recipe':'geometry'}]);pid=worker.proc.pid
        if bad_ack:
            with pytest.raises(WorkerError,match='release failed'):worker.release_models()
            assert worker.proc.poll() is not None
        else:
            worker.release_models()
            worker.run([{'recipe':'segment'}])
            assert worker.proc.pid==pid and worker.starts==1
        assert worker.starts==1
    finally:worker.close()
