import json
from copy import deepcopy

import pytest
from PIL import Image
from native3d.perception_adapter import visual_hints
from native3d.storage import digest
from native3d.visual_regions import prepare_regions, fraction


def test_crop_hints_are_bound_to_snapshot(tmp_path):
    src = tmp_path/'perception.json'
    src.write_text('{}')
    image = tmp_path/'reference.png'
    image.write_bytes(b'first')
    ref = tmp_path/'frozen.png'
    ref.write_bytes(image.read_bytes())
    graph = {'inventory': [{'instance_id': i} for i in 'abc']}
    rows = [{'id': i, 'bbox_xyxy': [0, 0, 1, 1]} for i in 'aabd']
    rows.append({'id': 'c', 'bbox_xyxy': [0, 0, float('nan'), 1]})
    sidecar = tmp_path/'inventory_ready.json'
    sidecar.write_text(json.dumps({'reference_path': str(image), 'nodes': rows}))
    source = {'path': str(src), 'sha256': digest(src)}
    assert visual_hints(graph, source, ref)['boxes'] == {'b': [0, 0, 1, 1]}
    ref.write_bytes(b'second')
    assert visual_hints(graph, source, ref)['status'] == 'snapshot_mismatch'
    sidecar.write_text('{')
    assert visual_hints(graph, source, ref)['status'] == 'invalid_sidecar'


@pytest.mark.parametrize('dims', [(853, 480), (480, 853), (511, 511)])
def test_partition_owns_once_and_hands_off_clipped_objects(tmp_path, dims):
    p = tmp_path/'r.png'
    Image.new('RGB', dims).save(p)
    graph = {'inventory': [{'instance_id': 'a', 'reference_bbox_xyxy': [.1,.1,.2,.2]},
                           {'instance_id': 'b'}, {'instance_id': 'c'}, {'instance_id': 'd'}]}
    original = deepcopy(graph)
    hints = {'boxes': {'a': [.7,.7,.9,.9], 'b': [.7,.7,.9,.9], 'c': [.1,.1,.9,.9]}}
    result = prepare_regions(p, p, graph, tmp_path/'out', hints=hints,
                             config={'local_strategy':'adaptive_split'},
                             current_bounds={'a':[.1,.1,.2,.2], 'b':[.7,.7,1.1,1.1], 'c':[.1,.1,.9,.9]})
    assert original == graph
    first, second = result['regions']
    assert 'a' in first['owner_ids'] and 'b' in second['owner_ids']
    assert not set(first['owner_ids']).intersection(second['owner_ids'])
    assert set(result['handoff_ids']) == set('bcd')
    for side in ('reference_roi', 'current_roi'):
        assert fraction(first[side], second[side]) == 0
        assert sum(fraction([0,0,1,1], x[side]) for x in (first, second)) == 1
    assert result['sam_calls'] == 0
    fallback = prepare_regions(p, p, {}, tmp_path/'empty', config={'local_strategy':'adaptive_split'})
    assert fallback['split'] == .5 and len(fallback['regions']) == 2
