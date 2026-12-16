import threading
from pathlib import Path
from types import SimpleNamespace

from native3d.specialists import legacy_imports

legacy_imports()
from assets.front_yaw_picker import FrontYawPicker
from assets.scheduler import AssetScheduler, SchedulerConfig


def test_front_selection_does_not_hold_blender_during_model(tmp_path,monkeypatch):
    scheduler=AssetScheduler(SchedulerConfig(max_blender_processes=1))
    entered_model=threading.Event();other_local_work_done=threading.Event()
    def render(*args):
        assert scheduler._counters.blender==1
        return {x:tmp_path/(x+'.png') for x in 'ABCD'}
    def choose(**kwargs):
        assert scheduler._counters.blender==0
        entered_model.set()
        assert other_local_work_done.wait(3), 'Model wait blocked independent local work'
        return 'none','unknown front is allowed',{}
    picker=FrontYawPicker(SimpleNamespace(),blender_command=Path('offline'))
    monkeypatch.setattr(picker,'render_four_views',render)
    monkeypatch.setattr(picker,'pick',choose)
    def independent():
        assert entered_model.wait(3)
        with scheduler.blender_slot(timeout_seconds=1):
            other_local_work_done.set()
    worker=threading.Thread(target=independent);worker.start()
    try:
        result=picker.run(blend_path=tmp_path/'candidate.blend',out_dir=tmp_path/'front',
            display_name='asset',description='reference',blender_guard=scheduler.blender_slot)
    finally:worker.join(timeout=4)
    assert result.ok and result.choice=='none' and scheduler._counters.blender==0
