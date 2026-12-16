from PIL import Image
from native3d.fixed_verifier import official_image
from native3d.visual_regions import current_raster_bounds
from native3d.storage import read


def test_official_projection_uses_actual_raster_and_persists_metadata(tmp_path):
    class Engine:
        calls=0
        def _run(self,source,folder,body,spec):
            self.calls+=1
            assert 'x=projection_width,y=projection_height' in body
            assert "y=spec['resolution']" not in body
            assert 'scene.render.pixel_aspect_y' in body
            Image.new('RGB',(1024,576)).save(spec['image'])
            return {'projected_assets':{'a':[.1,.2,.3,.4]},'component_gaps':{},
                    'raster_projection':{'protocol':'native_raster_projection_v2','width':1024,'height':576}}
    source=tmp_path/'source.blend';source.write_bytes(b'frozen-scene')
    task={'run_root':str(tmp_path),'target':str(source),'asset_bindings':[],
          'manifest':{'active_camera':'c','cameras':{'c':{'projection':'perspective'}}}}
    engine=Engine();folder=tmp_path/'first';folder.mkdir()
    official_image(task,engine,folder,{'resolution':1024})
    assert read(folder/'render_projection.json')['height']==576
    again=tmp_path/'again';again.mkdir();r=official_image(task,engine,again,{'resolution':1024})
    assert r['cache_hit'] and engine.calls==1
    assert read(again/'render_projection.json')['width']==1024


def test_real_frame_truncation_is_not_dropped_or_confused_with_crop_truncation():
    visible,clipped=current_raster_bounds({'partial':[.7,.8,1.1,1.2],'outside':[1.2,.2,1.4,.4],'whole':[.2,.2,.5,.5]})
    assert visible['partial']==[.7,.8,1.,1.] and clipped==['partial']
    assert 'outside' not in visible and visible['whole']==[.2,.2,.5,.5]
