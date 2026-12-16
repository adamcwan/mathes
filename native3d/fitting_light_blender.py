import bpy,sys,json,time,subprocess,runpy
from pathlib import Path
import numpy as np
ROOT=Path(__file__).parent;out=Path(spec['out']);cfg=json.loads((out/'manifest.json').read_text('utf-8'));start=time.perf_counter()

def log(msg,**kw):print('LIGHT',msg,json.dumps(kw),flush=True)
def write(name,data):(out/name).write_text(json.dumps(data,indent=2),encoding='utf-8')
s=bpy.context.scene
render0={k:getattr(s.render,k) for k in ['resolution_x','resolution_y','resolution_percentage','filepath','engine']}
cycles0={k:getattr(s.cycles,k) for k in ['samples','use_denoising','seed','device']}
image0={k:getattr(s.render.image_settings,k) for k in ['file_format','color_mode','color_depth']}
s.render.engine='CYCLES'
controls = runpy.run_path(str(ROOT/'fitting_world.py'))['lighting_controls']
lights, bg, mode = controls(s)
adjust_world = mode != 'fixed'
if not lights and not adjust_world:
    raise RuntimeError('Lighting controls changed after preflight')
original = [(o, float(o.data.energy), np.array(o.data.color)) for o in lights]
world_strength = float(bg.inputs['Strength'].default_value) if adjust_world else None
world_color = np.array(bg.inputs['Color'].default_value) if mode == 'constant' else None
labels = [o.name for o in lights] + (['WORLD'] if adjust_world else [])
# Keep public preview resolution unchanged; basis probes are private numerical buffers.
w=256;h=round(w*cfg['reference_size'][1]/cfg['reference_size'][0]);s.render.resolution_x=w;s.render.resolution_y=h;s.render.resolution_percentage=100
s.cycles.samples=24;s.cycles.use_denoising=False;s.cycles.seed=29
try:
 pref=bpy.context.preferences.addons['cycles'].preferences;pref.compute_device_type='OPTIX';pref.get_devices()
 for d in pref.devices:d.use=d.type!='CPU'
 s.cycles.device='GPU'
except Exception:pass
def render_linear(label):
 s.render.image_settings.file_format='OPEN_EXR';s.render.image_settings.color_mode='RGBA';s.render.image_settings.color_depth='32'
 path=out/(label+'.exr');s.render.filepath=str(path);t=time.perf_counter();bpy.ops.render.render(write_still=True)
 image=bpy.data.images.load(str(path),check_existing=False);a=np.empty(w*h*4,np.float32);image.pixels.foreach_get(a);bpy.data.images.remove(image)
 log(label,seconds=time.perf_counter()-t)
 return np.flipud(a.reshape((h,w,4)))[:,:,:3].copy()
for o,e,c in original:o.data.energy=0
if adjust_world:bg.inputs['Strength'].default_value=0
fixed=render_linear('basis_fixed');basis=[]
for i,label in enumerate(labels):
 if i<len(lights):lights[i].data.energy=original[i][1]
 else:bg.inputs['Strength'].default_value=world_strength
 a=render_linear('basis_'+str(i));basis.append(np.maximum(a-fixed,0))
 if i<len(lights):lights[i].data.energy=0
 else:bg.inputs['Strength'].default_value=0
np.savez(out/'light_basis.npz',fixed=fixed,basis=np.array(basis))
write('light_basis.json',{'groups':labels,'basis_count':len(labels)+1,'samples':s.cycles.samples,'resolution':[w,h],'view_transform':s.view_settings.view_transform,'look':s.view_settings.look,'exposure':s.view_settings.exposure,'original_lights':[{'name':o.name,'energy':e,'color':c.tolist()} for o,e,c in original],'world_strength':world_strength,'world_color':world_color.tolist() if world_color is not None else None,'world_mode':mode,'basis_seconds':time.perf_counter()-start})
# Sample Blender's actual configured OCIO view transform, including exposure.
axis=np.r_[0,np.geomspace(.00001,32,32)];grid=np.stack(np.meshgrid(axis,axis,axis,indexing='ij'),-1).reshape((len(axis),len(axis)**2,3))
rgba=np.concatenate([grid,np.ones((*grid.shape[:2],1))],axis=2);im=bpy.data.images.new('calibration_view_lut',width=grid.shape[1],height=grid.shape[0],float_buffer=True)
im.pixels.foreach_set(np.flipud(rgba).astype(np.float32).ravel());im.update()
s.render.image_settings.file_format='PNG';s.render.image_settings.color_mode='RGB';s.render.image_settings.color_depth='8'
im.save_render(str(out/'view_lut.png'),scene=s);bpy.data.images.remove(im);np.save(out/'view_lut_axes.npy',axis)
python=cfg['python']
subprocess.run([python,str(ROOT/'fitting_light_solver.py'),str(out)],check=True,timeout=120)
fit=json.loads((out/'light_fit.json').read_text());weights=fit['weights'];warm=fit['warm_cool_log_gain'];gain=np.array([np.exp(warm),1,np.exp(-warm)])
for i,(o,e,c) in enumerate(original):
 color=c*gain;normalizer=max(1.,float(color.max()));o.data.color=color/normalizer;o.data.energy=e*weights[i]*normalizer
world_before, world_after = {}, {}
if adjust_world:
    world_before['strength'] = world_strength
    bg.inputs['Strength'].default_value = world_strength * weights[-1]
    world_after['strength'] = float(bg.inputs['Strength'].default_value)
if mode == 'constant':
    world_before['color'] = world_color.tolist()
    bg.inputs['Color'].default_value = (*(world_color[:3] * gain), world_color[3])
    world_after['color'] = list(bg.inputs['Color'].default_value)
s.cycles.samples=24;s.cycles.use_denoising=True;s.render.resolution_x=cfg['reference_size'][0];s.render.resolution_y=cfg['reference_size'][1]
s.render.filepath=str(out/'camera_light_fit.png');bpy.ops.render.render(write_still=True)
write('light_patch.json',{'kind':'lighting','source_sha256':cfg['source_sha256'],'original_lights':[{'name':o.name,'energy':e,'color':c.tolist()} for o,e,c in original],'lights':[{'name':o.name,'energy':o.data.energy,'color':list(o.data.color)} for o,e,c in original],'world_mode':mode,
    'original_world':world_before,'world':world_after})
for k,v in render0.items():setattr(s.render,k,v)
for k,v in cycles0.items():setattr(s.cycles,k,v)
for k,v in image0.items():setattr(s.render.image_settings,k,v)
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(out/'camera_light_candidate.blend'))
fit['wall_seconds']=time.perf_counter()-start;fit['actual_lights']=[{'name':o.name,'energy':o.data.energy,'color':list(o.data.color)} for o in lights]
write('light_fit.json',fit);log('done',wall_seconds=fit['wall_seconds'])

manifest=fit
