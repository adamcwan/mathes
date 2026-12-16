"""Fit bounded existing light energies through the scene's sampled view transform.
Masks only select stable semantic regions; random spatial tiles are held out.
"""
import sys,json,time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import least_squares
from scipy.ndimage import binary_erosion
out=Path(sys.argv[1]);start=time.perf_counter();cfg=json.loads((out/'manifest.json').read_text());meta=json.loads((out/'light_basis.json').read_text())
b=np.load(out/'light_basis.npz');fixed=b['fixed'];basis=b['basis'];ref=dict(np.load(out/'ref_256.npz'));current=np.load(out/'camera_selected_geometry.npz')['ids']
rgbref=ref['rgb'];h,w=rgbref.shape[:2]
grid=np.load(out/'view_lut_axes.npy');lut=np.asarray(Image.open(out/'view_lut.png').convert('RGB'))/255.;lut=lut.reshape((len(grid),len(grid),len(grid),3))
lookup=RegularGridInterpolator((grid,grid,grid),lut,bounds_error=False,fill_value=None)
tiles=[]
for group in cfg['light_ids']:
 gid=cfg['groups'].index(group)+1;mask=binary_erosion((ref['ids']==gid)&(current==gid),iterations=2)
 # Drop clipped, very dark and highly saturated reference pixels.
 mask&=(rgbref.max(2)<.97)&(rgbref.mean(2)>.045)&((rgbref.max(2)-rgbref.min(2))<.42)
 for y in range(0,h,32):
  for x in range(0,w,32):
   mm=mask[y:y+32,x:x+32];yy,xx=np.where(mm)
   if len(yy)<22:continue
   yy+=y;xx+=x
   # Bound per-tile work without depending on textures/noise locations.
   yy=yy[::max(1,len(yy)//80)];xx=xx[::max(1,len(xx)//80)]
   tiles.append({'group':group,'yy':yy,'xx':xx,'target':np.median(rgbref[yy,xx],axis=0),'split':(x//32+y//32)%3==0})
if len(tiles)<5 or not any(t['split'] for t in tiles) or not any(not t['split'] for t in tiles):raise RuntimeError('Insufficient neutral, corresponding surface regions for lighting fit')
def predict(p):
 weights=np.exp(p[:-1]);t=p[-1];gain=np.array([np.exp(t),1,np.exp(-t)])
 if meta.get('world_mode') == 'strength_only':
  # A linked color is immutable. Scale its basis separately from the lamp tint.
  linear=fixed+np.tensordot(weights[:-1],basis[:-1],axes=(0,0))*gain+weights[-1]*basis[-1]
 else:
  linear=fixed+np.tensordot(weights,basis,axes=(0,0))*gain
 return np.clip(lookup(np.clip(linear,grid[0],grid[-1])),0,1)
def rows(p,heldout=False):
 image=predict(p)
 return np.array([np.median(image[t['yy'],t['xx']],axis=0)-t['target'] for t in tiles if t['split']==heldout])
def residual(p):return np.r_[rows(p).ravel(),.022*p[:-1],.08*p[-1]]
init=np.zeros(len(basis)+1);lo=np.r_[np.full(len(basis),np.log(.35)),-.18];hi=np.r_[np.full(len(basis),np.log(2.8)),.18]
sol=least_squares(residual,init,bounds=(lo,hi),loss='soft_l1',f_scale=.04,max_nfev=70,diff_step=.01)
def metrics(p):
 return {'train_rgb_mae':float(np.abs(rows(p)).mean()),'holdout_rgb_mae':float(np.abs(rows(p,True)).mean()),'train_tiles':sum(not t['split'] for t in tiles),'holdout_tiles':sum(t['split'] for t in tiles)}
base=metrics(init);fit=metrics(sol.x)
result={'protocol':'fit_lighting_v1','groups':meta['groups'],'weights':np.exp(sol.x[:-1]).tolist(),'warm_cool_log_gain':float(sol.x[-1]),'baseline':base,'predicted_fit':fit,'eligible':fit['holdout_rgb_mae']<base['holdout_rgb_mae'],'optimizer_seconds':time.perf_counter()-start,'optimizer_nfev':sol.nfev,'model_calls':0,'input_tokens':0,'output_tokens':0,'fixed':['geometry','camera','materials','exposure','emissive materials','light positions and sizes'],'limitations':['reference pixels are display-referred; forward transform sampled from the current scene','neutral surface region selection reduces but cannot remove material ambiguity','held-out tiles share the scene, not external validation','lamp position and shadow direction not optimized in this first prototype']}
result['world_mode']=meta.get('world_mode','constant')
if result['world_mode']=='strength_only':
 result['limitations'].append('World color is linked. Only its scalar strength can change.')
elif result['world_mode']=='fixed':
 result['limitations'].append('World contribution held fixed. Only adjustable lamps can change.')
(out/'light_fit.json').write_text(json.dumps(result,indent=2));Image.fromarray(np.uint8(predict(sol.x)*255)).save(out/'light_predicted.png')
np.savez(out/'light_validation.npz',tile_group=np.array([t['group'] for t in tiles]),tile_split=np.array([t['split'] for t in tiles]),baseline=predict(init),prediction=predict(sol.x),targets=np.array([t['target'] for t in tiles]),tile_masks=np.array([np.zeros((h,w),bool) for _ in []]))
(out/'light_tiles.json').write_text(json.dumps([{'group':t['group'],'yy':t['yy'].tolist(),'xx':t['xx'].tolist(),'target':t['target'].tolist(),'split':bool(t['split'])} for t in tiles]))
print(json.dumps(result))
