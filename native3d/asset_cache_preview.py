"""Build a deterministic contact image from actual asset renders (no synthesis)."""
from pathlib import Path
import json
from PIL import Image,ImageOps,ImageDraw
from .storage import digest,read,locked
from .asset_cache_identity import key

def contact_preview(package,previews,folder):
    sources=list(map(Path,previews[:2]))
    evidence=package.get('canonical_front_evidence') or {}
    if evidence.get('decision_ref'):
        views=read(Path(evidence['decision_ref']).parent/'views.json',{})
        paths=list(map(Path,views.get('images',[])));hashes=views.get('hashes',[])
        if len(paths)==len(hashes)==4 and all(p.is_file() and digest(p)==h for p,h in zip(paths,hashes)):
            sources=paths
    if len(sources)<2:return sources[0] if sources else None
    checksums=[digest(p) for p in sources]
    target=Path(folder)/(key(['asset_multiview.v1',checksums])+'.png');target.parent.mkdir(parents=True,exist_ok=True)
    with locked(target.with_suffix('.lock')):
        if not target.is_file():
            rows=(len(sources)+1)//2
            sheet=Image.new('RGB',(512,rows*272),'white');draw=ImageDraw.Draw(sheet)
            for i,p in enumerate(sources):
                x=(i%2)*256;y=(i//2)*272
                draw.text((x+5,y+2),'Same asset - view '+str(i+1),fill='black')
                with Image.open(p) as im:sheet.paste(ImageOps.contain(im.convert('RGB'),(256,256)),(x,y+16))
            temp=target.with_suffix('.tmp.png');sheet.save(temp);temp.replace(target)
    return target

def refresh_entry_preview(cache,entry):
    """Upgrade preview metadata only; asset bytes and the gate stay unchanged."""
    if entry.get('preview_format')=='multiview.v1':return False
    if not cache.valid(entry):return False
    import shutil
    from .storage import write,locked
    blob=cache.root/'blobs'/entry['package_sha256']
    previews=[blob/r['name'] for r in entry['files'] if r['name'].startswith('preview_')]
    gallery=contact_preview(entry['package'],previews,cache.root/'preview_gallery')
    if not gallery or gallery in previews:return False
    sha=digest(gallery);name='preview_gallery_'+sha[:20]+'.png'
    with locked(blob/'entry.lock'):
        target=blob/name
        if not target.is_file():
            temp=target.with_suffix('.tmp');shutil.copyfile(gallery,temp);temp.replace(target)
        if digest(target)!=sha:raise ValueError('E_CACHE_PREVIEW_CHANGED')
        entry['files']=[r for r in entry['files'] if r['name']!=name]
        entry['files'].insert(1,{'name':name,'sha256':sha})
        entry.update(preview_name=name,preview_format='multiview.v1')
        write(cache.root/'entries'/(entry['id']+'.json'),entry)
        with cache.db() as db:db.execute('UPDATE entries SET record=? WHERE id=?',(json.dumps(entry),entry['id']))
    return True
