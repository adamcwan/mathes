from __future__ import annotations
from PIL import Image, ImageDraw
import numpy as np


def overlays(image,rows,out,tag):
    im=Image.open(image).convert('RGB');arr=np.asarray(im).copy();w,h=im.size
    for index,row in enumerate(rows):
        if row.get('mask_path'):
            m=np.asarray(Image.open(row['mask_path']))>0
            color=np.array([(index*67+90)%230,(index*43+110)%230,(index*97+70)%230])
            arr[m]=(.6*arr[m]+.4*color).astype('uint8')
    im=Image.fromarray(arr);draw=ImageDraw.Draw(im)
    for i,row in enumerate(rows):
        box=[v*s for v,s in zip(row['bbox_xyxy'],[w,h,w,h])]
        draw.rectangle(box,outline='yellow',width=1)
        draw.text((box[0],box[1]),f'{i}:{row.get("label",row["instance_id"])}',fill='yellow')
    path=out/f'{tag}_overlay.png';im.save(path)
    return str(path)
