import sys
import time
from pathlib import Path as P

import cv2
import moderngl as mg
import numpy as np
from PIL import Image


def render(d, sz=1024):
    t = time.perf_counter()
    d = P(d)
    a = np.load(d / "raw.npz")
    v, f, uv, n = [a[i] for i in ("v", "f", "uv", "n")]
    center = (v.min(0) + v.max(0)) * 0.5
    factor = np.ptp(v, 0).max()
    vs = (v - center) / factor
    ctx = mg.create_standalone_context()
    prog = ctx.program(
        vertex_shader="""#version 330
 in vec3 pos;in vec3 norm;in vec2 tc;uniform mat4 m;
 out vec3 p;out vec3 n;out vec2 uv;
 void main(){p=pos;n=norm;uv=tc;gl_Position=m*vec4(pos,1.);}
 """,
        fragment_shader="""#version 330
 uniform sampler2D tex;
 in vec3 p;in vec3 n;in vec2 uv;
 layout(location=0) out vec4 A;
 layout(location=1) out vec4 B;
 layout(location=2) out vec4 C;
 void main(){
 vec3 N=normalize(n);
 vec3 rgb=texture(tex,uv).rgb;
 float w=0.81+0.24*max(0.,dot(N,normalize(vec3(-.4,.55,.9))))+.10*max(0.,dot(N,normalize(vec3(.9,-.6,.3))));
 A=vec4(rgb*w,1);B=vec4(N*.5+.5,1);C=vec4(p,gl_PrimitiveID+1);}
 """,
    )
    im = (
        Image.open(d / "tex0.png")
        .convert("RGB")
        .transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    )
    tex = ctx.texture(im.size, 3, im.tobytes())
    tex.build_mipmaps()
    tex.use(0)
    vao = ctx.vertex_array(
        prog,
        [
            (
                ctx.buffer(
                    np.concatenate([vs[f], n, uv], axis=-1).astype("f").tobytes()
                ),
                "3f 3f 2f",
                "pos",
                "norm",
                "tc",
            )
        ],
    )
    F = ctx.framebuffer(
        [ctx.texture((sz, sz), 4, dtype=dt) for dt in ["f1", "f1", "f4"]],
        ctx.depth_renderbuffer((sz, sz)),
    )
    F.use()
    ctx.enable(mg.DEPTH_TEST)
    out = d / "views"
    out.mkdir(exist_ok=True)
    poses = []
    for k, (azi, ele) in enumerate(
        [(i * 30, [0, 25, 0, -25, 0, 25, 0, -25, 0, 25, 0, -25][i]) for i in range(12)]
        + [(-17, 13), (19, 10), (3, 49), (174, 14)]
    ):
        az, el = np.deg2rad([azi, ele])
        z = np.array([-np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)])
        x = np.cross([0, 0, 1], z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        rot = np.stack([x, y, z])
        cam = vs @ rot.T
        focal = 2.78
        dist = (np.max(np.abs(cam[:, :2]), axis=1) * focal / 0.92 + cam[:, 2]).max()
        dist = max(dist, 1.03)
        M = np.eye(4)
        M[:3, :3] = rot
        M[2, 3] = -dist
        PR = np.array(
            [[focal, 0, 0, 0], [0, focal, 0, 0], [0, 0, -1.02, -0.202], [0, 0, -1, 0]]
        )
        pr = PR @ M
        poses.append(pr.tolist())
        prog["m"].write(pr.T.astype("f").tobytes())
        F.clear(0.0, 0.0, 0.0, 0.0)
        vao.render()
        arr = np.frombuffer(
            F.read(components=4, attachment=2, dtype="f4"), np.float32
        ).reshape(sz, sz, 4)[::-1]
        face = arr[..., 3].astype("i") - 1
        np.save(out / f"f{k}", face)
        if k < 12:
            np.save(out / f"p{k}", arr[..., :3].astype("e"))
        for i, s in enumerate(("c", "n")):
            img = (
                np.frombuffer(F.read(components=3, attachment=i), np.uint8)
                .reshape(sz, sz, 3)[::-1]
                .copy()
            )
            img[face < 0] = 255
            cv2.imwrite(
                str(out / f"{s}{k}.png"),
                img[:, :, ::-1],
                [cv2.IMWRITE_PNG_COMPRESSION, 1],
            )
    np.savez(out / "camera.npz", mat=poses, center=center, factor=factor)
    ctx.release()
    print("render", d, round(time.perf_counter() - t, 2), flush=True)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        from mesh_ops.geometry import meshbase

        meshbase(P(arg))
        render(arg)
