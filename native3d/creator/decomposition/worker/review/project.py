"""Rasterize source and exported triangles in the same camera. Compare albedo independently of path tracing."""

from pathlib import Path as P

import cv2
import moderngl as mg
import numpy as np
from PIL import Image


def flat(v):
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    return n / np.maximum(np.linalg.norm(n, axis=1)[:, None], 1e-15)


def surf(x, n, uv, slot=0, rgb=None):
    c = np.zeros((*x.shape[:2], 4), "f")
    c[..., 3] = np.array(slot).reshape(-1, 1)
    if rgb is not None:
        c[:, :, :3] = np.array(rgb).reshape(-1, 1, 3)
    return np.concatenate((x, n, uv, c), axis=2).astype("f")


def read_part(folder, k, shift=None):
    q = np.load(folder / f"final{k}.npz")
    return surf(
        q["v"][q["f"]] + np.array(shift if shift is not None else [0.0, 0.0, 0.0], "f"),
        q["n"],
        q["uv"],
        q["cap"],
    )


def srgb(linear):
    a = np.clip(linear, 0, 1)
    return np.where(a < 0.0031308, 12.92 * a, 1.055 * a ** (1 / 2.4) - 0.055)


class Raster:
    def __init__(self, d, sz=800):
        self.d = P(d)
        self.sz = sz
        c = np.load(self.d / "views/camera.npz")
        self.mat = c["mat"]
        self.center = c["center"]
        self.factor = float(c["factor"])
        self.ctx = ctx = mg.create_standalone_context()
        self.p = p = ctx.program(
            vertex_shader="""#version 330
   uniform mat4 m;in vec3 pos;in vec3 norm;in vec2 tc;in vec4 shade;
   out vec3 n;out vec2 uv;flat out vec4 style;out float dist;
   void main(){gl_Position=m*vec4(pos,1.);n=norm;uv=tc;style=shade;dist=gl_Position.w;}""",
            fragment_shader="""#version 330
   uniform sampler2D src;uniform sampler2D cap;uniform sampler2D extra;uniform sampler2D t0;uniform sampler2D t1;uniform sampler2D t2;uniform sampler2D t3;uniform sampler2D t4;
   in vec3 n;in vec2 uv;flat in vec4 style;in float dist;
   layout(location=0) out vec4 color;layout(location=1) out vec4 normal;layout(location=2) out float depth;
   void main(){
    vec3 c;int slot=int(round(style.w));
    if(slot==0)c=texture(src,uv).rgb;else if(slot==1)c=texture(cap,uv).rgb;
    else if(slot==2)c=texture(extra,uv).rgb;else if(slot==4)c=texture(t0,uv).rgb;else if(slot==5)c=texture(t1,uv).rgb;else if(slot==6)c=texture(t2,uv).rgb;else if(slot==7)c=texture(t3,uv).rgb;else if(slot==8)c=texture(t4,uv).rgb;else c=style.xyz;
    color=vec4(c,1.);normal=vec4(normalize(n)*.5+.5,1.);depth=dist;
   }""",
        )
        self.tex = {}
        for i, slot in enumerate(["src", "cap", "extra"]):
            p[slot] = i
        for i in range(5):
            p["t" + str(i)] = 3 + i
        self.bind(0, self.d / "tex0.png")
        self.buf = ctx.framebuffer(
            [
                ctx.texture((sz, sz), 4),
                ctx.texture((sz, sz), 4),
                ctx.texture((sz, sz), 1, dtype="f4"),
            ],
            ctx.depth_renderbuffer((sz, sz)),
        )
        self.buf.use()
        ctx.enable(mg.DEPTH_TEST)

    def bind(self, i, f):
        if i in self.tex:
            self.tex[i].release()
        if isinstance(f, np.ndarray):
            im = Image.fromarray(f)
        else:
            im = Image.open(f).convert("RGB")
        tex = self.ctx.texture(
            im.size, 3, im.transpose(Image.Transpose.FLIP_TOP_BOTTOM).tobytes()
        )
        tex.build_mipmaps()
        tex.use(i)
        self.tex[i] = tex

    def source(self):
        q = np.load(self.d / "raw.npz")
        return surf(q["v"][q["f"]], q["n"], q["uv"])

    def draw(self, tri):
        a = tri.copy()
        a[:, :, :3] = (a[:, :, :3] - self.center) / self.factor
        vbo = self.ctx.buffer(a.tobytes())
        vao = self.ctx.vertex_array(
            self.p, [(vbo, "3f 3f 2f 4f", "pos", "norm", "tc", "shade")]
        )
        return vao

    def clear(self, vao):
        for b, _, *_ in vao.content:
            b.release()
        vao.release()

    def raster(self, vao, k, depth=True):
        self.buf.use()
        self.p["m"].write(self.mat[k].T.astype("f").tobytes())
        self.buf.clear(0.0, 0.0, 0.0, 0.0)
        vao.render()

        def get(j, num, typ="f1"):
            return np.frombuffer(
                self.buf.read(components=num, attachment=j, dtype=typ),
                np.float32 if typ == "f4" else np.uint8,
            ).reshape(self.sz, self.sz, num)[::-1]

        return get(0, 4), get(1, 4), get(2, 1, "f4")[:, :, 0] if depth else None

    def close(self):
        self.ctx.release()


def shaded(r):
    col, nn, depth = r
    n = nn[:, :, :3].astype("f") / 127.5 - 1
    w = (
        0.74
        + 0.29 * np.maximum(0, n @ np.array([-0.41, 0.6, 0.69], "f"))
        + 0.11 * np.maximum(0, n @ np.array([0.9, -0.6, 0.3], "f"))
    )
    img = np.clip(col[:, :, :3] * w[:, :, None], 0, 255).astype("uint8")
    img[col[:, :, 3] == 0] = [226, 231, 235]
    return img


def trimmed(r):
    col, nn, z = r
    im = shaded(r)
    x, y, w, h = cv2.boundingRect(col[:, :, 3].copy())
    return im[max(0, y - 6) : y + h + 6, max(0, x - 6) : x + w + 6]


def saveim(p, rgb):
    cv2.imwrite(str(p), rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 94])
