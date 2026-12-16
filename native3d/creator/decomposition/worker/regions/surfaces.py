import manifold3d as md
import moderngl as gl
import numpy as np
from mesh_ops.geometry import union
from PIL import Image


def sample(s, axis, level, sign=-1, res=2048):
    # Atlas in the two tangent coordinates of the measured surface.
    a = np.load(s.d / "raw.npz")
    uv = a["uv"]
    ctx = gl.create_standalone_context()
    prog = ctx.program(
        vertex_shader="""#version 330
 in vec3 pos; in vec2 tc;out vec2 UV;
 void main(){gl_Position=vec4(pos,1.);UV=tc;}""",
        fragment_shader="""#version 330
 in vec2 UV;out vec4 color;uniform sampler2D img;
 void main(){color=vec4(texture(img,UV).rgb,1.);}""",
    )
    axes = [j for j in range(3) if j != axis]
    pts = s.t[:, :, [*axes, axis]].copy()
    ext = s.hi[axes] - s.lo[axes]
    dims = np.maximum(8, np.ceil(res * ext / s.r).astype(int))
    pts[:, :, :2] = (pts[:, :, :2] - s.lo[axes]) * 2 / ext - 1
    pts[:, :, 2] = (pts[:, :, 2] - level) * (-sign) / (0.004 * s.r)
    vao = ctx.vertex_array(
        prog,
        [
            (
                ctx.buffer(np.concatenate((pts, uv), axis=2).astype("f").tobytes()),
                "3f 2f",
                "pos",
                "tc",
            )
        ],
    )
    im = (
        Image.open(s.d / "tex0.png")
        .convert("RGB")
        .transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    )
    tex = ctx.texture(im.size, 3, im.tobytes())
    tex.build_mipmaps()
    tex.use(0)
    size = tuple(map(int, dims))
    F = ctx.framebuffer([ctx.texture(size, 4)], ctx.depth_renderbuffer(size))
    F.use()
    ctx.enable(gl.DEPTH_TEST)
    F.clear(0.0, 0.0, 0.0, 0.0)
    vao.render()
    arr = (
        np.frombuffer(F.read(components=4), np.uint8)
        .reshape(size[1], size[0], 4)
        .copy()
    )
    ctx.release()
    return arr, s.lo[axes], ext / dims


def paint(s, sel):
    a = np.load(s.d / "raw.npz")
    uv = a["uv"][sel].mean(1)
    if len(uv) == 0:
        raise ValueError("Missing clean material")
    im = np.asarray(Image.open(s.d / "tex0.png").convert("RGB"))[::-1]
    dims = np.array(im.shape[1::-1])
    x, y = np.clip((uv * dims).astype("i"), 0, dims - 1).T
    rgb = im[y, x]
    med = np.percentile(rgb, 58, axis=0)
    return [float(v) for v in ((med / 255 + 0.055) / 1.055) ** 2.4]


def sections(binary):
    edges = np.flatnonzero(np.diff(np.r_[0, np.int8(binary), 0]))
    return list(zip(edges[::2], edges[1::2]))


def fit_layers(s, layers, posts, pad):
    arr, origin, spacing = sample(s, 2, layers[0]["start"])
    coverage = arr[:, :, 3] > 120
    rows = sections(coverage.mean(1) > 0.65)
    rows = [(i, j) for i, j in rows if j - i >= 0.012 * s.r / spacing[1]]
    strips = []
    for i, j in rows:
        x = np.where(coverage[i:j].mean(0) > 0.7)[0]
        if x.size < 3:
            continue
        u, v = int(x.min()), int(x.max())
        margin = int(min((j - i) * 0.18, (v - u) * 0.045))
        if margin < 1 or u + margin >= v - margin:
            continue
        tex = arr[i + margin : j - margin, u + margin : v - margin, :3]
        Image.fromarray(tex).save(s.folder / ("strip%d.png" % len(strips)))
        strips.append(
            [
                *(origin + np.array([u, i]) * spacing),
                *(origin + np.array([v, j]) * spacing),
            ]
        )
    if not strips or not posts:
        return
    detected = []
    for q in posts:
        neighbors = [p for p in posts if np.linalg.norm(p - q) < s.r * 0.024]
        mdn = np.median(neighbors, 0)
        if len(neighbors) >= 2 and not any(
            np.linalg.norm(p - mdn) < 0.018 * s.r for p in detected
        ):
            detected.append(mdn)
    if len(detected) < 2:
        return
    rails = np.array(strips)
    poles = np.array(detected)
    if np.ptp(poles[:, 0]) < 0.45 * (s.hi[0] - s.lo[0]):
        return
    x0, x1 = np.median(rails[:, 0]), np.median(rails[:, 2])
    beams = []
    Z = [(e["start"], e["end"] + pad) for e in layers]

    def beam(lo, hi):
        if np.min(np.array(hi) - lo) > 0:
            beams.append(md.Manifold.cube(np.array(hi) - lo).translate(lo))

    for lo, hi in Z:
        for _, a, __, b in rails:
            beam([x0, a, lo], [x1, b, hi])
    for a, b, c, e in poles:
        beam([a, b, Z[0][0] + pad], [min(c, x1 - 0.25 * pad), e, Z[-1][1] - 2 * pad])
    if len(rails) > 1:
        # Cross ties at the inset support line bridge strips without filling their seams.
        for a, b, c, e in poles[[poles[:, 0].argmin(), poles[:, 0].argmax()]]:
            for j, (lo, hi) in enumerate(Z):
                beam(
                    [
                        a + 2 * pad,
                        rails[:, 1].min() + 2 * pad,
                        lo - (hi - lo) * 0.48 if j else lo + pad,
                    ],
                    [c - 2 * pad, rails[:, 3].max() - 2 * pad, lo + (hi - lo) * 0.24],
                )
    frame = union(beams)
    if len(frame.decompose()) > 1:
        return
    s.rebuild = frame
    s.repairs.append(dict(kind="strips", strips=rails, posts=poles, levels=Z))
