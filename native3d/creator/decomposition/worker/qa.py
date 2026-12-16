"""Validate reloaded geometry in four views. This is a silhouette test, not identity validation."""

import sys
from pathlib import Path as P

import moderngl as mg
import numpy as np
from mesh_ops.geometry import load, save


def quality(d):
    d = P(d)
    folder = d / "result"
    a = load(folder, "built.json")
    report = load(folder, "reopen.json")
    c = np.load(d / "views/camera.npz")
    xyz = np.load(folder / "assembly_world.npy")
    v = (xyz - c["center"]) / c["factor"]
    ctx = mg.create_standalone_context()
    program = ctx.program(
        vertex_shader="""#version 330
 in vec3 pos; uniform mat4 camera;void main(){gl_Position=camera*vec4(pos,1.0);}""",
        fragment_shader="""#version 330
 out vec4 o;void main(){o=vec4(1.);}""",
    )
    vao = ctx.vertex_array(
        program, [(ctx.buffer(v.astype("f").tobytes()), "3f", "pos")]
    )
    ious = []
    for k in range(12, 16):
        surface = np.load(d / "views" / f"f{k}.npy") >= 0
        buf = ctx.simple_framebuffer(surface.shape[::-1], components=1)
        buf.use()
        program["camera"].write(c["mat"][k].T.astype("f").tobytes())
        buf.clear(0.0, 0.0, 0.0, 0.0)
        vao.render()
        mask = (
            np.frombuffer(buf.read(components=1, alignment=1), np.uint8).reshape(
                surface.shape
            )[::-1]
            > 0
        )
        ious.append(float((surface & mask).sum() / (surface | mask).sum()))
        buf.release()
    ctx.release()
    ids = sorted(map(int, a["parts"]))[1:]
    gaps = [i for i in ids if report["parts"][str(i)]["review"]]
    suspected = [i for i in ids if a["parts"][str(i)]["area_fill"] > 0.42]
    assert not report["unpacked_images"] and all(
        not u["open_edges"] and not u["orientation_errors"] and u["volume"] > 0
        for u in report["parts"].values()
    )
    assert len(a["moved_ok"]) == len(ids) and not a["nfail"] and not a["failures"]
    assert all(0 <= u["area_fill"] < 1 for u in a["parts"].values())
    for k in ids:
        b = np.load(folder / f"final{k}.npz")
        assert all(np.isfinite(b[z]).all() for z in ["v", "uv", "n"])
    if not a["refitted"]:
        assert a["pre_refit_volume_delta"] < 1e-5
    state = (
        "candidate"
        if ids and min(ious) > 0.86 and abs(report["volume_delta"]) < 0.12
        else "retain"
    )
    audit = dict(
        route=a["route"],
        n=len(ids),
        move=len(a["moved_ok"]),
        review=gaps,
        large_fill=suspected,
        delta=report["volume_delta"],
        iou=ious,
        mean_iou=float(np.mean(ious)),
        status=state,
    )
    if (folder / "reopened.npy").exists():
        from review.compare import compare

        comparison = compare(folder, proof=True)
        audit["appearance"] = comparison["average"]
        audit["review_views"] = len(comparison["local_review"])
        if comparison["local_review"] and audit["status"] == "candidate":
            audit["status"] = "review"
        if a.get("review_hold"):
            audit["status"] = "retain"
        if (
            comparison["average"]["iou"] < 0.9
            or comparison["average"]["changed"] > 0.25
        ):
            audit["status"] = "retain"
        from review.reuse_checks import assess, disconnected_support

        with np.load(folder / "connectivity.npz") as mesh:
            islands = disconnected_support(mesh["v0"], mesh["f0"])
        flags, severe = assess(a, audit, islands)
        audit.update(flags=flags, support_islands=islands, unmatched_prominent=a.get("unmatched_prominent", []))
        if severe:
            audit["status"] = "retain"
        elif flags and audit["status"] == "candidate":
            audit["status"] = "review"
    save(folder, "qa.json", audit)
    print(d, audit, flush=True)
    return audit


if __name__ == "__main__":
    for d in sys.argv[1:]:
        quality(d)
