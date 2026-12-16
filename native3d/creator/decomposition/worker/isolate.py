"""Segmentation operators. The input is a local, normalized asset and a checked plan."""

import sys
import time
from pathlib import Path as P

import cv2
import manifold3d as md
import numpy as np
from mesh_ops.geometry import Source, load, safe, save, view
from mesh_ops.geometry import data
from completion.transfer import transfer

cv2.setNumThreads(1)


class Cut(Source):
    def __init__(self, d, out="result"):
        super().__init__(d)
        self.folder = self.d / out
        self.folder.mkdir(exist_ok=True)
        self.graph = load(d, "structure.json")
        self.plan = load(d, "plan_v2.json")
        self.levels = self.graph["levels"]
        self.planes = load(d, "candidates.json")["planes"]
        self.routes = self.plan["route"]
        self.decisions = []
        self.children = []
        self.aux = []
        self.rebuild = None
        self.repairs = []
        self.paint = []
        self.removed = []
        self.flat = self.plan["protect"]
        self.table = {}
        self.labels = np.load(self.d / "fusion.npz")["label"]
        self.primary = np.zeros(len(self.f), int)
        self.P, self.F = view(d)
        self.seed = np.load(self.d / "seed.npy")
        self.items = {}
        front = int(self.seed.max())
        links = load(d, "links.json")
        front_ids = {
            i: name for name, ids, _ in self.plan["items"] for i in ids if i <= front
        }
        for j, (name, ids, shape) in enumerate(self.plan["items"], 1):
            ids = [
                i for i in ids if i <= front or front_ids.get(links.get(str(i))) != name
            ]
            if not ids:
                continue
            self.items[j] = dict(name=name, ids=ids, shape=shape)
            for ix in ids:
                self.table[ix] = j
        for k in np.unique(self.seed)[1:]:
            ii = self.F[self.seed == k]
            self.primary[ii[ii >= 0]] = k
        self.pts = {}
        with np.load(self.d / "regionfaces.npz") as faces:
            for k, g in list(self.items.items()):
                primary = [i for i in g["ids"] if i <= front]
                if primary:
                    pts = self.P[np.isin(self.seed, primary)]
                else:
                    ii = np.unique(np.concatenate([faces[str(i)] for i in g["ids"]]))
                    ii = ii[ii >= 0]
                    pts = self.c[ii]
                    vacant = ii[
                        (self.primary[ii] == 0) & ~np.isin(self.labels[ii], self.flat)
                    ]
                    self.labels[vacant] = g["ids"][0]
                if len(pts):
                    self.pts[k] = pts
                else:
                    del self.items[k]
        self.thresh = self.r**3 * 2.5e-6
        self.cut_start = time.perf_counter()

    def evidence(self, m):
        ids = self.faceids(m)
        if len(ids) == 0:
            return {}, 0.0, 0.0
        w = self.w[ids]
        F = np.bincount(self.primary[ids], weights=w, minlength=256)
        G = np.bincount(self.labels[ids], weights=w, minlength=256)
        ref = F + 0.50 * G
        total = max(w.sum(), 1e-15)
        groups = {
            k: float(ref[q["ids"]].sum() / total)
            for k, q in self.items.items()
            if ref[q["ids"]].sum() > total * 0.004
        }
        return (
            groups,
            float(ref[self.flat].sum() / total),
            float(w[self.labels[ids] > self.seed.max()].sum() / total),
        )

    def emit(self, m, tag=None, idx=None, **extra):
        if not safe(m, self.thresh * 0.12):
            return False
        if idx and not tag:
            tag = self.items[idx]["name"]
        self.children.append((m, tag or "object_group", dict(group=idx, **extra)))
        return True

    def thickness(self, a):
        return a["end"] - a["start"]

    def decide(self, tag, **kw):
        self.decisions.append(dict(type=tag, **kw))

    def run(self):
        if self.routes == "mounted":
            from regions.multisupport import secondary
            from regions.planar import mounted

            m = secondary(self, mounted(self))
        elif self.routes == "suspended":
            from regions.rod import suspended

            m = suspended(self)
        elif self.routes in ("layered", "cells", "surface_loads", "freeform_contact"):
            from regions.layers import horizontal
            from regions.zones import grid, valid_grid
            from regions.surface_loads import exposed, backed_bays, intact_loads

            m = grid(self) if self.routes == "cells" and valid_grid(self) else None
            if m is None and self.routes in ("cells", "layered"):
                m = backed_bays(self)
            if m is None:
                m = self.src
                if self.routes in ("layered", "surface_loads", "cells"):
                    m = intact_loads(self, m)
                if self.routes == "cells":
                    from regions.cell_regions import local_cells

                    cells = local_cells(self, m)
                    m = cells if cells is not None else horizontal(self, m)
                elif self.routes == "layered":
                    m = horizontal(self, m)
                if (not self.children or self.routes == "surface_loads"
                        or (self.routes == "layered" and self.rebuild is None)):
                    m = exposed(self, m)
            if (
                not self.children
                and self.items
                and (
                    not self.levels
                    or self.routes in ("freeform_contact", "surface_loads")
                )
            ):
                from regions.freeform import freeform

                m = freeform(self)
        else:
            m = self.src
        if not safe(m, self.thresh):
            raise ValueError("host volume")
        if self.routes in ("cells", "surface_loads"):
            from regions.surface_loads import link_fragments

            link_fragments(self)
        self.use_local = False
        from regions.localmesh import local

        m = local(self, m)
        from mesh_ops.clearance import adjust

        if not self.use_local:
            adjust(self)
        self.publish(m)

    def publish(self, host):
        folder = self.folder
        table = {}
        for i, (obj, name, metadata) in enumerate(
            [(host, "support", {}), *self.children]
        ):
            v, f, ids = data(obj, self.id)
            if len(f) == 0 or (ids < 0).all():
                raise RuntimeError("no measured surfaces")
            np.savez(folder / f"{i}.npz", v=v, f=f, ids=ids)
            table[i] = dict(
                category=name,
                volume=obj.volume(),
                dims=(np.ptp(v, 0) / self.r).tolist(),
                shells=len(obj.decompose()),
                triangles=len(f),
                **metadata,
            )
        delta = abs(sum(a["volume"] for a in table.values()) / self.src.volume() - 1)
        if self.rebuild is not None:
            x = self.rebuild.to_mesh()
            v = x.vert_properties[:, :3]
            f = x.tri_verts
            assert self.rebuild.status() == md.Error.NoError and len(v) > 0
            np.savez(folder / "frame.npz", v=v, f=f)
        assigned = set()
        for row in table.values():
            assigned.update(row.get("mask_groups") or [])
            if row.get("group"):
                assigned.add(row["group"])
        unmatched = sorted(set(self.items) - assigned)
        visible = {k: len(points) for k, points in self.pts.items()}
        total = max(1, sum(visible.values()))
        prominent = [k for k in unmatched if visible.get(k, 0) >= 0.15 * total]
        spec = dict(
            coverage={
                "proposed": len(self.items),
                "matched": len(self.items) - len(unmatched),
            },
            retained_groups=[self.items[k]["name"] for k in unmatched],
            unmatched_prominent=prominent,
            parts=table,
            route=self.routes,
            repairs=self.repairs,
            paint=self.paint,
            decisions=self.decisions,
            source_volume=self.src.volume(),
            pre_refit_volume_delta=delta,
            refitted=self.rebuild != None,
            elapsed=time.perf_counter() - self.cut_start,
        )
        if self.rebuild is not None:
            spec.update(fit_volume=self.rebuild.volume())
        spec.update(
            use_local=self.use_local,
            levels=self.levels,
            repair_intent=self.plan["repair"],
        )
        save(folder, "stats.json", spec)
        print(
            self.d.name,
            self.routes,
            len(self.children),
            "fit",
            spec["refitted"],
            "delta",
            delta,
            "seconds",
            round(spec["elapsed"], 2),
            flush=True,
        )


def solve(d, out="result", geometry_only=False):
    s = Cut(P(d), out)
    s.run()
    if not geometry_only:
        transfer(d, out)


if __name__ == "__main__":
    solve(sys.argv[1])
