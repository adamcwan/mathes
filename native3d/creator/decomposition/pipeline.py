"""A bounded, local post-delivery pipeline. No scene handle, asset generation or verifier calls."""

import os
import secrets
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

from native3d.creator.local import configured_local_pool, managed_run
from native3d.creator.generation.local_mesh import LocalGPUQueue, MeshDeadline, stop_owned_child
from native3d.runtime.storage import digest, read, write
from native3d.creator.decomposition import decisions

WORKER = Path(__file__).with_name("worker").resolve()


class Pipeline:
    def __init__(self, config, until, update):
        self.options = config["decomposition"]
        paths = self.options["paths"]
        self.api = self.options["api"]
        self.until = until
        self.update = update
        self.blender = [
            config["runtime"]["NATIVE3D_BLENDER"],
            "-b",
            "--factory-startup",
            "--disable-autoexec",
            "-t",
            "4",
            "--python-exit-code",
            "1",
            "-P",
        ]
        self.python = [paths["python"], "-B", "-u"]
        self.local = configured_local_pool(config)
        self.gpu = LocalGPUQueue(
            config["perception"]["gpu_lock_path"],
            config["mathes"]["limits"].get("local_gpu", 1),
        )
        self.env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("PYTHONPATH", "PYTHONHOME", "PYTHONOPTIMIZE")
        }
        self.env.update(
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONUTF8="1",
            OMP_NUM_THREADS="3",
            MKL_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="1",
            DECOMP_SAM2=paths["sam2"],
            DECOMP_SAM_SOURCE=str(Path(config["local_models"]["third_party"]) / "sam2"),
            DECOMP_GEO_CODE=paths["geosam2_source"],
            DECOMP_GEO_MODEL=paths["geosam2"],
            DECOMP_TIMEOUT=str(self.options["deadline_seconds"]),
        )
        if paths.get("extra_packages"):
            self.env["PYTHONPATH"] = paths["extra_packages"]

    def left(self):
        n = self.until - time.monotonic()
        if n <= 0:
            raise TimeoutError("Decomposition deadline")
        return n

    def gpu_pass(self, mode, dirs):
        ready = "render.ok" if mode == "sam" else "ready.ok"
        while not any((d / ready).exists() for d in dirs):
            if all((d / "stop").exists() for d in dirs):
                return
            time.sleep(min(0.1, self.left()))
        with (
            self.gpu.slot(MeshDeadline(self.left()), "decomposition:" + mode) as lease,
            (dirs[0].parent / (mode + ".log")).open("wb") as log,
        ):
            child = lease.spawn(
                self.python + ["gpu.py", mode, *map(str, dirs)],
                env=self.env,
                cwd=WORKER,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            try:
                if child.wait(timeout=self.left()):
                    raise RuntimeError(mode)
            finally:
                if child.poll() is None:
                    stop_owned_child(child)

    def gpu_stages(self, dirs):
        # One shared device reservation per pass. Release it before repair, review and packing.
        for mode in ("sam", "geo"):
            try:
                self.gpu_pass(mode, dirs)
            except Exception:
                for d in dirs:
                    if not (d / (mode + ".ok")).exists():
                        (d / (mode + ".failed")).touch()
                if mode == "geo":
                    return

    def wait_gpu(self, d, mode, plan=None):
        while not (d / (mode + ".ok")).is_file():
            if (
                plan is not None
                and plan.done()
                and (plan.exception() or plan.result() == "retain")
            ):
                return False
            if (d / (mode + ".failed")).exists():
                raise RuntimeError(mode)
            time.sleep(min(0.08, self.left()))
        return True

    def one(self, d, asset, models):
        name = asset["asset_id"]
        folder = d / "result"
        start = time.monotonic()
        stage = "source"
        timeline = {}

        def mark(label):
            nonlocal stage
            stage = label
            timeline[label] = round(time.monotonic() - start, 3)
            self.update(name, stage=label, status="running")

        def step(label, script, *args, blender=False):
            mark(label)
            command = (
                (self.blender if blender else self.python)
                + [script]
                + (["--"] if blender else [])
                + list(map(str, args))
            )
            with (
                (
                    self.local.slot(timeout=self.left())
                    if blender and self.local
                    else nullcontext()
                ),
                (d / (label + ".log")).open("wb") as f,
            ):
                managed_run(
                    command,
                    cwd=WORKER,
                    env=self.env,
                    stdin=subprocess.DEVNULL,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    check=True,
                    timeout=self.left(),
                )

        def decide(fn, *args):
            return fn(d, self.api, self.left(), *args)

        try:
            self.left()
            shutil.copyfile(asset["blend_path"], d / "original.blend")
            if digest(d / "original.blend") != asset["sha256"]:
                raise ValueError("Source changed")
            write(
                d / "spec.json",
                dict(
                    asset_id=asset["asset_id"],
                    root_object=asset["root_object"],
                    sha256=asset["sha256"],
                    members=asset.get("members", [])[:48],
                ),
            )
            step("extract", "extract.py", d, blender=True)
            step("views", "views.py", d)
            (d / "render.ok").touch()
            mark("sam")
            self.wait_gpu(d, "sam")
            step("propose", "prepare.py", "propose", d)
            plan = models.submit(decide, decisions.plan)
            mark("geo")
            if self.wait_gpu(d, "geo", plan):
                step("fusion", "prepare.py", "fusion", d)
            mark("plan")
            if plan.result(timeout=self.left()) == "retain":
                return dict(status="retained", reason="no_separable_loads")
            step("cut", "isolate.py", d)
            stats = read(folder / "checked.json")
            if len(stats["parts"]) < 2:
                return dict(
                    status="retained",
                    reason="no_supported_cut",
                    coverage=stats.get("coverage"),
                    retained_groups=stats.get("retained_groups", []),
                )
            if stats.get("nfail") or stats.get("failures"):
                return dict(status="retained", reason="invalid_cut")
            if self.options["repair_review"] and stats.get("use_local"):
                reverse = bool(secrets.randbits(1))
                step("preview", "sheet.py", d, int(reverse))
                mark("review")
                if not models.submit(decide, decisions.review, reverse).result(
                    timeout=self.left()
                ):
                    return dict(status="retained", reason="repair_hold")
            step("pack", "pack.py", str(d) + ":result", blender=True)
            step("qa", "qa.py", d)
            qa = read(folder / "qa.json")
            preview = folder / "isolation.jpg"
            inspection = dict(
                inspection=qa["status"],
                flags=qa.get("flags", []),
                large_fill=qa.get("large_fill", []),
                review_parts=qa.get("review", []),
                preview_path=str(preview) if preview.is_file() else None,
            )
            if (
                qa["status"] not in ("candidate", "review")
                or qa["n"] != qa["move"]
                or not qa.get("appearance")
            ):
                return dict(status="retained", reason="quality_gate", **inspection)
            result = dict(
                status="ready",
                **inspection,
                part_count=qa["n"],
                coverage=stats.get("coverage"),
                retained_groups=stats.get("retained_groups", []),
                appearance=qa["appearance"],
                review_views=qa.get("review_views", 0),
                repair=read(folder / "checked.json").get("repair_choice", "automatic"),
            )
            for kind in ("assembled", "support"):
                path = folder / (kind + ".blend")
                result[kind + "_path"] = str(path)
                result[kind + "_sha256"] = digest(path)
            self.left()
            return result
        except Exception as exc:
            if stage == "views" and time.monotonic() < self.until:
                try:
                    if read(d / "topology.json").get("status") == "render_only":
                        return dict(status="retained", reason="open_or_invalid_surface")
                except (OSError, ValueError, AttributeError):
                    pass
            return dict(
                status="retained",
                reason="deadline"
                if time.monotonic() >= self.until
                else stage + "_failed",
                error_type=type(exc).__name__,
            )
        finally:
            (d / "stop").touch()
            write(
                d / "timeline.json",
                dict(timeline, elapsed_s=round(time.monotonic() - start, 3)),
            )

    def run(self, items):
        from concurrent.futures import as_completed

        limits = self.options["limits"]
        size = min(limits["assets"], len(items))
        if not size:
            return
        with (
            ThreadPoolExecutor(min(limits["llm"], size)) as models,
            ThreadPoolExecutor(size + 1) as workers,
        ):
            for i in range(0, len(items), size):
                self.left()
                wave = items[i : i + size]
                dirs = [d for d, asset in wave]
                for d in dirs:
                    d.mkdir()
                gpu = workers.submit(self.gpu_stages, dirs)
                futures = {
                    workers.submit(self.one, d, asset, models): asset["asset_id"]
                    for d, asset in wave
                }
                for f in as_completed(futures):
                    self.update(futures[f], stage="done", **f.result())
                gpu.result()
                for d in dirs:
                    self.release_scratch(d)

    @staticmethod
    def release_scratch(folder):
        """Keep the packed results, small audit images, decisions, logs and QA reports."""
        for directory in (folder, folder / "views", folder / "result"):
            if not directory.is_dir() or directory.resolve() not in (
                folder,
                folder / "views",
                folder / "result",
            ):
                continue
            for p in directory.iterdir():
                if p.suffix in (".npz", ".npy", ".png") or p.name == "original.blend":
                    try:
                        p.unlink()
                    except OSError:
                        pass
