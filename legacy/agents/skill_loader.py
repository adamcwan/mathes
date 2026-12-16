"""Runtime skill loader for Asset Generator / Verifier (project skills/, not Cursor IDE)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SKILLS_ROOT = PROJECT_ROOT / "skills"
DEFAULT_REGISTRY = DEFAULT_SKILLS_ROOT / "registry.yaml"

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n(.*)$", re.DOTALL)


@dataclass
class SkillSpec:
    id: str
    path: Path
    audience: str = "asset_generator"
    always: bool = True
    on_demand_triggers: list[str] = field(default_factory=list)
    max_chars: int = 2500
    description: str = ""
    body: str = ""

    def truncated_body(self) -> str:
        text = self.body.strip()
        if len(text) <= self.max_chars:
            return text
        return text[: self.max_chars - 3].rstrip() + "..."


@dataclass
class SkillLoadContext:
    """Signals used for on-demand skill boosting."""

    audience: str = "asset_generator"
    workflow: str = "procedural"  # procedural | 3d_gen | legacy
    verifier_feedback: str = ""
    renders_stale: bool = False
    consecutive_executes: int = 0
    has_plan_parts: bool = False
    physics_hint: dict[str, Any] = field(default_factory=dict)
    description: str = ""


@dataclass
class SkillLoaderConfig:
    enabled: bool = True
    root: Path = DEFAULT_SKILLS_ROOT
    registry_path: Path | None = None
    audiences: list[str] = field(default_factory=lambda: ["asset_generator"])
    max_total_chars: int = 6000


def _parse_frontmatter(raw: str) -> tuple[dict[str, Any], str]:
    m = _FRONTMATTER_RE.match(raw.strip() + ("\n" if not raw.endswith("\n") else ""))
    if not m:
        # tolerate missing trailing newline
        m = _FRONTMATTER_RE.match(raw.strip())
    if not m:
        return {}, raw.strip()
    meta = yaml.safe_load(m.group(1)) or {}
    if not isinstance(meta, dict):
        meta = {}
    return meta, m.group(2).strip()


class SkillLoader:
    def __init__(self, config: SkillLoaderConfig | None = None):
        self.config = config or SkillLoaderConfig()
        self._skills: list[SkillSpec] = []
        if self.config.enabled:
            self._load_registry()

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None, *, project_root: Path | None = None) -> "SkillLoader":
        raw = raw or {}
        root_base = project_root or PROJECT_ROOT
        root = Path(raw.get("root") or "skills")
        if not root.is_absolute():
            root = (root_base / root).resolve()
        registry_path = root / "registry.yaml"
        if raw.get("registry"):
            rp = Path(raw["registry"])
            registry_path = rp if rp.is_absolute() else (root_base / rp).resolve()
        cfg = SkillLoaderConfig(
            enabled=bool(raw.get("enabled", True)),
            root=root,
            registry_path=registry_path,
            audiences=list(raw.get("audiences") or ["asset_generator"]),
            max_total_chars=int(raw.get("max_total_chars") or 6000),
        )
        return cls(cfg)

    def _load_registry(self) -> None:
        reg_path = self.config.registry_path or (self.config.root / "registry.yaml")
        if not reg_path.is_file():
            return
        data = yaml.safe_load(reg_path.read_text(encoding="utf-8")) or {}
        if data.get("max_total_chars"):
            self.config.max_total_chars = int(data["max_total_chars"])
        for item in data.get("skills") or []:
            rel = item.get("path")
            if not rel:
                continue
            path = self.config.root / rel
            if not path.is_file():
                continue
            meta, body = _parse_frontmatter(path.read_text(encoding="utf-8"))
            sid = str(item.get("id") or meta.get("name") or path.parent.name)
            self._skills.append(
                SkillSpec(
                    id=sid,
                    path=path,
                    audience=str(item.get("audience") or meta.get("audience") or "asset_generator"),
                    always=bool(item.get("always", meta.get("always", True))),
                    on_demand_triggers=[
                        str(t)
                        for t in (
                            item.get("on_demand_triggers")
                            or meta.get("on_demand_triggers")
                            or []
                        )
                    ],
                    max_chars=int(item.get("max_chars") or meta.get("max_chars") or 2500),
                    description=str(meta.get("description") or ""),
                    body=body,
                )
            )

    def list_skills(self, audience: str | None = None) -> list[SkillSpec]:
        if audience is None:
            return list(self._skills)
        return [s for s in self._skills if s.audience == audience]

    def _trigger_active(self, trigger: str, ctx: SkillLoadContext) -> bool:
        fb = (ctx.verifier_feedback or "").lower()
        desc = (ctx.description or "").lower()
        ph = ctx.physics_hint or {}
        if trigger == "material_feedback":
            return any(k in fb for k in ("material", "材质", "fabric", "wood", "metal"))
        if trigger == "color_feedback":
            return any(k in fb for k in ("color", "colour", "orange", "brown", "grey", "gray", "颜色", "橙", "wood"))
        if trigger == "renders_stale":
            return bool(ctx.renders_stale)
        if trigger == "consecutive_executes":
            return int(ctx.consecutive_executes) >= 2
        if trigger == "has_plan_parts":
            return bool(ctx.has_plan_parts)
        if trigger == "sim_ready_hint":
            if ph.get("sim_ready") or ph.get("articulated"):
                return True
            return any(k in desc for k in ("sim-ready", "sim_ready", "articulated", "joint", "drawer", "prismatic"))
        if trigger == "joint_hint":
            if ph.get("joint_type") or ph.get("movable_parts"):
                return True
            return any(k in desc for k in ("joint", "prismatic", "slider", "drawer", "hinge"))
        return False

    def select(self, ctx: SkillLoadContext) -> list[SkillSpec]:
        if not self.config.enabled:
            return []
        if ctx.workflow == "3d_gen":
            return []
        if ctx.audience not in self.config.audiences and self.config.audiences:
            # still allow if audience matches skill and audiences list empty-safe
            pass
        selected: list[SkillSpec] = []
        seen: set[str] = set()
        for skill in self._skills:
            if skill.audience != ctx.audience:
                continue
            if self.config.audiences and skill.audience not in self.config.audiences:
                continue
            boost = any(self._trigger_active(t, ctx) for t in skill.on_demand_triggers)
            if skill.always or boost:
                if skill.id not in seen:
                    selected.append(skill)
                    seen.add(skill.id)
        # Boosted skills first for emphasis when truncating
        selected.sort(
            key=lambda s: (
                0
                if any(self._trigger_active(t, ctx) for t in s.on_demand_triggers)
                else 1,
                s.id,
            )
        )
        return selected

    def format_block(self, ctx: SkillLoadContext) -> str:
        skills = self.select(ctx)
        if not skills:
            return ""
        parts: list[str] = ["# Runtime skills (follow these domain rules)"]
        used = 0
        budget = self.config.max_total_chars
        for skill in skills:
            header = f"\n## Skill: {skill.id}\n"
            body = skill.truncated_body()
            chunk = header + body + "\n"
            if used + len(chunk) > budget:
                remain = budget - used - len(header) - 20
                if remain < 200:
                    break
                chunk = header + body[:remain].rstrip() + "...\n"
                parts.append(chunk)
                break
            parts.append(chunk)
            used += len(chunk)
        return "\n".join(parts).strip()
