"""读取基准清单、基础 GCD 档位和原始 JSON 场景。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ccg_config.json import read_json
from ccg_config.project import parse_positive_number
from ccg_config.yaml import read_yaml, reject_unknown_keys
from ccg_contracts.schema import SCENE_WINDOW_ORDER

DEFAULT_SUITE = Path(__file__).parent / "cases" / "suite.yaml"
DEFAULT_GCD_CONFIG = DEFAULT_SUITE.with_name("gcd.yaml")


@dataclass(frozen=True)
class BenchmarkCase:
    id: str
    duration_seconds: float
    scene_context: dict[str, object]
    opening_actions: tuple[str, ...] = ()
    prepull_seconds: float = 0.0


@dataclass(frozen=True)
class BenchmarkCategory:
    id: str
    description: str
    weight: float
    cases: tuple[BenchmarkCase, ...]
    job_tag: str | None = None


@dataclass(frozen=True)
class BenchmarkSuite:
    version: int
    categories: tuple[BenchmarkCategory, ...]
    base_gcd_seconds: tuple[float, ...]

    def categories_for_job(self, job_tag: str) -> tuple[BenchmarkCategory, ...]:
        return tuple(category for category in self.categories if category.job_tag in (None, job_tag))


def _entries(value: object, field: str) -> list[dict[str, object]]:
    if not isinstance(value, list) or not value or not all(isinstance(item, dict) for item in value):
        raise ValueError(f"{field} must be a nonempty list of mappings")
    return value


def _text(entry: dict[str, object], field: str) -> str:
    value = entry.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"benchmark {field} must be nonempty text")
    return value.strip()


def load_suite(path: str | Path = DEFAULT_SUITE) -> BenchmarkSuite:
    """按清单顺序读入场景，供多个模型在同一批数据上评分。"""
    manifest = Path(path).resolve()
    raw = read_yaml(manifest, description="benchmark suite")
    reject_unknown_keys(raw, {"version", "categories"}, section=f"{manifest} benchmark suite")
    version = raw.get("version")
    if type(version) is not int or version < 1:
        raise ValueError("benchmark version must be a positive integer")
    gcd_config = read_yaml(DEFAULT_GCD_CONFIG, description="benchmark GCD configuration")
    reject_unknown_keys(gcd_config, {"base_gcd_seconds"}, section=str(DEFAULT_GCD_CONFIG))
    gcd_values = gcd_config.get("base_gcd_seconds")
    if not isinstance(gcd_values, list) or not gcd_values:
        raise ValueError("benchmark base_gcd_seconds must be a nonempty list")
    base_gcd_seconds = tuple(parse_positive_number(value, "benchmark base_gcd_seconds") for value in gcd_values)
    if len(set(base_gcd_seconds)) != len(base_gcd_seconds):
        raise ValueError("benchmark base_gcd_seconds must not contain duplicates")
    categories = []
    category_ids: set[str] = set()
    window_keys = {key for key, _ in SCENE_WINDOW_ORDER}
    for category in _entries(raw.get("categories"), "benchmark categories"):
        category_id = _text(category, "id")
        reject_unknown_keys(
            category, {"id", "description", "weight", "folder", "job_tag"}, section=f"{manifest} category {category_id}",
        )
        if category_id in category_ids:
            raise ValueError(f"duplicate benchmark category: {category_id}")
        category_ids.add(category_id)
        description = _text(category, "description")
        weight = parse_positive_number(category.get("weight"), f"category {category_id} weight", allow_zero=True)
        folder = manifest.parent / _text(category, "folder")
        scene_paths = sorted(path for path in folder.glob("*.json") if path.is_file())
        if not scene_paths:
            raise FileNotFoundError(f"benchmark category {category_id} has no JSON scenes: {folder}")
        cases = []
        for scene_path in scene_paths:
            scene = read_json(scene_path)
            if not isinstance(scene, dict) or not isinstance(scene.get("scene_context"), dict):
                raise TypeError(f"benchmark scene requires a scene_context mapping: {scene_path}")
            reject_unknown_keys(
                scene, {"duration_seconds", "scene_context", "opening_actions", "prepull_seconds"},
                section=str(scene_path),
            )
            scene_context = scene["scene_context"]
            reject_unknown_keys(scene_context, window_keys, section=f"{scene_path} scene_context")
            for key, window in scene_context.items():
                if window is not None:
                    reject_unknown_keys(window, {"feature_keys", "tokens"}, section=f"{scene_path} scene_context.{key}")
            opening_actions = scene.get("opening_actions", [])
            if not isinstance(opening_actions, list) or not all(
                isinstance(action, str) and action.strip() for action in opening_actions
            ):
                raise ValueError(f"benchmark opening_actions must be a list of action keys: {scene_path}")
            prepull_seconds = parse_positive_number(
                scene.get("prepull_seconds", 0), f"{scene_path} prepull_seconds", allow_zero=True,
            )
            if prepull_seconds and not opening_actions:
                raise ValueError(f"benchmark prepull requires opening_actions: {scene_path}")
            cases.append(BenchmarkCase(
                id=scene_path.stem,
                duration_seconds=parse_positive_number(scene.get("duration_seconds"), f"{scene_path} duration_seconds"),
                scene_context=scene_context,
                opening_actions=tuple(action.strip() for action in opening_actions),
                prepull_seconds=prepull_seconds,
            ))
        job_tag = _text(category, "job_tag") if "job_tag" in category else None
        categories.append(BenchmarkCategory(category_id, description, weight, tuple(cases), job_tag))
    if not any(category.weight > 0 for category in categories):
        raise ValueError("benchmark requires a positive category weight")
    return BenchmarkSuite(version, tuple(categories), base_gcd_seconds)
