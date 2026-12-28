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


def _text(entry: dict[str, object], field: str) -> str:
    value = entry.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"benchmark {field} must be nonempty text")
    return value.strip()


def _read_suite_manifest(manifest: Path) -> tuple[int, list[dict[str, object]]]:
    raw = read_yaml(manifest, description="benchmark suite")
    reject_unknown_keys(raw, {"version", "categories"}, section=f"{manifest} benchmark suite")
    version = raw.get("version")
    if type(version) is not int or version < 1:
        raise ValueError("benchmark version must be a positive integer")
    categories = raw.get("categories")
    if not isinstance(categories, list) or not categories or not all(isinstance(entry, dict) for entry in categories):
        raise ValueError("benchmark categories must be a nonempty list of mappings")
    return version, categories


def parse_base_gcd_seconds(values: object) -> tuple[float, ...]:
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError("benchmark base_gcd_seconds must be a nonempty sequence")
    gcds = tuple(parse_positive_number(value, "benchmark base_gcd_seconds") for value in values)
    if len(set(gcds)) != len(gcds):
        raise ValueError("benchmark base_gcd_seconds must not contain duplicates")
    return gcds


def _load_cases(
    manifest: Path,
    category: dict[str, object],
    category_id: str,
    *,
    job_tag: str | None = None,
) -> tuple[str | None, tuple[BenchmarkCase, ...]]:
    reject_unknown_keys(
        category, {"id", "description", "weight", "folder", "job_tag"}, section=f"{manifest} category {category_id}",
    )
    category_job = _text(category, "job_tag") if "job_tag" in category else None
    if job_tag is not None and category_job not in (None, job_tag):
        raise ValueError(f"benchmark category {category_id!r} is not available for job {job_tag!r}")
    folder = manifest.parent / _text(category, "folder")
    scene_paths = sorted(path for path in folder.glob("*.json") if path.is_file())
    if not scene_paths:
        raise FileNotFoundError(f"benchmark category {category_id} has no JSON scenes: {folder}")
    cases = []
    window_keys = {key for key, _ in SCENE_WINDOW_ORDER}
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
    return category_job, tuple(cases)


def load_category_cases(
    category_id: str, *, job_tag: str, path: str | Path = DEFAULT_SUITE,
) -> tuple[BenchmarkCase, ...]:
    """按清单定位单个类别的场景，供使用自身 GCD 的回放调用。"""
    manifest = Path(path).resolve()
    _, categories = _read_suite_manifest(manifest)
    matches = [
        category for category in categories
        if isinstance(key := category.get("id"), str) and key.strip() == category_id
    ]
    if not matches:
        raise ValueError(f"benchmark category not found: {category_id}")
    if len(matches) > 1:
        raise ValueError(f"duplicate benchmark category: {category_id}")
    _, cases = _load_cases(manifest, matches[0], category_id, job_tag=job_tag)
    return cases


def load_suite(path: str | Path = DEFAULT_SUITE) -> BenchmarkSuite:
    """按清单顺序读入场景，供多个模型在同一批数据上评分。"""
    manifest = Path(path).resolve()
    version, entries = _read_suite_manifest(manifest)
    gcd_config = read_yaml(DEFAULT_GCD_CONFIG, description="benchmark GCD configuration")
    reject_unknown_keys(gcd_config, {"base_gcd_seconds"}, section=str(DEFAULT_GCD_CONFIG))
    base_gcd_seconds = parse_base_gcd_seconds(gcd_config.get("base_gcd_seconds"))
    categories = []
    category_ids: set[str] = set()
    for category in entries:
        category_id = _text(category, "id")
        if category_id in category_ids:
            raise ValueError(f"duplicate benchmark category: {category_id}")
        category_ids.add(category_id)
        description = _text(category, "description")
        weight = parse_positive_number(category.get("weight"), f"category {category_id} weight", allow_zero=True)
        category_job, cases = _load_cases(manifest, category, category_id)
        categories.append(BenchmarkCategory(category_id, description, weight, cases, category_job))
    if not any(category.weight > 0 for category in categories):
        raise ValueError("benchmark requires a positive category weight")
    return BenchmarkSuite(version, tuple(categories), base_gcd_seconds)
