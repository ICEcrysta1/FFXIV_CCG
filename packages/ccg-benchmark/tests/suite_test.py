"""基准清单和单类别场景的加载契约。"""

import pytest
from ccg_benchmark import suite
from ccg_config.json import write_json
from ccg_config.yaml import write_yaml


@pytest.mark.parametrize("section", ["suite", "category", "case", "context", "window"])
def test_benchmark_suite_rejects_unknown_fields(tmp_path, section):
    scene_path = tmp_path / "dummy" / "01.json"
    category = {"id": "dummy", "description": "木桩", "weight": 100, "folder": "dummy"}
    manifest = {"version": 1, "categories": [category]}
    window = {"feature_keys": [], "tokens": []}
    context = {"targetable_window_context": window}
    scene = {"duration_seconds": 10.0, "scene_context": context}
    {"suite": manifest, "category": category, "case": scene, "context": context, "window": window}[section]["unknown_field"] = 0
    write_json(scene_path, scene)
    path = tmp_path / "suite.yaml"
    write_yaml(path, manifest)

    with pytest.raises(ValueError, match="options: unknown_field"):
        suite.load_suite(path)


def test_load_category_cases_only_reads_requested_scenes(tmp_path, monkeypatch):
    path = tmp_path / "suite.yaml"
    write_yaml(path, {
        "version": 1,
        "categories": [
            {"id": "dummy", "description": "木桩", "weight": 10, "folder": "missing"},
            {"id": "mixed", "description": "混合机制", "weight": 90, "folder": "mixed", "job_tag": "black_mage"},
        ],
    })
    monkeypatch.setattr(suite, "DEFAULT_GCD_CONFIG", tmp_path / "missing-gcd.yaml")
    scene = {"duration_seconds": 10.0, "scene_context": {}}
    write_json(tmp_path / "mixed" / "fru_01.json", scene)
    write_json(tmp_path / "mixed" / "dm_01.json", scene)

    cases = suite.load_category_cases("mixed", job_tag="black_mage", path=path)
    assert [case.id for case in cases] == ["dm_01", "fru_01"]
    with pytest.raises(ValueError, match="not available for job"):
        suite.load_category_cases("mixed", job_tag="machinist", path=path)
