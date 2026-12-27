"""基准清单和场景拒绝未声明字段。"""

import pytest
from ccg_benchmark.suite import load_suite
from ccg_config.json import write_json
from ccg_config.yaml import write_yaml


@pytest.mark.parametrize("section", ["suite", "category", "case", "context", "window"])
def test_benchmark_suite_rejects_unknown_fields(tmp_path, section):
    scene_path = tmp_path / "dummy" / "01.json"
    category = {"id": "dummy", "description": "木桩", "weight": 100, "folder": "dummy"}
    manifest = {"version": 1, "categories": [category]}
    window = {"feature_keys": [], "tokens": []}
    context = {"targetable_window_context": window}
    scene = {"duration_seconds": 10.0, "base_gcd_seconds": 2.5, "scene_context": context}
    {"suite": manifest, "category": category, "case": scene, "context": context, "window": window}[section]["unknown_field"] = 0
    write_json(scene_path, scene)
    path = tmp_path / "suite.yaml"
    write_yaml(path, manifest)

    with pytest.raises(ValueError, match="options: unknown_field"):
        load_suite(path)
