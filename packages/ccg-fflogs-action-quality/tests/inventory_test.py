"""验证标注清单预检的并发上限、保存和恢复。"""

import json
from threading import Barrier, Event

import pytest
from ccg_fflogs_action_quality import annotation

from tests import _action_quality_fixtures as fixtures

raw_file = fixtures.raw_file
bridge_config = fixtures.bridge_config


@pytest.mark.parametrize("cancel", [False, True])
def test_scan_bounds_workers_saves_progress_and_resumes(raw_file, bridge_config, monkeypatch, cancel):
    from concurrent.futures import ThreadPoolExecutor

    from ccg_fflogs_action_quality import inventory as inventory_module

    fixtures.fake_process(monkeypatch)
    pairs = []
    for index in range(36):
        source = raw_file.with_name(f"scan-{index:02d}.json.br")
        source.write_bytes(raw_file.read_bytes())
        pairs.append((source, annotation.annotate_file(source, config=bridge_config)))
    index_path = pairs[0][1].parent / ".annotation-inventory.json"
    stop, first_workers = Event(), Barrier(2, timeout=5)
    checked, in_flight = [], []
    first_pass = True

    def validator(source, destination, **kwargs):
        checked.append(source)
        position = int(source.name.removeprefix("scan-").removesuffix(".json.br"))
        if first_pass and position < 2:
            first_workers.wait()
        if first_pass and position == 29:
            assert len(json.loads(index_path.read_text(encoding="utf-8"))["entries"]) >= 25
            if cancel:
                stop.set()
        return annotation.annotation_is_current(source, destination, **kwargs)

    original_wait = inventory_module.wait

    def wait(futures, **kwargs):
        in_flight.append(len(futures))
        return original_wait(futures, **kwargs)

    monkeypatch.setattr(inventory_module, "ProcessPoolExecutor",
                        lambda *, max_workers, initializer: ThreadPoolExecutor(max_workers=max_workers))
    monkeypatch.setattr(inventory_module, "wait", wait)
    inventory = inventory_module.AnnotationInventory(commit="test-commit", validator=validator)
    pending, skipped = inventory.partition(pairs, max_workers=2, stop=stop)
    assert max(in_flight) == 2
    saved = json.loads(index_path.read_text(encoding="utf-8"))["entries"]
    assert len(saved) == skipped
    if cancel:
        assert stop.is_set() and 25 <= skipped < len(pairs)
        assert len(pending) == len(pairs) - skipped
    else:
        assert skipped == len(pairs) and not pending

    first_pass = False
    checked.clear()
    resumed = inventory_module.AnnotationInventory(commit="test-commit", validator=validator)
    pending, resumed_count = resumed.partition(pairs, max_workers=2, stop=Event())
    assert resumed_count == len(pairs) and not pending
    assert {str(source) for source in checked} == {
        str(source) for source, destination in pairs if str(destination) not in saved
    }
