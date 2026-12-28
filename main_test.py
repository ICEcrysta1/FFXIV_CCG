from __future__ import annotations

import json
from types import SimpleNamespace
from typing import ClassVar, Self

import main


class _FakeBackend:
    instances: ClassVar[list[_FakeBackend]] = []

    def __init__(self, *, job_tag: str):
        self.job_tag = job_tag
        self.ready = 0.0
        self.calls: list[tuple[str, object]] = []
        self.__class__.instances.append(self)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def observe_at(
        self,
        timestamp: float,
        *,
        format: str = "seconds",
    ) -> SimpleNamespace:
        self.calls.append(("observe_at", (timestamp, format)))
        if format == "vector":
            return SimpleNamespace(
                context={
                    "action_keys": ["fire_iii", "fire_iv"],
                    "action_legal_mask": [True, False],
                    "action_values": [1.0, 1.0],
                }
            )
        return SimpleNamespace(
            timestamp=timestamp,
            next_scheduled_event_time=None,
            context={
                "time_seconds": timestamp,
                "cast_remaining_seconds": 0.0,
                "gcd_remaining_seconds": max(0, self.ready - timestamp),
                "weave_window_seconds": max(0, self.ready - timestamp),
                "mp": 0,
                "astral_fire": 3,
                "umbral_ice": 0,
                "umbral_hearts": 0,
                "astral_soul": 0,
                "polyglot": 0,
            }
        )

    def observe_decision_at(self, timestamp: float) -> SimpleNamespace:
        self.calls.append(("observe_decision_at", timestamp))
        remaining = max(0, self.ready - timestamp)
        return SimpleNamespace(
            timestamp=timestamp,
            next_scheduled_event_time=None,
            cast_remaining_seconds=0.0,
            gcd_remaining_seconds=remaining,
            weave_window_seconds=remaining,
        )

    def submit_action(self, timestamp: float, action: str, **kwargs) -> SimpleNamespace:
        self.calls.append(("submit_action", (timestamp, action)))
        accepted = max(self.ready, timestamp)
        self.ready = accepted + 2.5
        return SimpleNamespace(accepted=True, accepted_timestamp=accepted, is_gcd=True)


class _FakeEngine:
    def __init__(self, job_tag, *, capacity):
        self.job_tag = job_tag
        self.capacity = capacity

    def create_backend(self, **_kwargs):
        return _FakeBackend(job_tag=self.job_tag)

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None


def test_list_actions_uses_vector_observation(monkeypatch, capsys):
    _FakeBackend.instances.clear()
    monkeypatch.setattr(main, "InProcessEngine", _FakeEngine)

    monkeypatch.setattr("sys.argv", ["main", "list-actions", "--job-tag", "black_mage"])
    main.main()

    assert capsys.readouterr().out.splitlines() == ["fire_iii"]
    calls = _FakeBackend.instances[0].calls
    assert calls == [("observe_at", (0.0, "vector"))]


def test_smoke_uses_absolute_time_protocol(monkeypatch, capsys):
    _FakeBackend.instances.clear()
    monkeypatch.setattr(main, "InProcessEngine", _FakeEngine)

    monkeypatch.setattr("sys.argv", ["main", "smoke", "--job-tag", "black_mage"])
    main.main()

    output = json.loads(capsys.readouterr().out)
    assert output["time"] == 14.95
    calls = _FakeBackend.instances[0].calls
    assert sum(call[0] == "submit_action" for call in calls) == 6
    assert [call for call in calls if call[0] == "observe_at"] == [("observe_at", (14.95, "seconds"))]
    assert not any(call[0] in {"step", "advance", "format_vector_state"} for call in calls)
