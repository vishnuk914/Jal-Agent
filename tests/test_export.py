"""Export/import of sessions, reports and datasets."""
import json

import pandas as pd
import pytest

from hydroagent.export import chat_to_markdown, dataset_to_csv, session_from_json, session_to_json

MESSAGES = [
    {"role": "user", "content": "Compare the 100-year floods."},
    {"role": "assistant", "content": "Arangali is most reliable.", "unverified": [],
     "tools": [{"name": "compare_stations", "arguments": {"datasets": ["arangali"]},
                "result": {"key_facts": ["RANKING (1 of 1 stations ranked): 1. Arangali"]},
                "figures": [object()], "error": None}]},
]


def test_session_round_trip_drops_figures_and_keeps_results():
    raw = session_to_json(MESSAGES)
    assert "object at" not in raw  # figures are not serialised
    back = session_from_json(raw.encode())
    assert [m["role"] for m in back] == ["user", "assistant"]
    assert back[1]["tools"][0]["result"]["key_facts"][0].startswith("RANKING")
    assert back[1]["tools"][0]["figures"] == []


@pytest.mark.parametrize("bad", [b"not json", b'{"messages": []}', b'{"format": "jalagent-session", "messages": []}',
                                 json.dumps({"format": "jalagent-session",
                                             "messages": [{"role": "system", "content": "x"}]}).encode()])
def test_invalid_sessions_are_rejected(bad):
    with pytest.raises(ValueError):
        session_from_json(bad)


def test_markdown_report_has_questions_tools_and_facts():
    md = chat_to_markdown(MESSAGES)
    assert "## Question 1" in md and "`compare_stations`" in md
    assert "RANKING (1 of 1 stations ranked)" in md and "Arangali is most reliable." in md


def test_dataset_csv_round_trips():
    s = pd.Series([1.5, 2.0], index=pd.DatetimeIndex(["2018-08-15", "2018-08-16"], name="date"))
    csv = dataset_to_csv(s, "m3/s")
    assert csv.splitlines()[0] == "date,value_m3_per_s"
    from hydroagent.data.store import read_csv_series
    assert read_csv_series(csv, "x").series.tolist() == [1.5, 2.0]
