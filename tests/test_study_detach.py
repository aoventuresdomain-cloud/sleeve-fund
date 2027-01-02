"""A study list can be left running on the server past its job's 6 hours (study.yml `detach`, HoE 22 Dec). Opt-in:
off by default, every other list runs as before. A detached run prints each engine pass's time (SLEEVE_PASS_TIMES)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from sleeve_fund.research.runner import run_backtest

WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "study.yml"


def _run_step() -> str:
    doc = yaml.safe_load(WORKFLOW.read_text())
    step = next(s for s in doc["jobs"]["study"]["steps"] if s.get("name") == "Run the list")
    return step["run"]


def test_detach_is_opt_in_and_off_by_default():
    doc = yaml.safe_load(WORKFLOW.read_text())
    inputs = doc[True]["workflow_dispatch"]["inputs"]  # YAML reads the key `on` as true
    assert inputs["detach"]["type"] == "boolean" and inputs["detach"]["default"] is False


def test_without_detach_the_list_runs_exactly_as_before():
    run = _run_step()
    attached = run.rsplit("else", 1)[1]
    assert "sudo docker compose run --rm -T --no-deps --name study-$RUN_ID $MOUNTS dashboard $RUN" in attached
    assert " -d " not in attached and "SLEEVE_PASS_TIMES" not in attached
    assert ('RUN="python -u -m sleeve_fund.research.rescore configs/studies/$LIST $ROWS --venue $VENUE --pair $PAIR'
            ' $DRY $TRIES"') in run


def test_a_detached_run_names_its_container_and_how_to_check_it():
    run = _run_step()
    detached = run.split('if [ "$DETACH" = true ]; then', 1)[1].rsplit("else", 1)[0]
    assert "docker compose run -d --rm -T --no-deps -e SLEEVE_PASS_TIMES=1 --name study-$RUN_ID" in detached
    assert "left running on the server as study-$RUN_ID" in detached
    assert "study-admin" in detached and "docker logs study-$RUN_ID" in detached


def _bars():
    idx = pd.date_range("2024-01-01", periods=40, freq="1D", tz="UTC")
    c = pd.Series(range(100, 140), index=idx, dtype=float)
    return pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c, "volume": 1e6})


def test_each_engine_pass_prints_its_time_only_when_asked(instrument, monkeypatch, capfd):
    run_backtest("trend_filter", _bars(), instrument, params={"fast": 2, "slow": 5})
    assert "pass " not in capfd.readouterr().out
    monkeypatch.setenv("SLEEVE_PASS_TIMES", "1")
    run_backtest("trend_filter", _bars(), instrument, params={"fast": 2, "slow": 5})
    line = [x for x in capfd.readouterr().out.splitlines() if x.startswith("pass ")]
    assert len(line) == 1
    assert ": BTC/USD 2024-01-01 to 2024-02-09, 40 bars, " in line[0] and line[0].endswith("s")
