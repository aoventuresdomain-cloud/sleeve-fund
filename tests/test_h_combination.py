"""The H combination (Advisor 18 Nov 17:38; the Researcher's file, byte for byte): H0's short side only (H7), H1's
6-candle time stop and P1's short-side break filter, combined by rule and nothing else."""

from __future__ import annotations

import hashlib
from pathlib import Path

from sleeve_fund.research.variants import PREREGISTERED, definition_path
from sleeve_fund.strategies.definitions import check_definition, load_definition_file

VARIANTS = Path(__file__).resolve().parents[1] / "configs" / "definitions" / "variants"
NAME = "qrhc_trend_pullback_combination"
RAW = "87d851f87d810cbe8a99b05b50034d779b4f2a3a5f36db3b3e077c0f9d824339"


def _load(name):
    return load_definition_file(VARIANTS / f"{name}.toml")


def test_the_combination_is_the_researchers_file_and_checks_on_4h():
    assert hashlib.sha256(definition_path(NAME).read_bytes()).hexdigest() == RAW
    check_definition(_load(NAME), bar_minutes=240)
    assert PREREGISTERED[NAME.upper()] == {"definition": NAME, "params": {}}


def test_the_combination_is_h7_with_h1s_time_stop_and_p1s_short_filter_and_nothing_else():
    c, h0 = _load(NAME), _load("qrh0_trend_pullback")
    h1, h7, p1 = _load("qrh1_trend_pullback_ts6"), _load("qrh7_trend_pullback_short_only"), _load(
        "qrhp1_trend_pullback_break_filter")
    assert "long" not in c and set(c["exits"]) == {"short"}  # H7: short only
    assert c["blocks"] == h0["blocks"] == h7["blocks"]
    assert c["short"]["entry"] == p1["short"]["entry"]  # P1: H0's short entry plus RSI(2) at most 98
    assert c["short"]["exit"] == h0["short"]["exit"] == h7["short"]["exit"]
    assert c["exits"]["short"] == h1["exits"]["short"]  # H1: H0's stop, the time stop at 6 candles
    assert c["exits"]["short"]["time_stop"] == {"bars": 6} and h0["exits"]["short"]["time_stop"] == {"bars": 10}
    assert set(c) - {"name", "title", "reason"} == {"version", "blocks", "short", "exits"}


LIST = Path(__file__).resolve().parents[1] / "configs" / "studies" / "h-combination-list.md"
H_IMPROVE = LIST.with_name("family-h-improve-list.md")


def test_the_list_runs_the_one_row_on_h0s_sealed_dates_as_family_b_try_30():
    from sleeve_fund.research import rescore, rounds
    from sleeve_fund.research.pinned import parse

    text = LIST.read_text(encoding="utf-8")
    p = parse(text)
    assert p == parse(H_IMPROVE.read_text(encoding="utf-8"))  # the improve round's dates and folds, unchanged
    assert rescore.rows_of(text) == [(1, NAME, 240)]
    req = rescore.request(NAME, 240, "binance", "BTC/USDT,ETH/USDT,SOL/USDT", p)
    assert tuple(req.pairs) == ("BTC/USDT", "ETH/USDT", "SOL/USDT") and req.params["market"] == "perp"
    assert req.risk_profile is None
    assert (req.use_holdout, req.train_days, req.test_days, req.holdout_days) == (False, 366, 485, 183)
    req.validate()
    r = rounds.round_of(text, [1])
    assert (r.name, r.budget, r.families, r.prior) == ("h-improve", 12, {"B": (1,)}, {"B": 29})
    assert "family B try 30 (29 stated before the round" in rounds.try_line(r, 1, 0)


def test_the_list_dry_runs(capfd):
    from sleeve_fund.research import rescore

    assert rescore.main([str(LIST), "--pair", "BTC/USDT,ETH/USDT,SOL/USDT", "--dry-run"], run=lambda *a, **k: None,
                        journal=lambda: None) == 0
    assert "dry run: 1 checked, 0 run" in capfd.readouterr().out


def test_the_list_carries_no_figures():
    import re

    text = LIST.read_text(encoding="utf-8")
    assert not re.search(r"[-+]\d+(\.\d+)?%|Sharpe [-\d]|\bPASS\b(?! or)", text)
