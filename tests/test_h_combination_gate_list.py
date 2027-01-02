"""The engine gate before the seal (Advisor 2 Jan 2027): the kept H combination re-run once at #381's merge commit on
the kept list's settings and pinned dates, unguarded at full size, recorded as no try, the holdout sealed, and asked
for exactly as the kept row was but for the size scale that marks it a confirming run."""

from __future__ import annotations

import re
from pathlib import Path

from sleeve_fund.research import one_shot, rescore, rounds
from sleeve_fund.research.pinned import parse

ROOT = Path(__file__).resolve().parents[1]
LIST = ROOT / "configs" / "studies" / "h-combination-gate-list.md"
KEPT = ROOT / "configs" / "studies" / "h-combination-list.md"
PAIRS = "BTC/USDT,ETH/USDT,SOL/USDT"
NAME = "qrhc_trend_pullback_combination"


def test_it_is_the_kept_request_at_full_size_never_a_try_on_the_kept_dates():
    text, kept = LIST.read_text(), KEPT.read_text()
    assert rescore.rows_of(text) == rescore.rows_of(kept) == [(1, NAME, 240)]
    assert parse(text) == parse(kept)
    confirming = rescore.confirming_of(text)
    assert confirming == {"fund_guards": False, "size_scale": 1.0}  # a size scale: basket_run records no try
    assert rounds.round_of(text, [1]) is None and rescore.risk_of(text) == {} and one_shot.of(text) is None
    req = rescore.request(NAME, 240, "binance", PAIRS, parse(text), confirming=confirming)
    counted = rescore.request(NAME, 240, "binance", PAIRS, parse(kept), confirming=rescore.confirming_of(kept))
    assert (req.use_holdout, req.fund_guards, req.size_scale, counted.size_scale) == (False, False, 1.0, None)
    assert req.params == counted.params and req.pairs == counted.pairs and req.pinned == counted.pinned
    req.validate()
    assert not re.search(r"(?<!\w)[+-]\d+(\.\d+)?%", text)  # no figures


def test_the_list_dry_runs_as_not_new_tries(capfd):
    assert rescore.main([str(LIST), "--pair", PAIRS, "--dry-run"], run=lambda *a, **k: None,
                        journal=lambda: None) == 0
    out = capfd.readouterr().out
    assert "not new tries: fund guards OFF (research only), size scale 1" in out and "dry run: 1 checked, 0 run" in out
