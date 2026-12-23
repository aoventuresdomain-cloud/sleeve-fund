"""A perp backtest under a risk profile drops its simulated account's old states once an hour of simulated time
(LongFlatStrategy.purge_account_events). Each stop re-price adds one, and each read of the account copied them all, so
a multi-year run slowed with its own length: the 2x V5 reference (risk profile aggressive) never finished in 6 hours.
Only the latest state is ever read, so nothing else changes. Figures are synthetic."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sleeve_fund.research import runner
from sleeve_fund.research.runner import run_backtest
from sleeve_fund.strategies.base import LongFlatStrategy
from sleeve_fund.strategies.definitions import load_definition_file, to_params


def _minutes(days: int) -> pd.DataFrame:
    rng = np.random.default_rng(5)  # a walk whose stop is re-priced often in a month
    n = days * 1440
    drift = np.repeat(rng.normal(0, 4e-4, n // 4000 + 1), 4000)[:n]
    c = 40000 * np.exp(np.cumsum(rng.normal(0, 8e-4, n) + drift))
    m = pd.DataFrame({"open": np.r_[c[0], c[:-1]], "close": c},
                     index=pd.date_range("2024-01-01 00:01", periods=n, freq="1min", tz="UTC"))
    m["high"] = m[["open", "close"]].max(axis=1) * (1 + 2e-4)
    m["low"] = m[["open", "close"]].min(axis=1) * (1 - 2e-4)
    m["volume"] = 1e9
    return m


def _v5_fast() -> dict:
    """V5 with short periods and its ADX gate open, so a few weeks of minutes trade (as test_qr01b_v5_definition)."""
    from pathlib import Path

    d = load_definition_file(Path(__file__).resolve().parents[1] / "configs" / "definitions" / "variants"
                             / "qr01b_trend_multispeed_lo_v5_adx.toml")
    for k, p in {"f1": 2, "s1": 4, "f2": 3, "s2": 6, "f3": 4, "s3": 8}.items():
        d["blocks"][k]["period"] = p
    d["blocks"]["adx"]["period"] = d["blocks"]["atr"]["period"] = 2
    d["long"]["entry"]["all"][3]["right"] = 100
    return d


def _counted(real, name, calls):
    def call(self, *a, **k):
        calls[name] += 1
        return real(self, *a, **k)

    return call


@pytest.fixture(scope="module")
def runs(instrument):
    m = _minutes(30)
    h = m.resample("240min", label="right", closed="right").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    params = {**to_params(_v5_fast()), "market": "perp", "max_leverage": 2}
    out = {}
    for purge in (True, False):
        seen, calls = [], {"modify_order": 0, "submit_order": 0, "cancel_order": 0}
        with pytest.MonkeyPatch.context() as mp:
            if not purge:  # as before: every state the account has had is kept
                mp.setattr(LongFlatStrategy, "purge_account_events", property(lambda s: False, lambda s, v: None))
            account = LongFlatStrategy._account

            def read(self, _a=account, _s=seen):
                a = _a(self)
                _s.append(len(a.events))
                return a

            mp.setattr(LongFlatStrategy, "_account", read)
            for name in calls:
                mp.setattr(LongFlatStrategy, name, _counted(getattr(LongFlatStrategy, name), name, calls))
            res = run_backtest("rules", h, instrument, params=params, bar_minutes=240, exec_prices=m, exec_minutes=1,
                               risk_profile="aggressive", half_spread=0)
        out[purge] = res, calls, max(seen)
    return out


def test_dropping_the_accounts_old_states_changes_no_result(runs):
    (on, on_calls, _), (off, off_calls, _) = runs[True], runs[False]
    assert not on.handler_errors and not off.handler_errors
    assert on_calls == off_calls and on_calls["modify_order"] > 1000  # the stop is re-priced often: the case that grew
    assert len(on.fills) == len(off.fills) > 2
    pd.testing.assert_frame_equal(on.fills.drop(columns=["init_id"]), off.fills.drop(columns=["init_id"]))
    pd.testing.assert_series_equal(on.equity, off.equity)
    pd.testing.assert_series_equal(on.exposure, off.exposure)
    assert on.decisions == off.decisions and on.risk_events == off.risk_events and on.funding == off.funding


def test_the_account_read_no_longer_grows_with_the_run(runs):
    assert runs[False][2] > 1000  # before: every re-price kept
    assert runs[True][2] < 100  # after: about an hour of states at most


def test_a_run_with_a_spot_leg_keeps_the_accounts_history(instrument):
    """A spot leg's equity is marked from its account's history (runner._mark_to_market), so it is never dropped."""
    m = _minutes(3)
    h = m.resample("240min", label="right", closed="right").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    flags = []
    feed = runner.feed_legs

    def watch(engine, legs):
        feed(engine, legs)
        flags.extend(leg.strategy.purge_account_events for leg in legs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(runner, "feed_legs", watch)
        run_backtest("rules", h, instrument, params=to_params(_v5_fast()), bar_minutes=240, exec_prices=m,
                     exec_minutes=1, half_spread=0)
    assert flags == [False]


@pytest.mark.parametrize("perps, purged", [((True, True), True), ((True, False), False), ((False, True), False),
                                           ((False, False), False)])
def test_only_a_run_whose_legs_are_all_perps_drops_the_history(perps, purged):
    """HoQA on #378: a perp leg beside a spot leg (a two-leg Strategy) keeps every account's history, since the spot
    leg's result is marked from its own."""
    from types import SimpleNamespace

    engine = SimpleNamespace(run=lambda **k: None, clear_data=lambda: None, end=lambda: None)
    legs = [SimpleNamespace(plan=SimpleNamespace(perp=p), strategy=SimpleNamespace(purge_account_events=False),
                            feed=pd.DataFrame(index=pd.DatetimeIndex([], tz="UTC"))) for p in perps]
    runner.feed_legs(engine, legs)
    assert [leg.strategy.purge_account_events for leg in legs] == [purged] * len(perps)
