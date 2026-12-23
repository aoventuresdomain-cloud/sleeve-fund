"""A sleeve file can seed a committed rule-builder definition by its key, pinned by its content hash, and a multi-asset
Strategy (its assets and universe date), stopped for the PM to start (HoE, 22 Dec: V5's paper start goes through the
seed). Figures are synthetic."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from sleeve_fund.paper.config import definition_params, load_sleeve
from sleeve_fund.store import Store
from sleeve_fund.strategies.definitions import (
    definition_hash,
    load_definition_file,
    to_params,
)
from sleeve_fund.supervisor import seed

KEY = "variants/qr01b_trend_multispeed_lo_v5_adx"
DEFN = load_definition_file(f"configs/definitions/{KEY}.toml")
HASH = definition_hash(DEFN)


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("SLEEVE_LOCK_DIR", str(tmp_path / "locks"))
    return Store(f"sqlite:///{tmp_path}/seed.db")


def _fund(store):
    at = datetime.now(UTC) - timedelta(minutes=5)
    store.settle_flow(store.fund_flow("deposit", 100_000, actor="pm", reason="test", rebase=True, now=at), at)


def _file(tmp_path, *, key=KEY, pinned=HASH, assets='["BTC/USDT", "ETH/USDT"]', extra="",
          size="own_capital = 1234.0"):
    path = tmp_path / "v.toml"
    path.write_text(f"""
[sleeve]
name = "v-test"
definition = "{key}"
definition_hash = "{pinned}"
instrument = "BTC/USDT"
{f"assets = {assets}" if assets else ""}
universe_date = "2026-10-30"
venue = "binance"
bar_spec = "4-HOUR-LAST-INTERNAL"
starting_balance = 0
risk_profile = "aggressive"
start = false

[params]
market = "perp"
{size}
{extra}
""")
    return str(path)


def test_a_definition_by_key_loads_as_the_form_copies_it_in(tmp_path):
    cfg = load_sleeve(_file(tmp_path))
    assert cfg.strategy == "rules" and cfg.instrument == "BTC/USDT" and cfg.bar_spec == "4-HOUR-LAST-INTERNAL"
    assert cfg.params == {**to_params(DEFN, "binance"), "market": "perp", "own_capital": 1234.0}
    assert "allow_short" not in cfg.params  # long only: no short side
    assert definition_params(KEY, HASH, "binance")["definition_hash"] == cfg.params["definition_hash"]


@pytest.mark.parametrize("key, pinned, words", [
    (KEY, "0" * 16, "not the pinned"),
    ("variants/no_such_definition", HASH, "no committed definition"),
    ("../../sleeve_fund/x", HASH, "no committed definition"),
])
def test_a_definition_that_moved_or_isnt_committed_is_refused(tmp_path, key, pinned, words):
    with pytest.raises(ValueError, match=words):
        load_sleeve(_file(tmp_path, key=key, pinned=pinned))


def test_params_never_change_the_definitions_own_settings(tmp_path):
    with pytest.raises(ValueError, match="can't change the definition's own settings: definition_hash"):
        load_sleeve(_file(tmp_path, extra='definition_hash = "x"'))


def test_a_multi_asset_definition_seeds_stopped_with_its_legs_and_size(tmp_path, store):
    _fund(store)
    assert seed(store, [_file(tmp_path)]) == ["v-test"]
    assert seed(store, [_file(tmp_path)]) == []  # never twice
    rows = {s.name: s for s in store.sleeves()}
    assert sorted(rows) == ["v-test", "v-test~ETH"]
    assert rows["v-test"].instrument == "BTC/USDT" and rows["v-test~ETH"].instrument == "ETH/USDT"
    for s in rows.values():
        assert s.desired_state == "stopped" and s.strategy == "rules" and s.bar_spec == "4-HOUR-LAST-INTERNAL"
        assert s.params["own_capital"] == 1234.0 and s.params["market"] == "perp"
        assert s.params["definition_hash"] == to_params(DEFN, "binance")["definition_hash"]
        assert s.params["assets"] == ["BTC/USDT", "ETH/USDT"] and float(s.starting_balance) == 0


@pytest.mark.parametrize("assets, size", [('["BTC/USDT", "ETH/USDT"]', "own_capital = 1234.0"),
                                         ("", "own_capital_share = 0.1")])
def test_before_the_fund_holds_the_cash_it_waits_with_a_warning_and_is_seeded_later(tmp_path, store, assets, size):
    """A wait, not a fault: a warning, never an error event (the stack check fails on any error, #376 CI)."""
    assert seed(store, [_file(tmp_path, assets=assets, size=size)]) == []
    assert all(s.name != "v-test" for s in store.sleeves())
    assert [(e["level"], e["kind"]) for e in store.events("v-test")] == [("warning", "seed_waiting")]
    assert "fund holds the cash" in store.events("v-test")[0]["message"]
    _fund(store)
    assert seed(store, [_file(tmp_path, assets=assets, size=size)]) == ["v-test"]


@pytest.mark.parametrize("bad, words", [
    ({"pinned": "0" * 16}, "not the pinned"),  # a definition edited past its pin
    ({"key": "variants/no_such_definition"}, "no committed definition"),  # moved or never committed
    ({"key": "../../sleeve_fund/x"}, "no committed definition"),
    ({"extra": 'definition_hash = "x"'}, "can't change the definition's own settings"),
    ({"assets": '["ETH/USDT", "BTC/USDT"]'}, "assets start with the instrument"),
    ({"extra": "[fees]\nmaker = 0"}, "fees come from the venue profile"),
])
def test_a_file_that_wont_seed_is_skipped_with_the_reason_and_the_next_still_seeds(tmp_path, store, bad, words):
    """CR M1 / HoQA on #376: seed runs before the supervisor on every deploy, so every refusal is an event and the loop
    goes on: seed never raises, and the supervisor always comes up."""
    _fund(store)
    (tmp_path / "bad").mkdir()
    (tmp_path / "ok").mkdir()
    worse = Path(_file(tmp_path / "bad", **bad))
    worse.write_text(worse.read_text().replace('name = "v-test"', 'name = "v-bad"'))
    worse = str(worse)
    assert seed(store, [worse, _file(tmp_path / "ok")]) == ["v-test"]
    assert all(s.name not in ("v-bad", "v-bad~ETH") for s in store.sleeves())
    refused = [e for e in store.events(None, limit=500) + store.events("v-bad") if e["kind"] == "seed_refused"]
    assert any(words in e["message"] for e in refused), refused
    assert seed(store, [worse]) == []  # and again on the next deploy, still without raising


def test_a_seeded_strategy_whose_definition_drifted_is_left_as_it_is(tmp_path, store):
    """Seeded once; its definition then moves past the file's pin: later seeds skip the file with the reason and leave
    the Strategy (its params, size and state) untouched."""
    _fund(store)
    path = _file(tmp_path)
    assert seed(store, [path]) == ["v-test"]
    before = {s.name: (s.params, s.desired_state) for s in store.sleeves()}
    Path(path).write_text(Path(path).read_text().replace(HASH, "0" * 16))
    assert seed(store, [path]) == []
    assert {s.name: (s.params, s.desired_state) for s in store.sleeves()} == before
    assert any(e["kind"] == "seed_refused" and "not the pinned" in e["message"] for e in store.events(None, limit=500))


V5 = "configs/sleeves/v5_lo_adx_paper.toml"


def test_v5s_paper_file_seeds_stopped_on_btc_and_eth_sized_from_its_share(store, monkeypatch):
    """HoE 22 Dec: V5 through the seed path: its committed definition, one Strategy on BTC and ETH perpetuals (no SOL),
    4-hour bars from minutes, each leg at 0.173 of the fund, stopped, with no capital of its own."""
    from decimal import Decimal

    from sleeve_fund import supervisor

    cfg = load_sleeve(V5)
    assert cfg.params["definition_hash"] == to_params(DEFN, "binance")["definition_hash"]
    assert cfg.params["own_capital_share"] == 0.173 and "own_capital" not in cfg.params
    _fund(store)
    monkeypatch.setattr(supervisor, "fund_equity", lambda st: Decimal(20000))
    assert seed(store, [V5]) == ["v5-lo-adx-paper"]
    rows = {s.name: s for s in store.sleeves()}
    assert sorted(rows) == ["v5-lo-adx-paper", "v5-lo-adx-paper~ETH"]
    assert [rows[n].instrument for n in sorted(rows)] == ["BTC/USDT", "ETH/USDT"]
    for s in rows.values():
        assert (s.desired_state, s.strategy, s.bar_spec) == ("stopped", "rules", "4-HOUR-LAST-INTERNAL")
        assert s.params["market"] == "perp" and not s.params.get("allow_short")
        assert s.params["own_capital"] == 3460.0 and float(s.starting_balance) == 0
        assert "SOL/USDT" not in s.params["assets"]


def test_v5_is_margined_at_2x_for_1x_exposure():
    """CR M2 on #376 (PM 22 Dec): the aggressive profile capped at 2x: margin and liquidation at 2x, a position at most
    1x equity."""
    from sleeve_fund.risk import leverage_cap, position_cap, profile

    cfg = load_sleeve(V5)
    p = profile(cfg.risk_profile)
    assert cfg.risk_profile == "aggressive"
    assert leverage_cap(p, cfg.params) == 2.0 and position_cap(p, cfg.params) == 1.0



@pytest.mark.parametrize("where", ["check_perp_sizing", "create_sleeve", "create_legs"])
def test_a_refusal_at_any_step_is_skipped_and_the_supervisor_still_comes_up(tmp_path, store, monkeypatch, capfd, where):
    """HoE 22 Dec: the market check and the store's own refusals are recorded and skipped like a bad file, and
    `supervisor seed` returns normally with the others seeded, so `&& supervisor run` (docker-compose) still starts."""
    from sleeve_fund import supervisor

    _fund(store)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    bad = Path(_file(tmp_path / "a", assets="" if where == "create_sleeve" else '["BTC/USDT", "ETH/USDT"]'))
    bad.write_text(bad.read_text().replace('name = "v-test"', 'name = "v-bad"'))
    good = _file(tmp_path / "b")

    def refusing(real, is_bad):
        def call(*a, **k):
            if is_bad(a, k):
                raise RuntimeError(f"{where} refused: own_capital 98765.4")
            return real(*a, **k)
        return call

    if where == "check_perp_sizing":
        seen: list = []
        monkeypatch.setattr(supervisor, "check_perp_sizing", refusing(
            supervisor.check_perp_sizing, lambda a, k: seen.append(1) or len(seen) == 1))
    else:
        monkeypatch.setattr(store, where, refusing(getattr(store, where), lambda a, k: k.get("name") == "v-bad"))
    monkeypatch.setattr(supervisor, "Store", lambda **k: store)

    assert not supervisor.main(["seed", str(bad), str(good)])
    out = capfd.readouterr()
    assert "v-test" in out.out
    assert "98765" not in out.out + out.err
    names = {s.name for s in store.sleeves()}
    assert "v-test" in names
    assert not any(n.startswith("v-bad") for n in names)
    refused = [e["message"] for e in store.events("v-bad") if e["kind"] == "seed_refused"]
    assert refused and all("RuntimeError" in m and "98765" not in m for m in refused)  # CR 22 Dec: no row values


def test_a_plain_refusal_keeps_its_reason(tmp_path, store, monkeypatch):
    from sleeve_fund import supervisor

    _fund(store)

    def refuse(*a, **k):
        raise ValueError("isolated margin needs a stop")

    monkeypatch.setattr(supervisor, "check_perp_sizing", refuse)
    assert seed(store, [_file(tmp_path)]) == []
    assert any("isolated margin needs a stop" in e["message"] for e in store.events("v-test") if e["kind"] == "seed_refused")
