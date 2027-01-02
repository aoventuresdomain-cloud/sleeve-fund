"""One-shot lists (Advisor 1 Jan 2027): the kept H combination's seal and its 2020-23 history check, each run once,
behind a lock written before anything is read. Refused on the wrong row, a definition that isn't the kept one, a lock
already spent, a history check before the seal, and a list or dispatch that mixes a one-shot with an ordinary run."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from sleeve_fund.research import one_shot, rescore
from sleeve_fund.research.holdout import HoldoutLocks
from sleeve_fund.research.trials import TrialsRegister, legacy_idea_hash
from sleeve_fund.store import Store

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "configs" / "studies"
SEAL = STUDIES / "h-combination-seal-list.md"
HISTORY = STUDIES / "h-combination-history-list.md"
KEPT = STUDIES / "h-combination-list.md"
DEFINITION = ROOT / "configs" / "definitions" / "variants" / "qrhc_trend_pullback_combination.toml"
PAIR = "BTC/USDT,ETH/USDT,SOL/USDT"
SHAS = ["--engine-sha", "6ce4646", "--configs-sha", "30c6886"]
WORKFLOW = ROOT / ".github" / "workflows" / "study.yml"


@pytest.fixture
def store(tmp_path):
    return Store(f"sqlite:///{tmp_path}/t.db")


@pytest.fixture(autouse=True)
def locks(tmp_path, monkeypatch):
    monkeypatch.setattr(one_shot, "LOCKS", tmp_path / "one-shot")
    monkeypatch.setattr(rescore, "REFUSED", tmp_path / "refused")
    return tmp_path / "one-shot"


def _kept(store, name="qrhc_trend_pullback_combination"):
    """The kept try's trials row, as its basket study records it."""
    TrialsRegister(store).record(definition_hash="k" * 16, idea_hash=legacy_idea_hash("rules"), name=f"basket:{name}",
                                 family="rules", settings={}, dataset="binance-basket", stage="in_sample",
                                 source="study", sharpe=1.0, data_start=None, data_end=None)


class Runs:
    def __init__(self, fail: BaseException | None = None):
        self.seen, self.fail = [], fail

    def __call__(self, req, store=None, notes=(), report=None):
        self.seen.append((req, notes))
        self.reports = [*getattr(self, "reports", []), report]
        if self.fail is not None:
            raise self.fail
        return Path(f"qrhc_trend_pullback_combination_sheet{len(self.seen)}.md")


def _main(path, store, run, *extra):
    return rescore.main([str(path), "--pair", PAIR, "--one-shot", *SHAS, *extra], run=run, journal=lambda: store)


def test_the_lists_are_one_shots_of_the_kept_row_on_the_kept_definition_with_their_rules_registered():
    seal, hist = one_shot.of(SEAL.read_text()), one_shot.of(HISTORY.read_text())
    assert (seal.kind, seal.row, seal.after) == ("seal", 1, None)
    assert (hist.kind, hist.row, hist.after) == ("history", 1, SEAL.name)
    assert seal.kept_sha256 == hist.kept_sha256 == one_shot.file_sha256(DEFINITION)
    assert "below 0 or the random-entry percentile is below 90%" in hist.registered
    assert "no re-spec" in hist.registered and "no re-spec" in seal.registered
    assert one_shot.of(KEPT.read_text()) is None  # the kept list itself is an ordinary list
    # the seal reads the kept list's pinned dates, byte for byte
    block = re.compile(r"## Pinned dates.*?(?=\n## )", re.S)
    assert block.search(SEAL.read_text())[0].split("\n", 3)[3] == block.search(KEPT.read_text())[0].split("\n", 3)[3]
    for text in (SEAL.read_text(), HISTORY.read_text()):  # no figures in the reasons (public repo)
        assert not re.search(r"(?<!\w)[+-]\d+(\.\d+)?%|Sharpe \d|percentile of", text)  # fees and bars are settings


def test_the_seal_opens_the_holdout_of_the_kept_row_once_and_records_its_lock_first(store, locks, capfd):
    _kept(store)
    seen_lock = []
    runs = Runs()

    def run(req, store=None, notes=(), report=None):
        seen_lock.append(json.loads((locks / f"{SEAL.stem}.json").read_text()))  # written before anything is read
        return runs(req, store, notes, report)

    assert _main(SEAL, store, run) == 0
    assert ("pre-open check: no holdout lock on BTC, ETH, SOL held by the rules model or V5"
            in capfd.readouterr().out)
    (req, notes), = runs.seen
    assert req.use_holdout is True and tuple(req.pairs) == tuple(PAIR.split(",")) and req.fund_guards is True
    assert seen_lock[0]["status"] == "claimed" and seen_lock[0]["sheet"] is None
    # the rule and the guards are pinned in the lock before it opens (Advisor 2 Jan)
    assert seen_lock[0]["rule"] == {"net_fails_at_or_below": 0.0, "random_fails_below": 90.0,
                                    "random_judged_from_trips": 40, "fee": "the venue's"}
    assert seen_lock[0]["guards"]["fund_guards"] is True and seen_lock[0]["guards"]["risk_profile"] is None
    assert "portfolio profile's guards" in seen_lock[0]["guards"]["holdout_run"]
    assert "passed, thin sample" in seen_lock[0]["registered"] and "at least 40" in seen_lock[0]["registered"]
    assert "no comparison with the kept sheet" in seen_lock[0]["registered"]
    assert callable(runs.reports[0])
    rec = json.loads((locks / f"{SEAL.stem}.json").read_text())
    assert rec["status"] == "done" and rec["sheet"] == "qrhc_trend_pullback_combination_sheet1"
    assert rec["definition_sha256"] == one_shot.file_sha256(DEFINITION)
    assert (rec["engine_sha"], rec["configs_sha"], rec["kind"], rec["row"]) == ("6ce4646", "30c6886", "seal", 1)
    assert rec["dataset"] == "binance-basket-btc-eth-sol-usdt-store-240m" and rec["claimed_at"]
    assert "Seal: the sealed holdout opened once" in notes[0] and "engine (deployed image) 6ce4646" in notes[0]
    assert notes[1].startswith("Registered before the run: ")
    # one shot: a second run is refused, and runs nothing
    assert _main(SEAL, store, runs) == 2
    assert len(runs.seen) == 1 and "REFUSED, this one-shot list already ran" in capfd.readouterr().out


def test_a_seal_that_died_before_any_result_may_run_again_but_not_once_the_holdout_was_claimed(store, locks, capfd):
    _kept(store)
    assert _main(SEAL, store, Runs(RuntimeError("the box went away"))) == 1
    rec = json.loads((locks / f"{SEAL.stem}.json").read_text())
    assert rec["status"] == "failed" and rec["sheet"] is None and rec["failed"] == "RuntimeError"
    again = Runs()
    assert _main(SEAL, store, again) == 0 and len(again.seen) == 1  # died before a result: the one re-run
    rec = json.loads((locks / f"{SEAL.stem}.json").read_text())
    assert rec["status"] == "done" and len(rec["attempts"]) == 2


def test_a_seal_is_refused_once_the_journal_holds_a_holdout_lock_on_its_assets(store, locks, capfd):
    _kept(store)
    HoldoutLocks(store).open(legacy_idea_hash("rules"), "SOLUSDT-PERP", "2026-05-02", "2026-10-31")
    runs = Runs()
    assert _main(SEAL, store, runs) == 2
    assert not runs.seen and not (locks / f"{SEAL.stem}.json").exists()
    assert "REFUSED, the journal already holds a holdout lock on SOLUSDT-PERP" in capfd.readouterr().out


def test_a_seal_is_refused_on_a_v5_holdout_lock_on_its_assets(store, locks, capfd):
    _kept(store)
    (v5,) = rescore.v5_ideas("binance")
    assert v5 != legacy_idea_hash("rules")
    HoldoutLocks(store).open(v5, "ETH", "2025-10-21", "2026-10-20")
    runs = Runs()
    assert _main(SEAL, store, runs) == 2 and not runs.seen
    assert "holdout lock on ETH (V5)" in capfd.readouterr().out


@pytest.mark.parametrize("why, tweak, said", [
    ("the wrong row", lambda t: t.replace("seal of row 1", "seal of row 2"), "runs its row 2 only, not rows 1"),
    ("a hash mismatch", lambda t: re.sub(r"(Kept definition SHA-256:\*\* )[0-9a-f]{64}", r"\g<1>" + "0" * 64, t),
     "is not the kept one"),
    ("a round on the list", lambda t: t.replace("## Pinned dates", "- **Round:** h-improve\n- **Budget per family:** "
                                                "12 tries\n- **Family B:** rows 1\n- **Prior tries, family B:** 29\n\n"
                                                "## Pinned dates"), "names no round"),
    ("no registered rule", lambda t: re.sub(r"- \*\*Registered before the run:\*\*.*\n", "", t),
     "registers its pass and fail rule"),
])
def test_a_seal_is_refused_before_anything_is_written(why, tweak, said, store, locks, tmp_path, capfd):
    _kept(store)
    bad = tmp_path / SEAL.name
    bad.write_text(tweak(SEAL.read_text()))
    runs = Runs()
    assert _main(bad, store, runs) == 2, why
    assert not runs.seen and not locks.exists()
    assert said in capfd.readouterr().out, why


def test_a_seal_is_refused_without_the_kept_try_or_its_commits(store, locks, capfd):
    runs = Runs()
    assert _main(SEAL, store, runs) == 2 and "the kept try is not in the trials register" in capfd.readouterr().out
    _kept(store)
    assert rescore.main([str(SEAL), "--pair", PAIR, "--one-shot"], run=runs, journal=lambda: store) == 2
    assert "pass --engine-sha and --configs-sha" in capfd.readouterr().out
    assert not runs.seen and not locks.exists()


def test_a_one_shot_list_runs_only_as_one_and_the_switch_only_on_one(store, capfd):
    _kept(store)
    runs = Runs()
    assert rescore.main([str(SEAL), "--pair", PAIR], run=runs, journal=lambda: store) == 2
    assert "runs only when dispatched as one" in capfd.readouterr().out
    assert _main(KEPT, store, runs) == 2
    assert "--one-shot is for a one-shot list only" in capfd.readouterr().out
    assert not runs.seen
    # a dry run checks it without a lock or a run
    assert rescore.main([str(SEAL), "--pair", PAIR, "--dry-run"], run=runs, journal=lambda: store) == 0
    assert "one shot: seal of row 1" in capfd.readouterr().out and not runs.seen


def test_the_history_check_runs_after_the_seal_only_never_opens_the_holdout_and_is_a_note_not_a_try(store, locks,
                                                                                                     capfd):
    _kept(store)
    runs = Runs()
    assert _main(HISTORY, store, runs) == 2 and not runs.seen
    assert "h-combination-seal-list.md has not run yet, and it comes first" in capfd.readouterr().out
    assert _main(SEAL, store, runs) == 0
    assert _main(HISTORY, store, runs) == 0
    req, notes = runs.seen[-1]
    assert req.use_holdout is False and req.fund_guards is False
    assert req.pinned.research_end.isoformat() == "2023-12-31" and req.pinned.folds[0].test_start.year == 2021
    assert req.pinned.data_start.isoformat() == "2020-10-21"
    assert "a note on the kept try, not a new try" in notes[0]
    assert "random-entry percentile is below 90%" in notes[1]
    assert _main(HISTORY, store, runs) == 2  # one shot
    rec = json.loads((locks / f"{HISTORY.stem}.json").read_text())
    assert rec["kind"] == "history" and rec["status"] == "done"
    assert rec["guards"] == {"fund_guards": False, "risk_profile": None, "size_scale": None}
    assert rec["rule"]["net_fails_below"] == 0.0 and rec["rule"]["random_fails_below"] == 90.0


def test_the_workflow_still_never_opens_the_holdout_itself_and_passes_the_commits_on_a_one_shot():
    text = WORKFLOW.read_text()
    assert "use-holdout" not in text and "use_holdout" not in text
    assert "--one-shot --engine-sha \\$(sudo cat /opt/sleeve-fund/.deployed_sha) --configs-sha $SHA" in text
    assert 'a one-shot list runs on research configs from main only' in text


def test_no_other_list_opens_the_holdout():
    """The guard's "never" holds for every list but a kept row's seal."""
    seals = [p.name for p in STUDIES.glob("*.md") if (s := one_shot.of(p.read_text())) and s.kind == "seal"]
    assert seals == [SEAL.name]


# ---- The one-shot sections, on a small synthetic basket (test_b38's) -------------------------------------------

@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    import test_b38_basket_study as b38

    from sleeve_fund.research import basket as bk

    register = b38._register(tmp_path_factory.mktemp("one-shot"))
    study = b38._study(None, register=register)
    held = bk.open_holdout(study, b38.HOLDOUT, HoldoutLocks(register.store), capital=b38.CAPITAL, profile=b38.LOOSE,
                           warm_days=40)
    return study, held


def test_the_seals_section_reads_the_holdouts_own_run_and_the_registered_rule(synthetic):
    from sleeve_fund.research import basket as bk

    study, held = synthetic
    text = one_shot.seal_report(one_shot.RULES["seal"])(study, held)
    bars = {n: bk._bar(sp) for n, sp in zip(held.names, held.specs, strict=True)}
    trips = len(bk.test_trades(held.run, bars, [held.period]))
    assert f"- **Net at the venue's fees:** {held.net:+.1%}" in text
    assert f"- **Trips:** {trips};" in text and "**Guard activations:**" in text and "entry intents" in text
    assert "kept" not in text  # no comparison with the kept sheet
    reading = text.split("**Registered rule's reading:** ")[1]
    if held.net <= 0:
        assert reading.startswith("FAIL: the net")
    elif trips < one_shot.SEAL_MIN_TRIPS:
        assert reading.startswith("passed, thin sample")


def test_a_thin_holdout_reads_passed_thin_sample_whatever_its_random_entry(synthetic, monkeypatch):
    study, held = synthetic
    monkeypatch.setattr(held.run, "net", 0.05)
    rule = {**one_shot.RULES["seal"], "random_judged_from_trips": 10**6}
    assert "passed, thin sample" in one_shot.seal_report(rule)(study, held)
    monkeypatch.setattr(held.run, "net", 0.0)
    assert "FAIL: the net at the venue's fees is not above 0" in one_shot.seal_report(rule)(study, held)


def test_the_history_section_gives_its_route_each_assets_coverage_and_each_year_apart(synthetic):
    study, _ = synthetic
    text = one_shot.history_report(one_shot.RULES["history"], "unguarded: fund guards off, risk profile none")(study,
                                                                                                             None)
    assert "- **Route:** unguarded: fund guards off, risk profile none." in text
    for a in study.basket.assets:
        assert f"{a.instrument.id}: decision bars {a.prices.index[0]:%d %b %Y}" in text
    years = sorted({t.year for t in study.base.returns.index})
    assert all(f"- **{y}** (" in text for y in years)
    assert ", a part year" in text  # the synthetic test days start in March
    assert "BTC and ETH only (Without SOL re-run)" in text and "SOL's share" in text
    assert "**Registered rule's reading:** " in text
