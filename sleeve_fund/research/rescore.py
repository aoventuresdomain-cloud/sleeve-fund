"""Re-score a list of research definitions on the server (the study workflow, .github/workflows/study.yml).

    python -m sleeve_fund.research.rescore configs/studies/qr-rescore-list.md [--rows 1-8] [--dry-run]

Each row of the list's studies table (| # | definition | idea family | decision candle |) runs one G1 study of the
`rules` model with params = to_params(definition) plus market "perp" (allow_short on a definition with a short
side; an optional fifth | market | column of perp or spot-lowfee sets the study's market instead), on the venue's
stored history, as the Research page runs a rule-builder Strategy's. Rows with first_touch
get the 1-minute loader through the store study. The holdout stays locked: --use-holdout is never passed, and a
request that asks for it is refused. The one exception is a one-shot seal list (research/one_shot.py, Advisor 1 Jan
2027): its kept row opens the sealed holdout once, dispatched with --one-shot, behind a lock written before anything is
read. Each study writes only research records: its trials register row (the
journal), its idea counter line and its tear sheet. No Strategy, order, fill or fund row is ever written.

The job log is public, so this prints counts and per-row ran/failed with the error's class only: never a figure,
a verdict or a tear sheet. A row that ran prints its sheet's file stem (name, dataset and time: no result), so the
sheet export (.github/workflows/sheet-export.yml) can be run on it. A row that failed prints the stem of a note
holding its message and traceback (refused/ beside the sheets), which the same export reads. The results are read on
the Research page.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from sleeve_fund.research import rounds
from sleeve_fund.research.pinned import parse as parse_pinned
from sleeve_fund.venues import RESEARCH_VENUE

ROOT = Path(__file__).resolve().parents[2]
DEFINITIONS = ROOT / "configs" / "definitions"
CANDLES = {"15m": 15, "1h": 60, "4h": 240, "1d": 1440}
# R-29: on a study whose configs came from main, until R-25 counts tries by idea family (docs/research-definitions.md)
TRIES_BY_HAND = "Tries counted by hand until R-25."
# Where a failed row's note goes; None is refused/ beside the tear sheets (tests point it elsewhere)
REFUSED: Path | None = None
ROW = re.compile(r"^\|\s*(\d+)\s*\|\s*([a-z0-9_]+)\s*\|[^|]*\|\s*(\w+)\s*\|(?:\s*([a-z-]*)\s*\|)?\s*$")
# The list's common settings (research/quant-researcher/qr-rescore-list.md, 20 Oct): walk-forward 730/365, the
# holdout's 365 days locked, risk profile none (1x, uncapped, unguarded). A list's pinned dates set its own (fold_days):
# the next round's (PM 30 Oct, "seal May to Oct 2026") is 366/485 with a 183-day holdout.
TRAIN_DAYS, TEST_DAYS, HOLDOUT_DAYS = 730, 365, 365


def fold_days(pinned) -> tuple[int, int, int]:
    """(train, test, holdout) days as the list pins them: fold 1's train start to test start, its test start to test
    end (both included), and the holdout's days. The study then checks every fold against the pinned ones."""
    f = pinned.folds[0]
    return (f.test_start - f.train_start).days, (f.test_end - f.test_start).days + 1, pinned.holdout_days
# R-11/R-12 (Advisor SCORE-WINDOW, 21 Oct): a list whose common settings say "Scoring window: continuous" scores each
# pinned row continuously after its warm-up; without the line it keeps the walk-forward. This round only, the rows
# scored on the old window before (QR-B1, QR-B2, QR-B3) also show that window's verdict and pass only if both pass.
CONTINUOUS_LINE = re.compile(r"^-\s*\*\*Scoring window:\*\*\s*continuous\b", re.M | re.I)
# Advisor 27 Oct (fast lane): an asset list's two runs. "Fund guards: off" runs the basket with every fund limit off
# (its edge verdict, counted once); "Size scale: 0.55" sizes every leg at that share of its size (never a try).
FUND_GUARDS_LINE = re.compile(r"^-\s*\*\*Fund guards:\*\*\s*(on|off)\b", re.M | re.I)
SIZE_SCALE_LINE = re.compile(r"^-\s*\*\*Size scale:\*\*\s*(\d*\.?\d+)\s*$", re.M | re.I)
# HoE 16 Nov (V5's paper benchmark): "Risk profile: aggressive" runs every leg under that profile's caps, as paper does,
# and "Leverage cap: 2x" lowers its leverage cap as a Strategy's own max_leverage does (B-35 a); never a try. A list
# without them runs as before: no risk profile (1x, uncapped and unguarded).
RISK_PROFILE_LINE = re.compile(r"^-\s*\*\*Risk profile:\*\*\s*([a-z]+)\s*$", re.M | re.I)
LEVERAGE_CAP_LINE = re.compile(r"^-\s*\*\*Leverage cap:\*\*\s*(\d*\.?\d+)\s*x?\s*$", re.M | re.I)
PAIRS = r"[A-Z0-9]{1,16}/[A-Z0-9]{1,16}(,[A-Z0-9]{1,16}/[A-Z0-9]{1,16}){0,3}"  # one instrument, or a list of up to 4
OLD_WINDOW_TOO = frozenset({
    "qr01_trend_ema_long", "qr01_trend_ema_short", "qr01b_trend_multispeed_long", "qr01b_trend_multispeed_short",
    "qr01c_trend_donchian_long", "qr01c_trend_donchian_short"})


def rows_of(text: str) -> list[tuple[int, str, int]]:
    """(row number, definition name, decision minutes) for each row of the list's studies table."""
    out = []
    for line in text.splitlines():
        m = ROW.match(line.strip())
        if m is None:
            continue
        n, name, candle = int(m[1]), m[2], m[3]
        if candle not in CANDLES:
            raise ValueError(f"row {n}: decision candle {candle!r} is not one of {', '.join(CANDLES)}")
        out.append((n, name, CANDLES[candle]))
    if not out:
        raise ValueError("the list has no studies table rows")
    if len({n for n, _, _ in out}) != len(out):
        raise ValueError("the list numbers a row twice")
    return out


def markets_of(text: str) -> dict[int, str]:
    """RESEARCH-SPOT-FEES: row number -> the study's market, for rows whose optional fifth column (| market |) names
    one; a row without it, or with it blank, runs as before (perp). Only perp or spot-lowfee."""
    from sleeve_fund.research.run import StudyRequest, study_market

    out = {}
    for line in text.splitlines():
        m = ROW.match(line.strip())
        if m is None or not m[4]:
            continue
        study_market(StudyRequest(strategy="rules", pair="BTC/USDT", market=m[4]))  # refuses anything else
        out[int(m[1])] = m[4]
    return out


def pick(rows: list, spec: str | None) -> list:
    """The rows named by '1-8', '9-16', '3' or '1,4,7'; all of them for None or ''."""
    if not spec:
        return rows
    if not re.fullmatch(r"\d+(-\d+)?(,\d+(-\d+)?)*", spec):
        raise ValueError("rows must look like 1-8 or 1,4,7")
    want: set[int] = set()
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        want.update(range(int(lo), int(hi or lo) + 1))
    chosen = [r for r in rows if r[0] in want]
    if missing := sorted(want - {r[0] for r in chosen}):
        raise ValueError(f"no such rows in the list: {', '.join(map(str, missing))}")
    return chosen


def confirming_of(text: str) -> dict:
    """The list's confirming-run settings (Advisor 27 Oct) as StudyRequest fields: {} when it names neither."""
    out = {}
    if (m := FUND_GUARDS_LINE.search(text)) is not None:
        out["fund_guards"] = m[1].lower() == "on"
    if (m := SIZE_SCALE_LINE.search(text)) is not None:
        out["size_scale"] = float(m[1])
    return out


def risk_of(text: str) -> dict:
    """The list's risk settings (HoE 16 Nov): {"risk_profile": name} and {"max_leverage": x} when it names them, {}
    when it names neither (the list runs as before, risk profile none). A leverage cap only lowers a named profile's
    cap, so one without a profile, or above the profile's own, is refused rather than read as something else."""
    from sleeve_fund import risk

    out: dict = {}
    if (m := RISK_PROFILE_LINE.search(text)) is not None:
        out["risk_profile"] = risk.profile(m[1].lower()).name  # raises on an unknown name
    elif re.search(r"^-\s*\*\*Risk profile:\*\*", text, re.M | re.I):
        raise ValueError("the list's risk profile line names no profile")
    if (m := LEVERAGE_CAP_LINE.search(text)) is not None:
        cap = float(m[1])
        risk.check_own_leverage(cap)
        if "risk_profile" not in out:
            raise ValueError("a leverage cap lowers a risk profile's cap: the list names no risk profile")
        if cap > risk.profile(out["risk_profile"]).max_leverage:
            raise ValueError(f"a leverage cap of {cap:g}x is above the {out['risk_profile']} profile's own")
        out[risk.OWN_LEVERAGE] = cap
    elif re.search(r"^-\s*\*\*Leverage cap:\*\*", text, re.M | re.I):
        raise ValueError("the list's leverage cap line isn't a number of times, like 2x")
    return out


def definition_file(name: str) -> Path:
    """The row's definition file: a pre-registered variant's (v1 to v4, v3_adx), else configs/definitions/NAME.toml."""
    from sleeve_fund.research.variants import PREREGISTERED, definition_path

    variant = PREREGISTERED.get(name.upper())
    path = definition_path(variant["definition"]) if variant else DEFINITIONS / f"{name}.toml"
    if not path.is_file():
        raise ValueError(f"no definition file {path.name}")
    return path


def one_shot_request(shot, text: str, rows: list, reqs: list, rnd) -> list:
    """A one-shot list's requests, checked before anything runs: its one kept row, the definition byte for byte as
    kept, no round (a seal or a history check is never a new try), and for a seal the holdout opened."""
    from dataclasses import replace

    from sleeve_fund.research import one_shot

    if rnd is not None:
        raise ValueError("a one-shot list names no round: a seal or a history check is never a new try")
    if [n for n, _, _ in rows] != [shot.row]:
        raise ValueError(f"refused: a one-shot list runs its row {shot.row} only, not rows "
                         f"{', '.join(str(n) for n, _, _ in rows)}")
    (n, name, req), = reqs
    got = one_shot.file_sha256(definition_file(name))
    if got != shot.kept_sha256:
        raise ValueError(f"refused: row {n}'s definition file is not the kept one (SHA-256 {got[:12]}, kept "
                         f"{shot.kept_sha256[:12]})")
    if req.pairs is None:
        raise ValueError("a one-shot list runs an asset list (a basket)")
    return [(n, name, replace(req, use_holdout=shot.kind == "seal"))]


def request(name: str, minutes: int, venue: str, pair: str, pinned=None, continuous: bool = False,
            market: str | None = None, confirming: dict | None = None, risk: dict | None = None):
    """The store study one row runs: rules, its definition's params, perp (or the row's market), the locked holdout,
    on the list's pinned dates (B-37), scored continuously after a warm-up when the list says so (R-11). pair: one
    instrument, or several joined by commas (STUDY-ASSET-LIST), run as one basket. risk: risk_of's settings, the
    profile on the request and its leverage cap in the params as a Strategy's own; None or {}: no risk profile."""
    from sleeve_fund.research.run import StudyRequest
    from sleeve_fund.strategies.definitions import load_definition_file, to_params

    from sleeve_fund.research.variants import PREREGISTERED, definition_path

    variant = PREREGISTERED.get(name.upper())  # a pre-registered variant's row names it: v1 to v4, v3_adx
    path = definition_file(name)
    defn = load_definition_file(path)
    params = {**to_params(defn, venue.upper()), "market": "perp", **(variant["params"] if variant else {})}
    if "short" in defn:
        params["allow_short"] = True
    risk = dict(risk or {})
    profile = risk.pop("risk_profile", None)
    params.update(risk)  # the leverage cap, as a Strategy's own max_leverage
    pairs = pair.split(",") if "," in pair else None
    if profile is not None and pairs is None:  # a single study's runs are counted tries; the benchmark is a basket's
        raise ValueError("a risk profile and leverage cap are an asset list's settings only")
    parent = (load_definition_file(definition_path(variant["parent"]))
              if continuous and variant and variant.get("placebo") else None)  # R-24
    train, test, holdout = fold_days(pinned) if pinned is not None else (TRAIN_DAYS, TEST_DAYS, HOLDOUT_DAYS)
    return StudyRequest(strategy="rules", pair=pairs[0] if pairs else pair, pairs=pairs, venue=venue, minutes=minutes,
                        risk_profile=profile, train_days=train, test_days=test, holdout_days=holdout, use_holdout=False,
                        params=params, label=name, pinned=pinned, placebo_parent=parent, market=market,
                        **(confirming or {}),
                        **({"score_window": "continuous", "old_window_too": name in OLD_WINDOW_TOO and not pairs}
                           if continuous else {}))


def _minute_check(req, history=None) -> str:
    """For the dry run: whether a row would trade on 1-minute bars over its pinned window, read from the stored history
    without running anything (PM 23 Oct: prove it on the real store first). Dates and bar lengths only (public log)."""
    if req.minutes <= 1 or "," in req.pair:
        return ""
    from dataclasses import replace

    from sleeve_fund.history import HistoryStore
    from sleeve_fund.research.run import execution_bars
    from sleeve_fund.venues import venue as venue_profile

    profile = venue_profile(req.venue)
    history = history or HistoryStore()
    out, each = [], req.pairs is not None and req.minutes != 1440
    for pair in req.pairs if each else (req.pair,):  # a 4-hour asset list: each asset's, as its basket reads them
        label = f" {pair}" if each else ""
        try:
            prices = history.read(profile.name, pair, req.minutes)
            _, oos_exec, oos_step = execution_bars(replace(req, pair=pair, pairs=None), prices, profile, history)
        except (KeyError, ValueError) as exc:
            return f"; execution bars{label}: REFUSED ({exc})"
        if oos_exec is None or not len(oos_exec):
            out.append(f"; execution bars{label}: none")
            continue
        out.append(f"; execution bars{label}: {oos_step}-minute, {oos_exec.index[0]:%d %b %Y} to "
                   f"{oos_exec.index[-1]:%d %b %Y}, {len(oos_exec):,} bars")
    return "".join(out)


def refusal_note(n: int, name: str, args, exc: BaseException, out_dir: Path | None = None) -> str | None:
    """A failed row's message and traceback, kept on the server beside the tear sheets (in refused/), never in the
    public log: the log prints the note's stem only, and the sheet export reads it like a sheet, encrypted. None when
    it can't be written (the row has failed already; the note is a help, never a second failure)."""
    import traceback
    from datetime import datetime, timezone

    try:
        out_dir = out_dir or REFUSED
        if out_dir is None:
            from sleeve_fund.research.run import TEARSHEETS
            out_dir = TEARSHEETS / "refused"
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = f"refused-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-row{n}"
        trace = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        (out_dir / f"{stem}.md").write_text(
            f"# Row {n} {name} failed\n\n- **List:** {Path(args.list).name}\n- **Venue:** {args.venue}\n"
            f"- **Pair:** {args.pair}\n- **Error:** {type(exc).__name__}: {exc}\n\n```\n{trace}```\n",
            encoding="utf-8")
        return stem
    except Exception:  # noqa: BLE001
        return None


def main(argv: list[str] | None = None, run=None, journal=None, history=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sleeve_fund.research.rescore")
    ap.add_argument("list", help="the study list (markdown with a studies table)")
    ap.add_argument("--rows", default="", help="which rows, e.g. 1-8; all by default")
    ap.add_argument("--venue", default=RESEARCH_VENUE.lower(), help="the venue profile whose stored history is read")
    ap.add_argument("--pair", default="BTC/USDT",
                    help="the instrument, or a list run as one basket: BTC/USDT,ETH/USDT,SOL/USDT,XRP/USDT")
    ap.add_argument("--dry-run", action="store_true", help="check every row's definition and settings, run nothing")
    ap.add_argument("--count-signals", action="store_true",
                    help="a dry run that also counts each row's entries per asset over the train window only "
                         "(no try, nothing written), for the expected-trades and one-asset pre-checks")
    ap.add_argument("--tries-by-hand", action="store_true", help=f"say on each sheet: {TRIES_BY_HAND}")
    ap.add_argument("--one-shot", action="store_true",
                    help="run a one-shot list (a seal or a history check), once, behind its lock")
    ap.add_argument("--engine-sha", default="", help="with --one-shot: the deployed image's commit, for the lock")
    ap.add_argument("--configs-sha", default="", help="with --one-shot: the research configs' commit, for the lock")
    args = ap.parse_args(argv)
    if not re.fullmatch(r"[a-z]{1,32}", args.venue) or not re.fullmatch(PAIRS, args.pair):
        print("refused: venue must be lower-case letters, pair like BTC/USDT or BTC/USDT,ETH/USDT")
        return 2
    try:
        text = Path(args.list).read_text(encoding="utf-8")
        pinned = parse_pinned(text)  # B-37: a list that pins no dates is refused before anything runs
        listed = rows_of(text)
        rnd = rounds.round_of(text, [n for n, _, _ in listed])  # M1 items 4-6: None for a list that names no round
        rows = pick(listed, args.rows)
        continuous = CONTINUOUS_LINE.search(text) is not None
        market = markets_of(text)
        confirming = confirming_of(text)
        risk = risk_of(text)
        reqs = [(n, name, request(name, minutes, args.venue, args.pair, pinned, continuous, market.get(n),
                                  confirming, risk)) for n, name, minutes in rows]
        from sleeve_fund.research import one_shot

        shot = one_shot.of(text)
        if args.one_shot and shot is None:
            raise ValueError("--one-shot is for a one-shot list only (a seal or a history check)")
        if shot is not None:
            if not (args.one_shot or args.dry_run or args.count_signals):
                raise ValueError("this is a one-shot list: it runs only when dispatched as one (--one-shot)")
            if args.one_shot and not (args.dry_run or args.count_signals) and not (
                    one_shot.SHA.fullmatch(args.engine_sha) and one_shot.SHA.fullmatch(args.configs_sha)):
                raise ValueError("a one-shot run records its engine and configs commits: pass --engine-sha and "
                                 "--configs-sha")
            reqs = one_shot_request(shot, text, rows, reqs, rnd)
        for _, _, req in reqs:
            req.validate()
        ideas = {}  # family -> the ideas its rows count under, every row of the list's, not only those picked
        if rnd is not None:
            from sleeve_fund.research.study import idea_of
            from sleeve_fund.research.trials import legacy_idea_hash

            for n, name, minutes in listed:
                r = request(name, minutes, args.venue, args.pair, pinned, continuous, market.get(n))
                # a hand-coded model counts under its name, as its studies and baskets record it
                ideas.setdefault(rnd.family_of(n), set()).add(idea_of(r.params, None) or legacy_idea_hash(r.strategy))
    except (OSError, ValueError) as exc:
        print(f"refused: {exc}")
        return 2
    for _, _, req in reqs:
        # never opened from here, but by a one-shot seal list's kept row, checked above
        assert req.use_holdout is (shot is not None and shot.kind == "seal")
        req.validate()
    if shot is not None:
        print(f"one shot: {shot.kind} of row {shot.row}, definition SHA-256 {shot.kept_sha256[:12]}"
              + (", the holdout opened once" if shot.kind == "seal" else ", a note on the kept try, not a new try"))
    else:
        print(f"{len(reqs)} studies on the list's settings (holdout locked)")
    if confirming and shot is None:
        print(("one try per basket" if "size_scale" not in confirming and not risk else "not new tries")
              + ": fund guards " + ("on" if confirming.get("fund_guards", True) else "OFF (research only)")
              + (f", size scale {confirming['size_scale']:g}" if "size_scale" in confirming else ""))
    if risk:
        from sleeve_fund.risk import OWN_LEVERAGE

        print(f"not new tries: every leg under the {risk['risk_profile']} risk profile, as paper"
              + (f", leverage cap {risk[OWN_LEVERAGE]:g}x" if OWN_LEVERAGE in risk else ""))
    if rnd is not None:
        print(f"round {rnd.name}, study list SHA-256 {rnd.sha256}: {len(rnd.rows)} registered tries, a budget of "
              f"{rnd.budget} tries per family")
    if args.dry_run or args.count_signals:
        if args.count_signals:
            from sleeve_fund.research.signal_count import count_signals

            if journal is None:
                from sleeve_fund.__main__ import _journal as journal
            spread_store = journal()  # read for the measured spreads only (None off the server: the assumption)
        for n, name, req in reqs:
            place = (f", registered try {rnd.place(n)[0]} of {len(rnd.rows)} in the round, family {rnd.family_of(n)}"
                     if rnd else "")
            print(f"row {n:>2} {name}: checked{_minute_check(req)}{place}")
            if args.count_signals:  # SIGNAL-COUNT: the train window only, never a test or holdout bar
                try:
                    counted = count_signals(req, history=history, store=spread_store)
                except Exception as exc:  # noqa: BLE001 - one row's count never stops the rest; its class only
                    print(f"row {n:>2} {name}: signal count FAILED ({type(exc).__name__})")  # its class only (public log)
                    continue
                for line in counted.lines():
                    print(f"row {n:>2} {name}: {line}")
        print(f"dry run: {len(reqs)} checked, 0 run" + (", train-window signals counted (no try)"
                                                         if args.count_signals else ""))
        return 0
    if run is None:
        from sleeve_fund.research.run import run_store_study as run
    if journal is None:
        from sleeve_fund.__main__ import _journal as journal
    store = journal()
    ok = failed = 0
    extra = {"notes": (TRIES_BY_HAND,)} if args.tries_by_hand and rnd is None else {}
    register = None
    if rnd is not None:
        from sleeve_fund.research.trials import TrialsRegister

        register = TrialsRegister(store)
    if shot is not None:
        return run_one_shot(shot, args, reqs, store, run)
    for n, name, req in reqs:
        if rnd is not None:
            family = rnd.family_of(n)
            so_far = rounds.used(register, ideas[family])
            if so_far >= rnd.budget:  # M1 item 5: refused before it runs, and counted as a failed row
                failed += 1
                print(f"row {n:>2} {name}: REFUSED, family {family} has used {so_far} of its {rnd.budget} tries")
                print(peak_memory_line())
                continue
            extra = {"notes": (rounds.try_line(rnd, n, so_far),)}
        try:
            sheet = run(req, store=store, **extra)
        except Exception as exc:  # noqa: BLE001 - one row's failure never stops the rest; its class only (public log)
            failed += 1
            note = refusal_note(n, name, args, exc)
            print(f"row {n:>2} {name}: FAILED ({type(exc).__name__})" + (f", note {note}" if note else ""))
            print(peak_memory_line())
            continue
        ok += 1
        print(f"row {n:>2} {name}: ran" + (f", sheet {sheet.stem}" if isinstance(sheet, Path) else ""))
        print(peak_memory_line())
    print(f"done: {ok} ran, {failed} failed; results on the Research page")
    print(peak_memory_line("run"))
    if rnd is not None:  # M1 item 6: the round in one line, off the register
        print(rounds.summary(rnd, {f: rounds.used(register, i) for f, i in ideas.items()}))
    return 1 if failed else 0


def one_shot_guards(req) -> dict:
    """The run's guard settings, pinned in its lock: the study's fund guards and risk profile, and for a seal the
    holdout's own run, which open_holdout makes as one fund run under the portfolio profile's guards (B38-PLAN)."""
    out = {"fund_guards": bool(req.fund_guards), "risk_profile": req.risk_profile, "size_scale": req.size_scale}
    if req.use_holdout:
        out["holdout_run"] = "one fund run under the portfolio profile's guards (open_holdout)"
    return out


def v5_ideas(venue: str) -> set[str]:
    """V5's idea as its single-asset studies record it (its definition's structural idea), for the seal's pre-open
    check (Advisor 2 Jan: no V5 lock on the assets either); its basket studies count under the rules model."""
    from sleeve_fund.research.study import idea_of

    try:
        got = idea_of(request("v5_lo_adx", 240, venue, "BTC/USDT").params, None)
    except (OSError, ValueError):
        return set()
    return {got} if got else set()


def run_one_shot(shot, args, reqs, store, run) -> int:
    """The one-shot list's kept row, once: refused unless the kept try is in the trials register, the list it comes
    After is done, and (a seal) the journal's holdout locks hold nothing yet for its assets; then the lock is written
    before anything is read, the row runs, and the lock records its sheet or its failure."""
    from sleeve_fund.research import one_shot
    from sleeve_fund.research.basket_run import dataset_name
    from sleeve_fund.research.trials import TrialsRegister, legacy_idea_hash
    from sleeve_fund.venues import venue as venue_profile

    (n, name, req), = reqs
    idea = legacy_idea_hash(req.strategy)
    if not any(t["definition_name"] == f"basket:{name}" for t in TrialsRegister(store)._counted(idea)):
        print(f"row {n:>2} {name}: REFUSED, the kept try is not in the trials register")
        return 2
    if shot.after is not None:
        before = one_shot.read(shot.after)
        if before is None or before.get("status") != "done":
            print(f"row {n:>2} {name}: REFUSED, {shot.after} has not run yet, and it comes first")
            return 2
    bases = [p.split("/")[0].upper() for p in req.pairs]
    ideas = {idea: "the rules model", **{v: "V5" for v in v5_ideas(req.venue)}}
    held = sorted({f"{r['underlying']} ({ideas[i]})" for i in ideas for r in store.holdout_locks(i)
                   if any(str(r["underlying"]).upper().startswith(b) for b in bases)})
    record = {"kind": shot.kind, "row": n, "list": Path(args.list).name, "definition": name,
              "definition_sha256": shot.kept_sha256, "engine_sha": args.engine_sha, "configs_sha": args.configs_sha,
              "dataset": dataset_name(venue_profile(req.venue).name, req.pairs, req.minutes),
              "registered": shot.registered, "rule": one_shot.RULES[shot.kind], "guards": one_shot_guards(req)}
    if shot.kind == "seal":  # Advisor 2 Jan: stated before it opens; open_holdout would refuse a held lock too
        if held:
            print(f"row {n:>2} {name}: REFUSED, the journal already holds a holdout lock on {', '.join(held)}, so the "
                  "seal can't be fresh")
            return 2
        print(f"row {n:>2} {name}: pre-open check: no holdout lock on {', '.join(bases)} held by the rules model or V5")
    try:
        record = one_shot.claim(args.list, record, holdout_untouched=True)
    except ValueError as exc:
        print(f"row {n:>2} {name}: REFUSED, {str(exc).removeprefix('refused: ')}")
        return 2
    print(f"row {n:>2} {name}: lock written {record['claimed_at']} (engine {args.engine_sha[:7]}, configs "
          f"{args.configs_sha[:7]})")
    try:
        route = ("unguarded: fund guards off, risk profile none" if not req.fund_guards else
                 "guarded: fund guards on" + (f", risk profile {req.risk_profile}" if req.risk_profile else ""))
        report = (one_shot.seal_report(record["rule"]) if shot.kind == "seal" else
                  one_shot.history_report(record["rule"], route))
        sheet = run(req, store=store, notes=one_shot.note(shot, record), report=report)
    except Exception as exc:  # noqa: BLE001 - its class only (public log)
        one_shot.settle(args.list, None, type(exc).__name__)
        note = refusal_note(n, name, args, exc)
        print(f"row {n:>2} {name}: FAILED ({type(exc).__name__})" + (f", note {note}" if note else ""))
        print(peak_memory_line("run"))
        return 1
    stem = sheet.stem if isinstance(sheet, Path) else str(sheet)
    one_shot.settle(args.list, stem)
    print(f"row {n:>2} {name}: ran, sheet {stem}")
    print(peak_memory_line("run"))
    return 0


def peak_memory_line(what: str = "so far") -> str:
    """HoE 31 Oct (B0 watched): the process's peak resident memory, under each row and once at the end, so a study's
    footprint shows in the public log against the dashboard's mem_limit without a shell on the box. Rows run in this
    process; any child processes' largest peak is shown too. Linux reports ru_maxrss in KB."""
    import resource

    own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    kids = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
    return f"    peak memory {what}: {own:.0f} MB" + (f" (largest child process {kids:.0f} MB)" if kids >= 1 else "")


if __name__ == "__main__":
    sys.exit(main())
