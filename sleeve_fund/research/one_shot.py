"""One-shot study lists (Advisor 1 Jan 2027): the seal of a kept try, and its history check, each run once.

A one-shot list declares itself in its common settings:

    - **One shot:** seal of row 1
    - **Kept definition SHA-256:** <the row's definition file, SHA-256 of its bytes>
    - **Registered before the run:** <the pass and fail rule, fixed before anything is read>
    - **After:** <another one-shot list's file name, whose run must be done first>   (optional)

"seal" opens the list's sealed holdout for that row, once. "history" runs the row on the list's own pinned dates, once,
as a note on the kept try, never a new try (the basket's key holds no dates, so its trials row is the kept try's).

Before any result is read, a lock record is written atomically (O_CREAT | O_EXCL) beside the tear sheets, holding the
definition hash, the engine and configs commits, the dataset and the time. A second run is refused once a result has
been written. It is allowed again only when the job died before writing one, and, for a seal, before the holdout
itself was claimed (the holdout locks in the journal then still hold nothing for the row's assets).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

ONE_SHOT_LINE = re.compile(r"^-\s*\*\*One shot:\*\*\s*(\S+)\s+of row\s+(\d+)\s*$", re.M | re.I)
KEPT_SHA_LINE = re.compile(r"^-\s*\*\*Kept definition SHA-256:\*\*\s*([0-9a-f]{64})\s*$", re.M)
REGISTERED_LINE = re.compile(r"^-\s*\*\*Registered before the run:\*\*\s*(\S.*?)\s*$", re.M)
AFTER_LINE = re.compile(r"^-\s*\*\*After:\*\*\s*([a-z0-9_.-]+\.md)\s*$", re.M)
KINDS = ("seal", "history")
SHA = re.compile(r"[0-9a-f]{7,40}")
# Where the lock records go; None is one-shot/ beside the tear sheets (tests point it elsewhere)
LOCKS: Path | None = None


@dataclass(frozen=True)
class OneShot:
    kind: str
    row: int
    kept_sha256: str
    registered: str
    after: str | None


def of(text: str) -> OneShot | None:
    """The list's one-shot declaration, or None for an ordinary list. A list that starts one and leaves out a part
    is refused."""
    m = ONE_SHOT_LINE.search(text)
    if m is None:
        if KEPT_SHA_LINE.search(text) or REGISTERED_LINE.search(text) or AFTER_LINE.search(text):
            raise ValueError("the list names a kept definition, a registered rule or an After line but no One shot "
                             "line")
        return None
    kind = m[1].lower()
    if kind not in KINDS:
        raise ValueError(f"one shot {m[1]!r} is not one of {', '.join(KINDS)}")
    sha, rule = KEPT_SHA_LINE.search(text), REGISTERED_LINE.search(text)
    if sha is None:
        raise ValueError("a one-shot list names its kept definition's SHA-256 (Kept definition SHA-256)")
    if rule is None:
        raise ValueError("a one-shot list registers its pass and fail rule before the run (Registered before the run)")
    after = AFTER_LINE.search(text)
    return OneShot(kind, int(m[2]), sha[1], rule[1], after[1] if after else None)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lock_dir() -> Path:
    if LOCKS is not None:
        return LOCKS
    from sleeve_fund.research.run import TEARSHEETS

    return TEARSHEETS / "one-shot"


def lock_path(list_name: str) -> Path:
    return lock_dir() / f"{Path(list_name).stem}.json"


def read(list_name: str) -> dict | None:
    p = lock_path(list_name)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _write_new(path: Path, record: dict) -> bool:
    """Create the record only if no record is there: False when one is (another run got there first)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    return True


def _replace(path: Path, record: dict) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def claim(list_name: str, record: dict, holdout_untouched: bool) -> dict:
    """Write the lock before anything is read, or refuse. record: the run's facts (kind, row, definition and its
    SHA-256, engine and configs commits, dataset). holdout_untouched: for a seal, that the journal's holdout locks hold
    nothing yet for the row's assets (always True for a history check). Returns the record as written."""
    path = lock_path(list_name)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    fresh = {**record, "status": "claimed", "sheet": None, "claimed_at": now, "attempts": [now]}
    if _write_new(path, fresh):
        return fresh
    held = json.loads(path.read_text(encoding="utf-8"))
    if held.get("sheet") or held.get("status") == "done":
        raise ValueError(f"refused: this one-shot list already ran (claimed {held.get('claimed_at')}), so a second "
                         "run can't be fresh")
    if not holdout_untouched:
        raise ValueError("refused: the earlier run of this one-shot list claimed the holdout before it stopped, so "
                         "the holdout is spent")
    for k in ("definition_sha256", "kind", "row"):
        if held.get(k) != record.get(k):
            raise ValueError(f"refused: the earlier run of this one-shot list recorded another {k}")
    again = {**held, **{k: v for k, v in record.items() if k not in ("definition_sha256", "kind", "row")},
             "status": "claimed", "attempts": [*held.get("attempts", []), now]}
    _replace(path, again)  # the job died before writing a result: the one re-run the Advisor allows
    return again


def settle(list_name: str, sheet: str | None, failed: str | None = None) -> None:
    """The run ended: its sheet (done) or the error's class (failed, no result written)."""
    path = lock_path(list_name)
    held = json.loads(path.read_text(encoding="utf-8"))
    if sheet:
        held.update(status="done", sheet=sheet,
                    settled_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    else:
        held.update(status="failed", failed=failed)
    _replace(path, held)


def note(shot: OneShot, record: dict) -> tuple[str, ...]:
    """The sheet's notes: what this run is, its commits and lock time, and the rule registered before it."""
    what = ("Seal: the sealed holdout opened once, for the kept try" if shot.kind == "seal" else
            "History check on this list's pinned dates: a note on the kept try, not a new try")
    return (f"{what}. Definition SHA-256 {record['definition_sha256'][:12]}; engine (deployed image) "
            f"{record['engine_sha'][:7]}; configs {record['configs_sha'][:7]}; dataset {record['dataset']}; lock "
            f"written {record['claimed_at']} before any result was read.",
            f"Registered before the run: {shot.registered}")


# ---- The pass and fail lines each kind writes into its lock before it opens (Advisor 2 Jan 2027) ----------------

SEAL_MIN_TRIPS = 40  # below this many holdout trips, random entry below the bar reads "passed, thin sample"
RANDOM_BAR = 90.0  # the random-entry percentile below which the look fails
RULES = {
    "seal": {"net_fails_at_or_below": 0.0, "random_fails_below": RANDOM_BAR, "random_judged_from_trips": SEAL_MIN_TRIPS,
             "fee": "the venue's"},
    "history": {"net_fails_below": 0.0, "random_fails_below": RANDOM_BAR, "one_asset_flag_over": 0.80,
                "beyond_sol_if": "SOL share under 80% and BTC and ETH only random entry at or above 90%",
                "fee": "the venue's"},
}


def _pct(x) -> str:
    import math

    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:+.1%}"


def _drawdown(returns) -> float:
    import pandas as pd

    if not len(returns):
        return 0.0
    eq = pd.concat([pd.Series([1.0]), (1 + returns.reset_index(drop=True)).cumprod()])
    return float((1 - eq / eq.cummax()).max())


def _guard_words(run, windows, bars) -> str:
    """What the fund's guards did on these days: every entry intent's outcome, the halt and the daily pauses."""
    from sleeve_fund.research import basket as bk

    found = bk.intents(run, windows, bars)
    by = {k: sum(1 for i in found if i.outcome == k) for k in ("taken", "trimmed", "delayed", "refused")}
    cut, asked = bk.gate_touched(run, windows, bars)
    halt = f"the drawdown halt fired {run.halt['ts']}" if run.halt else "no drawdown halt"
    return (f"{len(found)} entry intents: {by['taken']} taken, {by['trimmed']} trimmed, {by['delayed']} delayed, "
            f"{by['refused']} refused ({cut / asked:.1%} of intended entry notional touched); {halt}; "
            f"{len(run.pauses)} daily pauses" if asked else f"no entry intents; {halt}; {len(run.pauses)} daily pauses")


def seal_report(rule: dict):
    """The seal's section: the holdout's net at the venue's fees, worst drawdown, trips, random entry on the
    holdout's own days, each asset's net, the guards' activations, and the registered rule's reading. It stands on
    its own: no line compares it with the kept sheet."""

    def report(study, holdout) -> str:
        from sleeve_fund.research import basket as bk

        if holdout is None:
            return "## Seal (one shot)\n\n- Not opened.\n"
        m, windows = holdout.run, [holdout.period]
        bars = {n: bk._bar(sp) for n, sp in zip(holdout.names, holdout.specs, strict=True)}
        trips = len(bk.test_trades(m, bars, windows))
        capital = float(m.run.book.iloc[0])  # the fund's capital: its equity at the run's first mark
        r = bk.pooled_random(m, holdout.names, holdout.specs, study.basket.params, windows, capital,
                             bk.gate_touched(m.run, windows, bars), bk.DRAWS, 0)
        judged = not r.why_not and r.trades > 0
        need = rule["random_judged_from_trips"]
        random_words = (f"{r.return_percentile:.0f}th percentile of {bk.DRAWS:,} draws (median "
                        f"{_pct(r.median_random_return)})" if judged else f"not judged ({r.why_not or 'no trades'})")
        if m.net <= rule["net_fails_at_or_below"]:
            reading = "FAIL: the net at the venue's fees is not above 0"
        elif trips < need:
            reading = f"passed, thin sample: {trips} trips, under the {need} the random-entry line needs"
        elif not judged:
            reading = "NOT JUDGED: random entry couldn't be judged on the holdout"
        elif r.return_percentile < rule["random_fails_below"]:
            reading = f"FAIL: random entry below {rule['random_fails_below']:.0f}% with {trips} trips"
        else:
            reading = "PASS on both registered lines"
        per = "; ".join(f"{a} {_pct(float(m.pnl[a].sum()) / capital)}" for a in m.pnl.columns)
        return "\n".join([
            "## Seal (one shot)", "",
            f"- **Holdout:** {holdout.period[0]} to {holdout.period[1]}, opened once, one fund run under the "
            "portfolio profile's guards at the venue's fees.",
            f"- **Net at the venue's fees:** {_pct(m.net)}; worst drawdown {_drawdown(m.returns):.2%} (daily closes).",
            f"- **Trips:** {trips}; **random entry:** {random_words}.",
            f"- **Each asset's net (diagnostic):** {per}.",
            f"- **Guard activations:** {_guard_words(m.run, windows, bars)}.",
            f"- **Registered rule's reading:** {reading}.", ""])

    return report


def history_report(rule: dict, route: str):
    """The history check's section: its route (guarded or not), each asset's coverage, 2021, 2022 and 2023 apart,
    and the registered rule's reading with the one-asset flag and the BTC and ETH only lines."""

    def report(study, holdout) -> str:
        import pandas as pd

        from sleeve_fund.research import basket as bk

        base = study.base
        capital = float(base.run.book.iloc[0])  # the fund's capital: its equity at the run's first mark
        cover = "; ".join(
            f"{a.instrument.id}: decision bars {a.prices.index[0]:%d %b %Y} to {a.prices.index[-1]:%d %b %Y} "
            f"({len(a.prices):,}), fill bars {a.exec_minutes}-minute {a.exec_prices.index[0]:%d %b %Y} to "
            f"{a.exec_prices.index[-1]:%d %b %Y} ({len(a.exec_prices):,})" for a in study.basket.assets)
        years = []
        for y in sorted({t.year for t in base.returns.index}):
            ret = base.returns[[t.year == y for t in base.returns.index]]
            pnl = base.pnl[[t.year == y for t in base.pnl.index]]
            part = (ret.index[0] - pd.Timedelta(days=1)).strftime("%m-%d") != "01-01" or \
                (ret.index[-1] - pd.Timedelta(days=1)).strftime("%m-%d") != "12-31"
            days = f"{ret.index[0]:%d %b} to {ret.index[-1]:%d %b}{', a part year' if part else ''}"
            per = ", ".join(f"{a} {_pct(float(pnl[a].sum()) / capital)}" for a in pnl.columns)
            years.append(f"- **{y}** ({days}, {len(ret)} days): net {_pct(float((1 + ret).prod() - 1))}, worst "
                         f"drawdown {_drawdown(ret):.2%}; by asset {per}.")
        totals = base.pnl.sum()
        whole = float(totals.sum())
        sol = next((a for a in totals.index if bk.base_asset(a) == "SOL"), None)
        share = float(totals[sol]) / whole if sol is not None and whole else float("nan")
        top = str(totals.idxmax()) if len(totals) else "n/a"
        top_share = float(totals[top]) / whole if whole and len(totals) else float("nan")
        r = study.pooled
        judged = r is not None and not r.why_not and r.trades > 0
        pct = f"{r.return_percentile:.0f}th percentile" if judged else "not judged"
        w = study.without_sol or {}
        wr = w.get("random")
        wpct = (f"{wr.return_percentile:.0f}th percentile" if wr is not None and not wr.why_not and wr.trades > 0
                else "not judged")
        beyond = (share < rule["one_asset_flag_over"] and wr is not None and not wr.why_not and wr.trades > 0
                  and wr.return_percentile >= rule["random_fails_below"])
        if base.net < rule["net_fails_below"]:
            reading = "FAIL: the net at the venue's fees is below 0"
        elif not judged:
            reading = "NOT JUDGED: random entry couldn't be judged"
        elif r.return_percentile < rule["random_fails_below"]:
            reading = f"FAIL: random entry below {rule['random_fails_below']:.0f}%"
        else:
            reading = "PASS, evidence beyond SOL" if beyond else "PASS, a SOL-led candidate: it goes to the PM"
        flag = "; ONE ASSET over 80% of the net" if whole and top_share > rule["one_asset_flag_over"] else ""
        return "\n".join([
            "## History check (one shot)", "",
            f"- **Route:** {route}.",
            f"- **Coverage by asset:** {cover}.",
            "- **Years, apart** (test days only, pooled net at the venue's fees):", *years,
            f"- **Net at the venue's fees:** {_pct(base.net)}; random entry {pct} (filled draws).",
            f"- **Largest asset:** {top} {top_share:.0%} of the net{flag}; SOL's share {share:.0%}.",
            f"- **BTC and ETH only (Without SOL re-run):** net {_pct(w.get('net'))}, random entry {wpct}.",
            f"- **Registered rule's reading:** {reading}.", ""])

    return report
