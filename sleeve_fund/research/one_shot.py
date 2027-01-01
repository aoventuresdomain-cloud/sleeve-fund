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
