"""Portfolio Settings (Bridge Drop A; Advisor BRIDGE-3 and BRIDGE-A-FE, 14 Oct 2026): the five compliance tests with
their use now, edited through a review step into a new version shown in history; the whole-fund test and the loss
brakes can't be switched off or set outside their bounds, on the form and on the server; the asset-group map with
unmapped assets first and flagged; edits apply to new trades only."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from decimal import Decimal as D
from html import unescape

import pytest
from test_dashboard import (  # noqa: F401 - the fixtures
    AUTH,
    SAME,
    _strategy_accounts,
    client,
)

from sleeve_fund import compliance_rules as rules


@pytest.fixture
def ps(client):  # noqa: F811
    """The DA's real versioned tables (v1 seeded by the store: BTC and ETH large, SOL and XRP mid), with two assets
    the map leaves out."""
    c, store = client
    for u in ("ADA", "DOGE"):
        store.instrument_id("binance_usdm", f"{u}USDT", "perp", u)
    return c, store


def _n(store) -> int:
    return store.compliance().version


def _form(**over) -> dict:
    f = {"expected_version": "1", "asset_stop_loss.limit": "4", "type_stop_loss.limit": "6",
         "fund_stop_loss.limit": "10", "asset_stop_loss.enabled": "on", "type_stop_loss.enabled": "on", "fund_gross.limit": "1.5", "asset_net.limit": "0.5", "fund_margin.limit": "50",
         "fund_day_loss.limit": "3", "fund_drawdown.limit": "15", "fund_gross.enabled": "on", "asset_net.enabled": "on",
         "fund_margin.enabled": "on",
         # T3 and T5: a checkbox like the others since B-31 (TEC-B31; were a hidden field, F-LOCKED-OFF).
         "fund_stop_loss.enabled": "on", "fund_day_loss.enabled": "on", "fund_drawdown.enabled": "on", "group.BTC": "large", "group.ETH": "large", "group.SOL": "mid", "group.XRP": "mid"}
    f.update(over)
    return {k: v for k, v in f.items() if v is not None}


def uk_label(t: datetime) -> str:
    """The page's UK time label for t, as the dashboard's uk filter writes it: the year shows only when t is not in
    this year, so an expected date built here stays right after the year turns."""
    from sleeve_fund.dashboard.app import UK, utcnow

    return t.astimezone(UK).strftime("%d %b %H:%M UK" if t.year == utcnow().year else "%d %b %Y %H:%M UK")


def _text(html: str) -> str:
    return re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", html)))


def test_the_page_shows_the_five_tests_their_limits_and_the_fixed_lines(ps):
    c, _ = ps
    r = c.get("/portfolio-settings", auth=AUTH)
    assert r.status_code == 200
    t = _text(r.text)
    for words in ("T1 Per asset", "T2 Per asset group", "T3 Whole fund", "T4 Size limits", "T5 Loss brakes",
                  "Edits apply to new trades only.",
                  "If the compliance tests can't be read, no new trade goes out.",  # TEC-FE-WORD (HoE)
                  "An asset with no group can't take a new trade while the per-group test is on."):
        assert words in t
    assert "1.50x" in t and "15%" in t and "50%" in t  # B-18 TEC: "x" values show 2 dp
    assert "Locked on" not in t and "not switched off" not in t  # TEC-B31: nothing is locked on (PM 20 Oct)
    assert t.count("No group · ideas refused") == 2  # ADA and DOGE: not in the v1 map
    assert "sleeve" not in t.lower()


def test_an_edit_is_reviewed_old_to_new_then_saved_as_a_new_version_in_history(ps):
    c, store = ps
    r = c.post("/portfolio-settings/review", data=_form(**{"asset_stop_loss.limit": "3",
                                                           "type_stop_loss.enabled": None, "group.ADA": "small"}),
               auth=AUTH, headers=SAME)
    assert r.status_code == 200
    t = _text(r.text)
    assert "T1 Per asset: 4% → 3%" in t and "T2 Per asset group: on → off" in t and "ADA group: none → small" in t
    assert _n(store) == 1  # the review writes nothing
    carried = dict(re.findall(r'<input type="hidden" name="([^"]+)" value="([^"]*)">', r.text))
    # TEC-B31-TICK (HoE 20 Oct): T2 goes off, so the review step's confirm tick is sent too
    r = c.post("/portfolio-settings/apply", data={**carried, "confirm_off": "on", "reason_pick": "Tighter while testing"},
               auth=AUTH, headers=SAME, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/portfolio-settings?saved=2"
    cur = store.compliance()
    new = {t["test"]: t for t in cur.tests}
    assert new["asset_stop_loss"]["limit"] == D("0.03") and not new["type_stop_loss"]["enabled"]
    assert cur.asset_types == {"ADA": "small", "BTC": "large", "ETH": "large", "SOL": "mid", "XRP": "mid"}
    assert cur.note == "Tighter while testing" and cur.created_by == "pm"
    page = _text(c.get("/portfolio-settings?saved=2", auth=AUTH).text)
    assert "Saved as version 2" in page and "Tighter while testing" in page and "T1 Per asset: 4% → 3%" in page
    assert "Large" in page


def test_locked_tests_and_bounds_are_refused_on_the_form_and_on_the_server(ps):
    c, store = ps
    r = c.post("/portfolio-settings/review", data=_form(**{"fund_stop_loss.limit": "12", "fund_margin.limit": "90"}),
               auth=AUTH, headers=SAME)
    t = _text(r.text)
    assert "Not saved." in t and "T3 Whole fund must be between 1% and 10%." in t and "T4 Margin must be between 10% and 80%." in t
    # TEC-B31: a loss brake asked off is valid now (PM 20 Oct); its bounds still hold, below.
    assert rules.validate({**rules.defaults(), "fund_drawdown": {"limit": D("0.15"), "enabled": False}}) == []
    r = c.post("/portfolio-settings/apply", data={**_form(**{"fund_day_loss.limit": "6"}), "reason_pick": "Other",
                                                  "reason_note": "testing the bound"}, auth=AUTH, headers=SAME)
    assert r.status_code == 400 and "T5 Daily loss pause must be between 1% and 5%." in r.text
    assert _n(store) == 1


def test_a_stale_form_is_refused_rather_than_overwrite_a_newer_version(ps):
    c, store = ps
    ok = c.post("/portfolio-settings/apply", data={**_form(**{"group.ADA": "small"}), "reason_pick": "New asset or group"}, auth=AUTH,
                headers=SAME, follow_redirects=False)
    assert ok.status_code == 303
    again = c.post("/portfolio-settings/apply", data={**_form(**{"fund_gross.limit": "1.2"}),
                                                       "reason_pick": "Tighter while testing"}, auth=AUTH, headers=SAME)
    assert again.status_code == 400 and "changed since this page was opened" in again.text
    assert _n(store) == 2


def test_a_reason_is_required(ps):
    c, store = ps
    r = c.post("/portfolio-settings/apply", data=_form(), auth=AUTH, headers=SAME)
    assert r.status_code == 400 and _n(store) == 1


def test_a_narrower_test_above_a_wider_one_is_a_warning_not_a_refusal(ps):
    c, _ = ps
    r = c.post("/portfolio-settings/review", data=_form(**{"asset_stop_loss.limit": "4", "asset_stop_loss.enabled": "on",
                                                           "type_stop_loss.limit": "3", "type_stop_loss.enabled": "on"}),
               auth=AUTH, headers=SAME)
    t = _text(r.text)
    assert "Per asset (4%) is above per asset group (3%); the per asset group test will bind first." in t
    assert "Apply from the next trade" in t


def test_the_rules_module_round_trips_the_pms_units():
    from sleeve_fund.dashboard import compliance

    tests = rules.defaults()
    fields = dict(compliance.to_form(tests, {"BTC": "mid"}))
    back, groups, errors = compliance.from_form(fields)
    assert not errors and groups == {"BTC": "mid"}
    assert {k: (t["limit"], t["enabled"]) for k, t in back.items()} == {
        k: (t["limit"], t["enabled"] or rules.BY_KEY[k].locked) for k, t in tests.items()}


def test_switching_the_group_test_off_names_the_unmapped_assets_it_stops_refusing(ps):
    c, _ = ps
    r = c.post("/portfolio-settings/review", data=_form(**{"type_stop_loss.enabled": None}),
               auth=AUTH, headers=SAME)
    t = _text(r.text)
    assert ("Assets with no group (ADA, DOGE) will no longer be refused. They still count under per asset, whole fund "
            "and size limits.") in t
    page = _text(c.get("/portfolio-settings", auth=AUTH).text)
    assert "Version 1 · in force since" in page and "set by migration 0027" in page and "in force" in page
    v1 = datetime(2026, 10, 14, 21, 0, tzinfo=UTC)  # migration 0027's stamp
    assert uk_label(v1) in page and "UTC" not in page.split("Edit compliance tests and groups")[1].split("const ")[0]  # v1 at 21:00 UTC, in UK time (BST)
    assert "until the next day begins" in page
    assert "Refuse or trim" in page and "Pause new trades" in page and "Flatten and halt" in page


def test_each_row_carries_the_share_of_its_limit_used_as_a_number():
    from types import SimpleNamespace
    from unittest import mock

    from sleeve_fund.dashboard import compliance

    v1 = SimpleNamespace(version=1, tests=[{"test": k, "limit": t["limit"], "enabled": True}
                                           for k, t in rules.defaults().items()], asset_types={"BTC": "large"})
    store = SimpleNamespace(compliance=lambda version=None: v1, instruments=list, compliance_versions=lambda n: [],
                            refused_ideas=lambda *a, **k: [])
    use = {"source": "gate", "fund_gross": {"used": D("0.75"), "what": ""}}
    # TEC-FE-C2 (setup only): the engine's reader comes first once PE2's lands; this cell reads the page's own.
    with mock.patch.object(compliance, "engine_use", return_value=None), \
            mock.patch.object(compliance, "use_now", return_value=use):
        rows = {r["key"]: r for g in compliance.page(store)["tests"] for r in g["rows"]}
    assert rows["fund_gross"]["fill"] == 50.0 and rows["asset_net"]["fill"] is None


def test_a_once_locked_test_is_switched_off_like_the_others_and_a_set_that_changes_nothing_writes_nothing(ps):
    """TEC-B31 (PM 20 Oct: "they shouldnt be locked"; was F-LOCKED-OFF's refusal). T3 and both loss brakes have a
    checkbox like the others; one asked off saves a version with it off and its limit kept. F-LOCKED-OFF's other half
    stands: a set that changes nothing writes nothing."""
    c, store = ps
    edit = c.get("/portfolio-settings?edit=1", auth=AUTH).text
    for key in ("fund_stop_loss", "fund_day_loss", "fund_drawdown"):
        assert f'<input type="hidden" name="{key}.enabled" value="on">' not in edit
        assert re.search(rf'<input type="checkbox" class="sw" name="{key}\.enabled" checked>', edit), key
    same = c.post("/portfolio-settings/apply", data={**_form(), "reason_pick": "Tighter while testing"}, auth=AUTH,
                  headers=SAME, follow_redirects=False)
    assert same.status_code == 400 and "Nothing changes from version 1, so nothing was saved" in same.text
    assert _n(store) == 1
    off = _form(**{"fund_drawdown.enabled": None})
    from sleeve_fund.paper.exec_client import publish

    publish(store, {"EXEC_MODE": "demo"})  # CR MUST: the supervisor says the client is on, so the save is refused
    on = c.post("/portfolio-settings/apply", data={**off, "reason_pick": "Other", "reason_note": "testing the fund", "confirm_off": "on"},
                auth=AUTH, headers=SAME, follow_redirects=False)
    assert on.status_code == 400 and "order client is on" in on.text and _n(store) == 1
    publish(store, {})  # a supervisor started with the client off, as in deploy format
    r = c.post("/portfolio-settings/apply", data={**off, "reason_pick": "Other", "reason_note": "testing the fund", "confirm_off": "on"},
               auth=AUTH,
               headers=SAME, follow_redirects=False)
    assert r.status_code in (302, 303), r.text
    assert _n(store) == 2
    [t] = [t for t in store.compliance().tests if t["test"] == "fund_drawdown"]
    assert not t["enabled"] and t["limit"] == D("0.15")


def _edit_form(html: str) -> dict:
    """What the browser sends from the edit page untouched: every named input's value, ticked boxes, picked groups."""
    form = {}
    for tag in re.findall(r"<input\b[^>]*>", html):
        name = re.search(r'name="([^"]+)"', tag)
        if not name:
            continue
        if 'type="checkbox"' in tag:
            if " checked" in tag:
                form[name.group(1)] = "on"
            continue
        value = re.search(r'value="([^"]*)"', tag)
        form[name.group(1)] = unescape(value.group(1)) if value else ""
    for name, body in re.findall(r'<select name="([^"]+)"[^>]*>(.*?)</select>', html, re.DOTALL):
        picked = re.search(r'<option value="([^"]*)" selected', body)
        if picked:
            form[name] = picked.group(1)
    return form


def test_an_untouched_save_keeps_every_digit_of_an_x_limit(ps):
    """B-18 edge (HoE 15 Oct 17:43 UK): the edit box showed the 2-dp display value, so a stored 0.125x came back as
    0.13x when the PM saved without touching it. The box carries the stored value in full."""
    c, store = ps
    r = c.post("/portfolio-settings/apply", data={**_form(**{"fund_gross.limit": "0.125"}), "reason_pick": "Tighter while testing"}, auth=AUTH, headers=SAME,
               follow_redirects=False)
    assert r.status_code == 303
    edit = c.get("/portfolio-settings?edit=1", auth=AUTH).text
    form = _edit_form(edit)
    assert form["fund_gross.limit"] == "0.125" and form["expected_version"] == "2"
    assert "0.13x" in _text(c.get("/portfolio-settings", auth=AUTH).text)  # the page still shows 2 dp
    review = _text(c.post("/portfolio-settings/review", data=form, auth=AUTH, headers=SAME).text)
    assert "Nothing changes from version 2." in review  # the untouched form asks for no change
    # Saved untouched apart from one unrelated edit: the limit is still 0.125, not 0.13.
    r = c.post("/portfolio-settings/apply", data={**form, "group.ADA": "small", "reason_pick": "New asset or group"},
               auth=AUTH, headers=SAME, follow_redirects=False)
    assert r.status_code == 303
    cur = {t["test"]: t for t in store.compliance().tests}
    assert store.compliance().version == 3 and cur["fund_gross"]["limit"] == D("0.125")
