"""Head 4 step 6 gaps 2 and 3, the Advisor's rulings PAGE-DD and PAGE-SIZE (20 Oct, through the HoE).

PAGE-DD: inside the fund, Home's and Risk's drawdown headline is the one the fund's 15% halt (T5) acts on: the gate's
last mark against its reference, as portfolio.limits.book_breach measures it, "Drawdown from peak x% (halt at 15%)".
The daily-close figure stays as a labelled second line, never unlabelled. QD2's case B: the gate at 99,000 under a
high-water mark of 101,000 is 1.98%, where the pages read 1.0% from the daily closes.

PAGE-SIZE: the Strategy page's "Position size 33% of the fund" (the profile's max_position_pct, which doesn't size a
fund-held entry) becomes the entry's own figures from its decision journal, never worked again. Head 4's journal holds
the order's quantity, the close it decided at and the fund equity it was sized off (F-FC-4), so the position value's
share of the fund shows, with margin leverage on a perp. T1's room and the loss at the stop aren't journaled until
B-24, so those two lines are left out. On Postgres too (TEST_DATABASE_URL)."""

import re
from dataclasses import replace
from decimal import Decimal

from test_fe_b20_fund_held_wording import (  # noqa: F401
    ENTRY,
    FEE,
    MARK,
    PERP,
    QTY,
    _hold,
    _long,
    _mark,
    _summaries,
    _words,
    c,
)
from test_halt_ref import (
    store,  # noqa: F401 - the journal, on Postgres when TEST_DATABASE_URL is set
)


def _gate(store):  # noqa: F811
    from sleeve_fund.paper.portfolio_gate import PaperGate

    return PaperGate(store).ledger.state()


def test_fund_held_the_drawdown_headline_is_the_halts_own(c, store):  # noqa: F811
    _hold(store)
    _long(store)
    _mark(store, 99_000, hwm=101_000)
    for path in ("/", "/risk"):
        words, _ = _words(c, path)
        assert "Drawdown from peak 1.98% (halt at 15%)" in words, (path, words[:600])
        daily = re.search(r"from daily-close peak (\d+\.\d)%", words)
        assert daily, (path, "the daily-close figure is labelled")
        assert not re.search(r"Book drawdown \d", words) and not re.search(r"Drawdown \d", words), path


def test_the_headline_equals_the_gates_value_where_the_halt_fires(c, store):  # noqa: F811
    """The page's figure is the one book_breach halts at: a limit at the figure fires, a hair above doesn't."""
    from sleeve_fund.portfolio.limits import book_breach
    from sleeve_fund.risk import PORTFOLIO

    _hold(store)
    _long(store)
    _mark(store, 99_000, hwm=101_000)
    st = _gate(store)
    words, _ = _words(c, "/")
    shown = Decimal(re.search(r"Drawdown from peak (\d+\.\d\d)%", words).group(1)) / 100
    assert shown == round(1 - st.equity / max(st.reference(), st.equity), 4)
    at = book_breach(replace(PORTFOLIO, drawdown=float(shown), daily_loss=None), st.equity, st.reference(), st.equity)
    above = book_breach(replace(PORTFOLIO, drawdown=float(shown + Decimal("0.0001")), daily_loss=None), st.equity,
                        st.reference(), st.equity)
    assert at is not None and at.action == "halt" and above is None


def test_not_held_the_drawdown_reads_as_before(c, store):  # noqa: F811
    _long(store, "own-long", balance=10_000)
    words, _ = _words(c, "/")
    assert "Drawdown from peak" not in words and re.search(r"Drawdown \d+\.\d%", words)


def _journaled_long(store, name="sized-long", fund_equity=100_000.0, sized=True):  # noqa: F811
    """A fund-held perp long whose entry journals what it was sized off, as base.py's entry does."""
    store.create_sleeve(name=name, strategy="ping_pong", instrument="BTC/USDT", venue="binance",
                        bar_spec="1-MINUTE-LAST-INTERNAL", starting_balance=0,
                        params={"rise": 0.01, "dip": 0.005, **PERP})
    signal = {"close": ENTRY, "side": "long", "sized_by": "risk profile cap", "budget": 6_000.0,
              **({"fund_equity": fund_equity} if sized else {})}
    store.record_order(name, order_id=f"{name}-1", side="BUY", qty=QTY, intent="entry", reason="dipped 0.5%",
                       signal=signal)
    store.update_order(f"{name}-1", fill_qty=QTY, fill_px=ENTRY, fee=FEE)
    store.record_fill(name, side="BUY", qty=QTY, price=ENTRY, fee=FEE, order_id=f"{name}-1", trade_id=f"{name}-T")
    cash = -QTY * ENTRY - FEE
    store.record_equity(name, equity=cash + QTY * MARK, cash=cash, qty=QTY, price=MARK, benchmark=0)
    return store.sleeve(name)


def _size_cells(c, name):  # noqa: F811
    _, page = _words(c, f"/sleeves/{name}")
    side = re.search(r"<dt>Position size</dt><dd>(.*?)</dd></div>", page, re.DOTALL)
    table = re.search(r'<td data-position-size>(.*?)</td></tr>', page, re.DOTALL)
    assert side and table
    plain = [" ".join(re.sub(r"<[^>]+>", " ", m.group(1)).split()) for m in (side, table)]
    return plain


def test_fund_held_the_position_size_is_the_entrys_journaled_share_of_the_fund(c, store):  # noqa: F811
    from sleeve_fund.dashboard import trading

    _hold(store)
    s = _journaled_long(store, fund_equity=75_000.0)  # not the fund's equity now: the figure is the journal's
    side, table = _size_cells(c, s.name)
    share = QTY * ENTRY / 75_000.0  # 8%: the order's quantity at the close it decided at, over its fund equity
    for cell in (side, table):
        assert cell.startswith(f"Position value: {share:.0%} of fund equity (share of fund {share:.2f}×)"), cell
        assert "33%" not in cell
        assert "room T1 allows" not in cell and "if the stop is hit" not in cell  # not journaled in Head 4 (B-24)
    xs, _ = _summaries(store)  # the margin leverage is the position's own, as the position card shows it
    pos = trading.book_positions(store, xs)["rows"][0]
    assert f"margin leverage {pos['leverage']:.2f}×" in side and f"margin leverage {pos['leverage']:.2f}×" in table


def test_fund_held_an_entry_journaled_without_its_fund_equity_shows_no_size_figure(c, store):  # noqa: F811
    _hold(store)
    s = _journaled_long(store, sized=False)
    for cell in _size_cells(c, s.name):
        assert "33%" not in cell and "Position value" not in cell and "isn't in its entry's record" in cell, cell


def test_not_held_the_position_size_reads_as_before(c, store):  # noqa: F811
    s = _long(store, "own-long", balance=10_000)
    side, table = _size_cells(c, s.name)
    assert side.startswith("33% of the fund") and table == "33% of the fund"


def test_the_halts_drawdown_is_never_negative_and_unusable_figures_read_as_not_marked(c, store):  # noqa: F811
    """CR's FOLLOW-UP 2: a book above its halt reference reads 0, as book_breach measures from the higher of the two;
    a reference or book at or below 0 is no figure, never a page error."""
    from sleeve_fund.dashboard import riskops
    from sleeve_fund.paper.portfolio_gate import PaperGate

    _hold(store)
    _long(store)
    _mark(store, 100_000)
    ledger = PaperGate(store).ledger
    st = ledger.state()
    ledger.set_state(replace(st, equity=Decimal(101_000), hwm=Decimal(101_000), halt_reference=Decimal(99_000)))
    assert riskops.fund_drawdown(store) == 0.0
    for bad in ({"halt_reference": Decimal(0), "hwm": Decimal(0)}, {"equity": Decimal(0)}, {"equity": None, "mark_ts": None, "hwm": None, "halt_reference": None,
                                                                                    "day": None, "day_start_equity": None}):
        ledger.set_state(replace(st, **bad))
        assert riskops.fund_drawdown(store) is None, bad
        words, _ = _words(c, "/")
        assert "Drawdown from peak –" in words, bad


def test_the_headline_measures_from_the_halts_reference_not_the_days_start(c, store):  # noqa: F811
    """CR MUST M1 on 6b1324fe: a past high-water mark of 101,000 above today's start of 98,000, the book at 99,000 (a
    small gain today, still under the peak). The headline is 1 - book / reference, 1.98%, the figure book_breach halts
    at; from the day's start it would read 0."""
    from sleeve_fund.paper.portfolio_gate import PaperGate
    from sleeve_fund.portfolio.limits import book_breach
    from sleeve_fund.risk import PORTFOLIO

    _hold(store)
    _long(store)
    _mark(store, 99_000, hwm=101_000)
    ledger = PaperGate(store).ledger
    ledger.set_state(replace(ledger.state(), day_start_equity=Decimal(98_000)))
    st = ledger.state()
    assert st.reference() > st.day_start_equity and st.equity > st.day_start_equity
    words, _ = _words(c, "/")
    shown = Decimal(re.search(r"Drawdown from peak (\d+\.\d\d)%", words).group(1)) / 100
    assert shown == round(1 - st.equity / st.reference(), 4) == Decimal("0.0198")
    halt = replace(PORTFOLIO, drawdown=float(shown), daily_loss=None)
    assert book_breach(halt, st.equity, st.reference(), st.day_start_equity).action == "halt"
    assert book_breach(replace(halt, drawdown=float(shown + Decimal("0.0001"))), st.equity, st.reference(),
                       st.day_start_equity) is None


def test_after_a_rebase_the_headline_says_since_when_and_the_all_time_peak_shows(c, store):  # noqa: F811
    """PAGE-DD-REBASE (Advisor, 20 Oct, Head 5): once a brake switched back on (B-31) or a Resume has re-based the
    halt's reference below the all-time peak, the headline reads "Drawdown since re-base at <time> UK: x% (halt at
    15%)", the gate's own figure, with a visible "From all-time peak: y%", (peak - book) / peak."""
    from datetime import UTC, datetime

    from test_fe_b20_fund_held_wording import OLD_RULE
    from test_portfolio_settings import uk_label

    from sleeve_fund.paper.portfolio_gate import PaperGate

    _hold(store)
    _long(store)
    _mark(store, 99_000, hwm=101_000)
    ledger = PaperGate(store).ledger
    ledger.set_state(replace(ledger.state(), halt_reference=Decimal(100_000)))  # re-based at 100,000, then 99,000
    at = datetime(2026, 10, 20, 20, 15, tzinfo=UTC)
    store.event(None, "info", "portfolio_brake_rebased", "T5b Drawdown halt re-based (compliance tests v2, QA)", ts=at)
    st = ledger.state()
    for path in ("/", "/risk"):
        words, _ = _words(c, path)
        assert f"Drawdown since re-base at {uk_label(at)}: 1.00% (halt at 15%)" in words, (path, words[:700])
        assert round(1 - st.equity / st.reference(), 4) == Decimal("0.0100")  # the gate's own figure
        assert f"From all-time peak: {(101_000 - 99_000) / 101_000:.2%}" in words, path  # 1.98%
        assert "Drawdown from peak" not in words, path
        assert [w for w in OLD_RULE if re.search(w, words)] == [], path
    ledger.set_state(replace(st, halt_reference=None))  # no re-base: as before
    words, _ = _words(c, "/")
    assert "Drawdown from peak 1.98% (halt at 15%)" in words and "From all-time peak" not in words


def test_after_the_gates_own_rebase_the_headline_measures_from_the_book_then(c, store):  # noqa: F811
    """PAGE-DD-REBASE on B-31's own re-base (gate.rebase_brakes, a drawdown brake switched back on): the halt now
    measures from the book at 99,000, so a later mark of 98,500 reads 0.51% since the re-base and 2.48% from the
    all-time peak of 101,000."""
    from sleeve_fund.paper.portfolio_gate import PaperGate
    from sleeve_fund.portfolio.gate import rebase_brakes

    _hold(store)
    _long(store)
    _mark(store, 99_000, hwm=101_000)
    ledger = PaperGate(store).ledger
    _, words = rebase_brakes(ledger, drawdown=True, day=False)
    for w in words:  # as Store.save_compliance journals them
        store.event(None, "info", "portfolio_brake_rebased", w)
    _mark(store, 98_500)
    st = ledger.state()
    words, _ = _words(c, "/")
    shown = re.search(r"Drawdown since re-base at .{5,16} UK: (\d+\.\d\d)% \(halt at 15%\)", words)
    assert shown, re.search(r"Drawdown.{0,120}", words).group(0)
    assert shown and Decimal(shown.group(1)) / 100 == round(1 - st.equity / st.reference(), 4) == Decimal("0.0051")
    assert f"From all-time peak: {(101_000 - 98_500) / 101_000:.2%}" in words  # 2.48%


def test_back_at_the_peak_after_a_rebase_the_headline_reads_from_peak_again(c, store, monkeypatch):  # noqa: F811
    """CR MUST M1 on PAGE-DD-REBASE: the label switches back once the fund is back at its all-time peak. Through the
    ledger (B-31's rebase_brakes, then a mark at the old peak) and, since the ledger then stores no separate
    reference, on a state whose reference equals the peak, which is no re-base."""
    from sleeve_fund.dashboard import riskops
    from sleeve_fund.paper.portfolio_gate import PaperGate
    from sleeve_fund.portfolio.gate import rebase_brakes

    _hold(store)
    _long(store)
    _mark(store, 99_000, hwm=101_000)
    ledger = PaperGate(store).ledger
    rebase_brakes(ledger, drawdown=True, day=False)
    store.event(None, "info", "portfolio_brake_rebased", "T5b Drawdown halt re-based (QA)")
    _mark(store, 101_000)
    words, _ = _words(c, "/")
    assert "Drawdown from peak 0.00% (halt at 15%)" in words, re.search(r"Drawdown.{0,120}", words).group(0)
    assert "since re-base" not in words and "From all-time peak" not in words
    at_peak = replace(ledger.state(), equity=Decimal(100_500), hwm=Decimal(101_000), halt_reference=Decimal(101_000))
    monkeypatch.setattr(type(ledger), "state", lambda self: at_peak)
    view = riskops.fund_drawdown_view(store)
    assert view["rebased"] is False and view["peak_drawdown"] is None and view["drawdown"] == round(1 - 100_500 / 101_000, 4)
