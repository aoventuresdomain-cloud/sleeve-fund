# Family H combination: the engine gate before the seal, not a try (2 Jan 2027, HoE; Advisor ruling 2 Jan)

Purpose: the Advisor's engine gate before the seal opens. The kept combination
(configs/definitions/variants/qrhc_trend_pullback_combination.toml) re-run once at #381's merge commit on the kept
list's settings and pinned dates, so its trades file can be compared byte for byte with the kept run's
(20261223-104705). The seal and the 2020-23 check then pin to that commit. **Diagnostic only, never a try**, with the
holdout sealed. Backtest studies only: no fund, Strategy, demo or paper change. Dispatched with
`--pair BTC/USDT,ETH/USDT,SOL/USDT`.

Why "Size scale: 1": a size scale is how a list marks a confirming run that records no try (basket_run.py), as the H0
gate did. With fund guards off and a scale of 1 every leg's account holds its full even third and the fund keeps no idle
cash, so the run's legs, sizes and book are those of the kept unguarded verdict run.

## Common settings

- **Instrument:** BTC, ETH and SOL perpetuals as one basket (`market = "perp"`, short only by its definition), on the
  stored history. No other asset.
- **Fees per side:** 0% and 0.055% (VIP 0 perpetual taker), ladder to 2x. Market orders only. Half the measured spread
  on top, as studies charge it.
- **Holdout:** sealed, 2026-05-01 to 2026-10-30. `--use-holdout` is never passed, and the runner refuses it for a
  confirming run.
- **Walk-forward:** train 366 days (2024, fits nothing: settings are fixed), test 485 days (2025-01-01 to 2026-04-30).
- **Risk:** risk profile "none" (research: 1x, uncapped and unguarded).
- **Fund guards:** off
- **Size scale:** 1
- **Count:** not a new try: a confirming run of the kept settings, already counted, for the engine gate only.

## Pinned dates

The kept list's, byte for byte. UTC calendar days; the decision candles close on them.

- **Data start:** 2024-01-01
- **Research end:** 2026-04-30
- **Holdout:** 2026-05-01 to 2026-10-30

| Fold | Train start | Test start | Test end |
| --- | --- | --- | --- |
| 1 | 2024-01-01 | 2025-01-01 | 2026-04-30 |

## Studies (definition in configs/definitions/variants/)

| # | Definition | Idea family | Decision candle |
|---|---|---|---|
| 1 | qrhc_trend_pullback_combination | H item 9, the kept combination: its engine gate re-run | 4h |

## Checks

1. The dry run must read "not new tries"; if it shows a count, nothing runs.
2. Gate (Advisor 2 Jan): the base run's trades file byte-identical to 20261223-104705's. Any difference stops the seal.
