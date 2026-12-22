# Family H combination: H7's short side with H1's time stop and P1's short-side break filter (22 Dec 2026, HoE; Advisor ruling 18 Nov 17:38 UK)

Item 9 of the family H improve round (configs/studies/family-h-improve-list.md), built after rows 1 to 8 by the fixed
rule and ruled on by the Advisor on 18 Nov at 17:38 UK. It is the slot pre-registered as try 24. The definition is the
Researcher's file, byte for byte (configs/definitions/variants/qrhc_trend_pullback_combination.toml). It runs only on
the engine with the exit-delay fix (#374). The H0 re-run on that engine left every H0 trade unchanged, within the
Advisor's gate. Backtest studies only: no fund, Strategy, demo or paper change. Dispatched with
`--pair BTC/USDT,ETH/USDT,SOL/USDT`.

Independence rule (Advisor 16 Nov): the parts were chosen after seeing the test months, so the test window can only
kill the combination, never validate it. Clearing the test-window bar makes it "candidate (test window not
independent)". Validation is on the sealed months, opened once by one frozen H version under the seal rule.

## Common settings

The same as the family H improve list.

- **Instrument:** BTC, ETH and SOL perpetuals as one basket (`market = "perp"`, short only by its definition), on the
  stored history. No other asset.
- **Fees per side:** 0% and 0.055% (VIP 0 perpetual taker), ladder to 2x. Market orders only. Half the measured spread
  on top, as studies charge it.
- **Holdout:** sealed, 2026-05-01 to 2026-10-30. `--use-holdout` is never passed on this list.
- **Walk-forward:** train 366 days (2024, fits nothing: settings are fixed), test 485 days (2025-01-01 to 2026-04-30).
- **Warm-up:** inside the train year, as H0 (201 days for the daily SMA(200) gate).
- **Risk:** risk profile "none" (research: 1x, uncapped and unguarded).
- **Fund guards:** off
- **Count:** a counted family B try. The stated prior is family B's 29 tries before this row, so it prints as family B
  try 30 (pre-registered as slot 24). The deflated Sharpe uses the larger N (Advisor: max of stated and register).
- **Round:** h-improve
- **Budget per family:** 12 tries
- **Family B:** rows 1
- **Prior tries, family B:** 29

## Pinned dates

Every row reads these days only, whatever day it runs (B-37). UTC calendar days; the decision candles close on them.

- **Data start:** 2024-01-01
- **Research end:** 2026-04-30
- **Holdout:** 2026-05-01 to 2026-10-30

| Fold | Train start | Test start | Test end |
| --- | --- | --- | --- |
| 1 | 2024-01-01 | 2025-01-01 | 2026-04-30 |

## Studies (definition in configs/definitions/variants/)

| # | Definition | Idea family | Decision candle |
|---|---|---|---|
| 1 | qrhc_trend_pullback_combination | H item 9, the combination: H7 short only, H1 6-candle time stop, P1 short-side break filter | 4h |

The sheet carries the PM's risk/reward lines, gross and net: win rate, average win, average loss, break-even win rate,
and exits by reason. Keep rule, against H0: return a year and return over worst drop both rise, and random entry doesn't
worsen. No PASS or "edge found" wording.
