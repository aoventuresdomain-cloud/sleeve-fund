# Family H combination: the seal, opened once (Advisor 1 Jan 2027)

The kept combination (configs/studies/h-combination-list.md, row 1, family B try 30) opens its sealed holdout once.
The Advisor kept it against H0 on 23 Dec 2026 and approved this seal rule on 1 Jan 2027. The definition is the
Researcher's file, byte for byte (configs/definitions/variants/qrhc_trend_pullback_combination.toml); the run is
refused if its SHA-256 differs from the kept one below. Backtest study only: no fund, Strategy, demo or paper change.
Dispatched with `--pair BTC/USDT,ETH/USDT,SOL/USDT` and the study workflow's one-shot switch.

A lock is written before anything is read: the definition hash, the engine and configs commits, the dataset and the
time. One shot: a second run is refused once a result has been written, and allowed again only when the job died
before writing one and before the holdout was claimed. Not a new try: the basket's trials row is the kept try's.

## Common settings

The same as the combination list, except the fund guards: the holdout is opened as one fund run at the venue's fees
(B38-PLAN), so this list runs with them on.

- **Instrument:** BTC, ETH and SOL perpetuals as one basket (`market = "perp"`, short only by its definition), on the
  stored history. No other asset.
- **Fees per side:** 0% and 0.055% (VIP 0 perpetual taker), ladder to 2x. Market orders only. Half the measured spread
  on top, as studies charge it.
- **Walk-forward:** train 366 days (2024, fits nothing: settings are fixed), test 485 days (2025-01-01 to 2026-04-30).
- **Risk:** risk profile "none" (research: 1x, uncapped).
- **Fund guards:** on (pinned in the lock with the holdout's own run: one fund run under the portfolio profile's guards)
- **One shot:** seal of row 1
- **Kept definition SHA-256:** 87d851f87d810cbe8a99b05b50034d779b4f2a3a5f36db3b3e077c0f9d824339
- **Registered before the run:** the seal fails if the holdout's net at the venue's fees is at or below 0; random entry below 90% on the holdout's days fails it only with at least 40 holdout trips, and with fewer it reads "passed, thin sample"; no re-spec after it, no comparison with the kept sheet, and the label stays "candidate (test window not independent)" until the history check is in.

## Pinned dates

The combination list's, byte for byte. UTC calendar days; the decision candles close on them.

- **Data start:** 2024-01-01
- **Research end:** 2026-04-30
- **Holdout:** 2026-05-01 to 2026-10-30

| Fold | Train start | Test start | Test end |
| --- | --- | --- | --- |
| 1 | 2024-01-01 | 2025-01-01 | 2026-04-30 |

## Studies (definition in configs/definitions/variants/)

| # | Definition | Idea family | Decision candle |
|---|---|---|---|
| 1 | qrhc_trend_pullback_combination | H item 9, the kept combination: its seal | 4h |
