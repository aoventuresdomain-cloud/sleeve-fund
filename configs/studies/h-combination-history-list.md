# Family H combination: the 2020-23 history check, run once (Advisor 23 Dec 2026 and 1 Jan 2027)

The kept combination (configs/studies/h-combination-list.md, row 1, family B try 30) on 2020 to 2023, once, after its
seal. A note on the kept try, never a new try: the basket's trials row is the kept try's, as its key holds no dates.
The definition is the Researcher's file, byte for byte (configs/definitions/variants/qrhc_trend_pullback_combination.toml);
the run is refused if its SHA-256 differs from the kept one below. Backtest study only: no fund, Strategy, demo or paper
change. Dispatched with `--pair BTC/USDT,ETH/USDT,SOL/USDT` and the study workflow's one-shot switch.

A lock is written before anything is read, as the seal's. It runs only after the seal list's run is done.

The sheet's own lines give the reported figures: the net at the venue's fees, the random-entry percentile, the largest
asset's share with the over-80% one-asset flag, and the BTC and ETH only re-run's net and random entry (Without SOL).
Its one-shot section adds the route (unguarded), each asset's coverage, and 2021, 2022 and 2023 apart.

## Common settings

The same as the combination list, on earlier dates. The holdout after them is never opened here.

- **Instrument:** BTC, ETH and SOL perpetuals as one basket (`market = "perp"`, short only by its definition), on the
  stored history. No other asset.
- **Fees per side:** 0% and 0.055% (VIP 0 perpetual taker), ladder to 2x. Market orders only. Half the measured spread
  on top, as studies charge it.
- **Walk-forward:** train 206 days (fits nothing: settings are fixed; it holds the 201-day warm-up), test 961 days
  (2021-05-15 to 2023-12-31).
- **Risk:** risk profile "none" (research: 1x, uncapped and unguarded).
- **Fund guards:** off
- **One shot:** history of row 1
- **Kept definition SHA-256:** 87d851f87d810cbe8a99b05b50034d779b4f2a3a5f36db3b3e077c0f9d824339
- **After:** h-combination-seal-list.md
- **Registered before the run:** hard fail if the net at the venue's fees is below 0 or the random-entry percentile is below 90%; no re-spec after it. It counts as evidence beyond SOL only if it passes with the SOL share under 80% and the BTC and ETH only random entry at or above 90%; otherwise it goes to the PM as a SOL-led candidate.

## Pinned dates

UTC calendar days; the decision candles close on them. The data start is the V5 basket lists' (2020-10-21), which
the stored history already served for all three.

- **Data start:** 2020-10-21
- **Research end:** 2023-12-31
- **Holdout:** 2024-01-01 to 2024-06-30

| Fold | Train start | Test start | Test end |
| --- | --- | --- | --- |
| 1 | 2020-10-21 | 2021-05-15 | 2023-12-31 |

## Studies (definition in configs/definitions/variants/)

| # | Definition | Idea family | Decision candle |
|---|---|---|---|
| 1 | qrhc_trend_pullback_combination | H item 9, the kept combination: its 2020-23 history check | 4h |
