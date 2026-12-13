# Agentic fund: technical, strategy and fundamental scanners

`backend/quantfund/fund/` turns the three existing scanners into agents that hand ranked signals
to a portfolio and risk agent. It is **signal-only**: no code here places, changes or cancels an
order or signs in to a broker. Orders are placed by hand.

## Agents

| Agent | What it does |
|---|---|
| `RegimeAgent` | EGX market switch: EGX70 EWI above EMA20 and EMA50, and EGX30 20-day return above 0. Missing index data means OFF |
| `TechnicalScannerAgent` | EGX Winning Scanner v6 signal with the v7 stop: volume-spike entries at the close |
| `StrategyScannerAgent` | BB-8 EGX consolidation breakout (buy-stop for the next session) and US Connors RSI(2) |
| `MLFilterAgent` | Gradient-boosting win chance for each v7 signal, trained only on v7 trades that already closed (off by default; see below) |
| `FundamentalAgent` | 29-strategy ranker (Value, GARP, Quality, Strength, Growth, Classic) or the sheet's own labels |
| `ExitAgent` | For each held position: today's stop, the v7 trail (12 % below the high once +30 %), the 10-session exit, BB-8's session-5 and EMA10 exits, RSI(2)'s SMA5 exit |
| `RiskAgent` | At most 3 positions, own cash only, half size below -8 % drawdown, no entries below -15 %, keeps 2 of the 50 free monthly orders spare |
| `AllocationAgent` | Fills open slots from active strategies only, best first, each slot capped at 10 % of 20-day traded value and at the cash left |
| `ReportAgent` | The day's plan in markdown: exits first, then entries, then the watch list |
| `FundCoordinator` | Runs them in that order and tags every signal with its fundamental label |

Each agent returns the platform's standard envelope with `execution_authority: "none"`.

### Which strategies are active (`MIX` in `agents.py`)

A strategy is **active** (it can produce suggested buys) only where the cost-stressed backtest
showed it adds value. The others still run and appear on a **watch** list that is never sized.

| Part | Status | Evidence |
|---|---|---|
| EGX v7 | active | 37 % CAGR at 25 bps/side vs 27 % for EGX30, max drawdown -22 % vs -28 %; still 31 % at 75 bps; all 9 neighbouring threshold settings profitable |
| EGX BB-8 | watch | 13 % CAGR alone, and v7 + BB-8 made 24 % vs 37 % for v7 alone: it takes slots from better v7 trades |
| US RSI(2) | watch | -4 % CAGR at 10 bps/side while SPY made 12 % |
| ML filter | off | walk-forward on 555 v7 signals since Oct 2023, trained only on trades already closed: AUC 0.50 (no better than chance); keeping only p_win >= 0.5 cut the book from 225 % to 16 % CAGR over that period |
| Fundamental book | watch | the 15 Oct 2026 ranking, bought at the 18 Oct open and held to 13 Dec at 25 bps/side: Buy list -10.1 %, Watch -7.4 %, all 201 ranked -8.6 %, EGX30 -4.1 %; rank vs return Spearman -0.06. One snapshot in a falling market proves little either way, so labels are shown beside every signal but no sleeve is funded |

Not ported: US-QM (Qullamaggie) and US-LUK (Martin Luk) need 30-minute bars for their
entry and stop, so daily bars would overstate them. BB-8's pyramid adds are not modelled.
The exact rule filters from the earlier ML research (for example limits on a pullback-depth
ratio or a VCP score) are not used because their definitions are not in this repo.

## Daily use

```bash
python -m quantfund.fund.cli fetch --market indices --out data/indices
python -m quantfund.fund.cli fetch --market egx --out data/egx
python -m quantfund.fund.cli scan --egx data/egx --indices data/indices \
    --fundamentals Strategies.xlsx --positions positions.csv --capital 150000 --cash 50000 \
    --equity 152000 --equity-peak 160000 --orders-used 12 --report reports/plan.md
```

`positions.csv` has the columns `symbol,strategy,entry_date,entry_price` (optional `shares`,
`stop`). Keep it, the fundamentals file and the plan on your own computer, not in this public
repo. `pip install -e ".[ml]"` adds the ML filter.

## Backtest, and what it can and cannot show

```bash
python -m quantfund.fund.cli backtest --egx data/egx --us data/us --indices data/indices
```

The `Agentic fund backtest` GitHub Actions job runs the same thing on every pull request that
touches the fund code and writes the report to the job summary.

Built in:
- Signals use only the closed bar; buy-stops can only fill on the next bar, and are skipped
  if the stock opens more than 3 % above the pivot. Tests check that signals do not change
  when future bars are removed.
- Stops fill at the open on a gap down. A buy-stop that fills and hits its stop the same day
  is counted as stopped out.
- Costs on both sides: EGX 25 bps base, stressed at 50 and 75; US 10 bps, stressed at 25 and 50.
- Max 3 positions, no leverage, drawdown guard (half size below -8 %, 20-session pause below -15 %).
- Results by year and before / after the rules were frozen (about 2026-10-16). Only the bars
  after the freeze are truly unseen; earlier years are the data the rules were designed on.
- A walk-forward selector picks each quarter's variant from the previous 4 quarters only.
- A v7 threshold grid shows whether results hold up when the thresholds move a little.

Limits:
- The symbol lists are today's, so delisted losers are missing (survivorship bias).
- Fundamentals have no point-in-time history, so the fundamental agent is not in the backtest.
  `fundtest` checks one dated ranking forward instead (`--snapshot` file, `--asof` its date).
- Fills at the close assume the close was tradable; thin EGX names can move against you.
- A few months of unseen data cannot prove an edge. Treat the post-freeze numbers as the test
  and everything else as the design sample.
