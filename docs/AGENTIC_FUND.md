# Agentic fund: technical, strategy and fundamental scanners

`backend/quantfund/fund/` turns the three existing scanners into agents that hand ranked signals
to a portfolio and risk agent. It is **signal-only**: no code here places, changes or cancels an
order or signs in to a broker. Orders are placed by hand.

## Agents

| Agent | Source scanner | What it outputs |
|---|---|---|
| `TechnicalScannerAgent` | EGX Winning Scanner v6, with the v7 stop and sizing rules | EGX volume-spike entries at the close, with stop |
| `StrategyScannerAgent` | Strategy scanner: BB-8 EGX consolidation breakout, US Connors RSI(2) | BB-8 buy-stops for the next session; RSI(2) entries at the close |
| `FundamentalAgent` | 29-strategy fundamental ranker (6 groups) | Score, rank and Buy / Watch / DontBuy per EGX stock |
| `PortfolioRiskAgent` | new | At most 3 positions, own cash only, equal slots, size capped at 10 % of 20-day traded value, stops when the 50 free orders a month are used |
| `FundCoordinator` | new | Runs all four, tags each signal with its fundamental label, ranks v7 > BB-8 > RSI(2) |

Each agent returns the platform's standard envelope with `execution_authority: "none"`.

Not ported: US-QM (Qullamaggie) and US-LUK (Martin Luk) need 30-minute bars for their
entry and stop, so daily bars would overstate them. BB-8's pyramid adds are not modelled.

## Daily use

```bash
python -m quantfund.fund.cli fetch --market indices --out data/indices
python -m quantfund.fund.cli fetch --market egx --out data/egx
python -m quantfund.fund.cli scan --egx data/egx --indices data/indices \
    --fundamentals Strategies.xlsx --held COMI,ETEL --capital 150000 --orders-used 12
```

`scan` prints today's candidates and a suggested set of entries (cash and shares per slot).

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
- Fills at the close assume the close was tradable; thin EGX names can move against you.
- A few months of unseen data cannot prove an edge. Treat the post-freeze numbers as the test
  and everything else as the design sample.
