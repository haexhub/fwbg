# FWBG — ML Trading Strategy Optimizer

FWBG is a machine-learning-based framework for walk-forward optimization of trading strategies. It finds optimal parameters (take-profit, stop-loss, confidence threshold) via nested cross-validation and verifies the statistical robustness of results through multiple overfitting tests.

The system is built on a **modular plugin architecture**: every pipeline phase — from indicators to exit strategies to risk management — is implemented as a swappable plugin. Custom plugins can be added without modifying the framework code.

---

## Why FWBG?

- **Plugin Architecture** — Indicators, preprocessors, feature selectors, exit strategies, and risk managers are all plugins. Every phase can be extended or completely replaced with custom implementations.

- **Walk-Forward Validation** — Nested cross-validation with expanding windows, time-series purging (embargo), and sample weights. No lookahead bias by construction.

- **Overfitting Protection** — Three statistical tests verify every discovered strategy: Deflated Sharpe Ratio (multiple-testing correction), Probability of Backtest Overfitting (CSCV), Monte Carlo permutation tests.

- **Numba-Accelerated Simulation** — JIT-compiled trade simulation with parallel processing for fast grid-search runs.

- **Core + Optional Premium Package** — Open-source core indicators (trend, momentum, volatility). Additional plugins (regime detection, macro data, COT positioning, ATR-based exits, feature selection) come in an optional `fwbg-premium` package that is installed separately; fwbg runs without it and picks it up automatically via the `fwbg.plugin_packages` entry point when present.

- **Live-Trading Ready** — Broker adapter system for live execution (IG Markets etc.).

---

## Quick Start

### Installation

```bash
git clone https://github.com/haexhub/fwbg.git
cd fwbg
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Optional: the separately installed fwbg-premium plugin package is discovered
# automatically via the `fwbg.plugin_packages` entry point once it is installed
# into the same environment (pip install -e <path to the fwbg-premium checkout>)
```

### Research before execution

Check the private register with `fwbg research list` and `fwbg research show`.
Before trying a new rule, record the event, direction, horizon, reference and
decision criterion on a card. For a range break on a timestamped OHLC file,
choose parameters in advance. Reports are grouped by card and trial ID.

```bash
fwbg analyze "$ASSET_FILE" --event-lookback 20 --max-bars 12 --near-atr 0.1 \
  --stop-atr 1 --target-atr 2 --research-id "$CARD" --note "$NOTE" \
  --output-dir "$REPORT_DIR"
```

The `.events.json` report measures the close against the preceding range.
A strict break is a signal. A touch or a miss within the band is a separate
observation. Moves start at the next open and use ATR(14) at the signal.
The reference includes **all** eligible windows, including the signals.
Windows may overlap. The optional stop and target use the fixed-barrier
engine without costs. Only stops with a later bar count as observable.
A later target touch alone cannot establish that widening a stop improves P&L.

For performance, use the registered strategy or portfolio runner with
`--research-id` and `--note`. Supply `--reason` on a repeat. Legacy studies
must migrate signal generation to shared inputs or plugins. Independent
metrics and holdout imports through `register_trial` are rejected. Historical
records remain unchanged.

### Optimizer

```bash
fwbg --assets EURUSD
fwbg --strategy-file strategies/exploration.json --assets EURUSD
fwbg --assets EURUSD,GBPUSD,USDJPY
fwbg --strategy-file strategies/exploration.json --asset-classes FOREX
OPTIMIZER_LOG=2 fwbg --assets EURUSD
```

### Monthly portfolio research

Test a ten-month trend filter against static allocation, equity buy-and-hold and
cash with daily portfolio valuation, next-session execution, EUR total-return
data and explicit transaction costs. Uninvested cash earns 0%. Each run also
uses FWBG's Monte Carlo/Sharpe routines and chronological robustness checks:

```bash
fwbg portfolio download-example --output data/portfolio_example --end 2026-01-01
fwbg portfolio run --config examples/portfolio/trend_10m.json
fwbg portfolio search --protocol examples/portfolio/search_v1.json --output test_results/portfolio/search_v1
```

The optional downloader uses `yfinance` (included in `fwbg[ig]`) and ECB data.
See [portfolio research documentation](docs/portfolio-backtest.md) for the frozen
experiment, input format, cost stress test and data/model limitations.
The predeclared search compares seven fixed rules at three cost levels, with
native PBO and a Holm correction across all candidates. Cash earns zero in every run.

For daily RSI pullbacks, breakouts and EMA pullbacks, see the
[entry/exit study](docs/swing-study.md). It compares 1x/1.5x exposure on eight
Dukascopy markets, including transaction costs, borrowing costs and all failed
trials. The report distinguishes numerical return targets from statistical validation.

### API Server

```bash
# Local development on loopback:
FWBG_ALLOW_UNAUTHENTICATED_API=1 uvicorn fwbg.api:app --host 127.0.0.1 --port 8420 --reload

# Networked / production (binding 0.0.0.0):
FWBG_API_KEY=$(openssl rand -hex 32) uvicorn fwbg.api:app --host 0.0.0.0 --port 8420
```

The API exposes mutating endpoints (optimizer runs, strategy CRUD, plugin
registration), so it **fails closed**: startup aborts unless either
`FWBG_API_KEY` is set (X-API-Key enforced on every `/api` request) or
`FWBG_ALLOW_UNAUTHENTICATED_API=1` is explicitly set for local-only use. Always
set `FWBG_API_KEY` when binding to `0.0.0.0`. Clients (fwbg-agents) send the
same key via the `X-API-Key` header. Every route except `/docs`, `/redoc` and
`/openapi.json` requires the key; CORS preflights are answered before the key
check. `docker-compose.yml` has no unauthenticated mode and refuses to start
without `FWBG_API_KEY` (see `.env.example`).

`POST /api/plugins` imports and executes uploaded Python in the API process and
stores it where the bot loads it, so it is disabled (403) unless the server sets
`FWBG_ALLOW_PLUGIN_UPLOAD=1`. Secrets in datasource configs (`api_key`,
credentials in `connection_string`, sensitive headers) are returned masked as
`********`; sending the mask back in a `PUT` keeps the stored value.

Interactive docs available at `http://localhost:8420/docs` after startup.

**Environment variables:**

| Variable | Default | Description |
|----------|---------|-------------|
| `FWBG_STRATEGIES_DIR` | `strategies/configs` | Strategy JSON directory |
| `FWBG_TEST_RESULTS_DIR` | `test_results` | Results directory |
| `FWBG_API_KEY` | _(unset)_ | Required unless dev bypass is set; enforced as `X-API-Key` on `/api`. |
| `FWBG_ALLOW_UNAUTHENTICATED_API` | _(unset)_ | Set to `1` for local-only dev to run without a key. Not used by `docker-compose.yml`. |
| `FWBG_ALLOW_PLUGIN_UPLOAD` | _(unset)_ | Set to `1` to enable `POST /api/plugins` (executes uploaded code). Off by default. |
| `FWBG_MAX_CONCURRENT_RUNS` | `1` | Concurrent backtest subprocesses. Raise only with enough RAM/CPU and callers that tolerate parallel runs; fwbg-agents expects `429` when the slot is busy and waits. |

**Endpoints:**

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/strategies` | List all strategies |
| `GET/POST/PUT/DELETE` | `/api/strategies/{name}` | Strategy CRUD |
| `POST` | `/api/runs/start` | Start an optimization run |
| `GET` | `/api/runs` | List all runs |
| `GET` | `/api/runs/{run_id}` | Run details & results |
| `GET` | `/api/runs/{run_id}/progress` | Live progress |
| `GET` | `/api/runs/{run_id}/logs` | Run logs |
| `POST` | `/api/runs/{run_id}/cancel` | Cancel a run |
| `GET` | `/api/plugins` | List all plugins |
| `GET` | `/api/plugins/{fqn}` | Plugin details |
| `GET` | `/api/chart/ohlcv` | OHLCV chart data |
| `POST` | `/api/chart/indicator` | Compute indicator on data |
| `GET/POST/DELETE` | `/api/datasources` | Data source management |

### Trading Bot

```bash
python -m bots.ig                  # Streaming mode
python -m bots.ig --no-streaming   # Polling mode
```

---

## Architecture

FWBG processes data through a plugin pipeline with defined phases:

```
DATA_LOADING → PREPROCESSING → INDICATORS → FEATURE_SELECTION
    → EXIT_STRATEGIES → RISK_MANAGEMENT → MODEL → VALIDATION
```

Each phase can contain any number of plugins. The `PipelineRunner` orchestrates execution in the correct order, resolves dependencies, and merges parameters.

**Detailed architecture documentation:** [docs/architecture.md](docs/architecture.md)

---

## Pipeline Phases

| # | Phase | Purpose | Documentation |
|---|-------|---------|---------------|
| 1 | Data Loading | Load external data (macro, COT) | [docs/phases/1-data-loading.md](docs/phases/1-data-loading.md) |
| 2 | Preprocessing | Stationarity transformations | [docs/phases/2-preprocessing.md](docs/phases/2-preprocessing.md) |
| 3 | Indicators | Compute technical features | [docs/phases/3-indicators.md](docs/phases/3-indicators.md) |
| 4 | Feature Selection | Select relevant features | [docs/phases/4-feature-selection.md](docs/phases/4-feature-selection.md) |
| 5 | Exit Strategies | TP/SL computation (fixed, ATR) | [docs/phases/5-exit-strategies.md](docs/phases/5-exit-strategies.md) |
| 6 | Risk Management | Position sizing (Kelly, vol-targeted) | [docs/phases/6-risk-management.md](docs/phases/6-risk-management.md) |
| 7 | Validation | Walk-forward CV, overfitting tests | [docs/phases/7-validation.md](docs/phases/7-validation.md) |

---

## CLI Reference

| Option | Description | Example |
|--------|-------------|---------|
| `--assets` | Comma-separated asset list | `--assets EURUSD,GBPUSD` |
| `--strategy-file` | Path to strategy JSON | `--strategy-file strategies/exploration.json` |
| `--asset-classes` | Filter by asset class | `--asset-classes FOREX` |
| `--timeframe` | Override timeframe | `--timeframe H4` |
| `--tags` | Filter runs by tags | `--tags baseline` |
| `--list` | Show all existing runs | `--list` |
| `--compare` | Compare runs | `--compare RUN1 RUN2` |
| `--load` | Show run details | `--load RUN_ID` |
| `--reverse-worst` | Reverse worst strategies | `--reverse-worst RUN_ID` |
| `--no-save` | Don't save results | `--no-save` |
| `--cpu` | Max CPU utilization (0.0-1.0) | `--cpu 0.8` |
| `--ram-reserve` | Min free RAM fraction | `--ram-reserve 0.25` |
| `--ram-per-worker` | RAM per worker in GB | `--ram-per-worker 4.0` |

---

## Strategy Configuration

Strategies are configured in JSON files under `strategies/`:

```json
{
  "name": "My Strategy",
  "pipeline": {
    "indicators": [
      {"name": "trend", "params": {"adx_periods": [7, 14, 21]}},
      {"name": "momentum", "params": {}}
    ],
    "feature_selection": [
      {"name": "stability", "params": {"n_bootstrap": 7, "threshold": 0.6}},
      {"name": "correlation_filter", "params": {"max_correlation": 0.7, "max_features": 20}}
    ]
  },
  "exit_strategy": "fixed",
  "grids": {
    "FOREX": {"tp": [10, 20, 30], "sl": [20, 30], "ct": [0.5, 0.55, 0.6]}
  },
  "validation": {"folds": 8, "n_inner_folds": 3, "embargo_bars": 100}
}
```

**Full parameter reference:** [strategies/README.md](strategies/README.md)

---

## Results

Optimization results are stored in `test_results/<timestamp>/`:

```
test_results/20260201_103045_abc123/
├── results.json           # All results
├── summary.txt            # Summary
└── EURUSD/
    └── best_candidate.json
```

| Status | Meaning |
|--------|---------|
| `significant` | Statistically significant edge found |
| `not_significant` | No edge (p-value >= 0.05) |
| `no_candidates` | No valid candidates |

Details on statistical tests: [docs/phases/7-validation.md](docs/phases/7-validation.md)

---

## Project Structure

```
fwbg/
├── src/fwbg/
│   ├── plugins/                  # Plugin system
│   │   ├── fwbg-core/            # Core plugins (free)
│   │   │   ├── indicators/       # trend, momentum, volatility, price_action, time_season, fair_value_gap, cusum_events, calendar_events, fractal_dimension, wavelets, autoencoder_features, topological_features, adversarial_validation
│   │   │   ├── exit_strategies/  # fixed
│   │   │   └── risk_management/  # kelly, vol_targeted_kelly
│   │   └── *.py                  # Plugin base classes
│   ├── core/                     # Config, registry, context, data sources
│   ├── pipeline/                 # Plugin runner & pipeline system
│   ├── optimization/             # Walk-forward CV, grid search, targets
│   ├── simulation/               # Numba-based trade simulation
│   ├── data/                     # Data sources, loader, asset definitions
│   ├── results/                  # Result storage & plotting
│   ├── cli/                      # Command-line interface
│   └── adapters/                 # Broker & data source adapters
│
├── packages/
│   ├── fwbg-sdk/                 # Plugin base classes, types, enums
│   ├── fwbg-broker-ig/           # IG Markets broker adapter
│   ├── fwbg-broker-template/     # Template for new broker adapters
│   └── fwbg-mcp/                 # MCP server
│
│   (The optional fwbg-premium plugin package is installed separately.)
│
├── strategies/                   # Strategy configurations (JSON)
├── data/                         # Historical data (CSV)
└── test_results/                 # Optimization results
```

---

## Documentation

### Operations
- [Deployment](docs/deployment.md) — Container user, volume ownership, plugin upload flag

### Architecture & Plugin System
- [Architecture & Plugin System](docs/architecture.md) — Plugin lifecycle, discovery, naming, PipelineRunner
- [Plugin Development Guide](docs/plugin-development.md) — Creating custom plugins

### Pipeline Phases
- [Phase 1: Data Loading](docs/phases/1-data-loading.md) — External data, data sources
- [Phase 2: Preprocessing](docs/phases/2-preprocessing.md) — Stationarity transformations
- [Phase 3: Indicators](docs/phases/3-indicators.md) — Technical features, shift_features, safe_divide
- [Phase 4: Feature Selection](docs/phases/4-feature-selection.md) — Boruta, stability selection, correlation filter
- [Phase 5: Exit Strategies](docs/phases/5-exit-strategies.md) — Fixed, ATR-based
- [Phase 6: Risk Management](docs/phases/6-risk-management.md) — Kelly, vol-targeted Kelly
- [Phase 7: Validation](docs/phases/7-validation.md) — Walk-forward CV, DSR, PBO, Monte Carlo

### References
- [Strategy Configuration](strategies/README.md) — Full JSON reference
- [Feature Catalog](docs/FEATURES.md) — All available indicators & features
- [Adapter System](docs/ADAPTERS.md) — Broker & data source adapters
- [Robust Validation Guide](docs/ROBUST_VALIDATION_GUIDE.md) — Sample bias detection
- [Live Bias Detection](docs/LIVE_BIAS_DETECTION.md) — Real-time bias checks

---

## Requirements

- Python 3.10+
- 16GB+ RAM (for optimizer)

---

## License

Proprietary - Internal use only.
