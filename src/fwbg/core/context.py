"""
SimulationContext - Kontext-Objekt für Trade-Simulationen.

Wird durch den gesamten Simulationsprozess gereicht und enthält alle
Parameter die für eine einzelne Asset-Optimierung benötigt werden.
"""

from dataclasses import dataclass, field
from typing import List, Optional, TYPE_CHECKING

from fwbg.data.trading_hours import TradingHours, resolve_entry_hours

from .columns import EXIT_COLUMN_PARAMS
from .config import DEFAULT_RUN_SEED

if TYPE_CHECKING:
    from fwbg.data.spreads import SpreadProfile

    from .config import StrategyConfig, RegimeFilterGridConfig, ExitStrategyConfig


@dataclass
class TradeParams:
    """
    Parameter für eine einzelne Trade-Konfiguration.

    Wird durch Grid-Search iteriert und an Simulationsfunktionen übergeben.
    """

    tp: float  # Take-Profit (ATR-Multiplikator)
    sl: float  # Stop-Loss (ATR-Multiplikator)
    ct: float = 0.5  # Confidence Threshold
    timeout_bars: Optional[int] = None  # Time-based Exit

    @property
    def rrr(self) -> float:
        """Risk-Reward-Ratio."""
        return self.tp / self.sl if self.sl > 0 else 0


@dataclass
class SimulationContext:
    """
    Kontext für eine Asset-Optimierung.

    Dieses Objekt wird einmal pro Asset erstellt und durch alle
    Funktionen der Optimierungs-Pipeline gereicht.
    """

    # Asset-spezifisch
    symbol: str
    asset_class: str
    spread: float
    point: float
    currencies: List[str] = field(default_factory=list)

    # Measured spread per year and hour, charged per trade (fwbg.data.spreads).
    # ``spread`` stays the unit of pip-based distances and the fallback cost.
    spread_profile: Optional["SpreadProfile"] = None

    # Filter-Limits
    min_trades: int = 50
    min_rrr: float = 0.0

    # Exit strategies (each instance is an independent grid element)
    exit_strategies: List["ExitStrategyConfig"] = field(default_factory=list)

    # Per-combo fields (set by grid_search for each combo iteration)
    exit_strategy: str = "fixed"
    exit_params: dict = field(default_factory=dict)
    exit_modifier: Optional[str] = None
    exit_modifier_params: dict = field(default_factory=dict)
    entry_modifier: Optional[str] = None
    entry_modifier_params: dict = field(default_factory=dict)
    grid_ct: List[float] = field(default_factory=list)
    long_grid_ct: List[float] = None
    short_grid_ct: List[float] = None
    separate_long_short: bool = False

    # Trade-Richtungen
    long_enabled: bool = True
    short_enabled: bool = True

    # Features (from Pipeline)
    indicator_plugins: List[dict] = None  # List of {"name": ..., "params": ...}
    feature_selection_plugins: List[dict] = None  # List of {"name": ..., "params": ...}

    # Trade-Simulation
    max_trade_bars: int = None

    # Early Termination
    min_fold_stability: float = 0.5
    early_termination: bool = True
    first_fold_sanity_check: bool = True
    first_fold_min_win_rate: float = 0.25
    first_fold_min_pnl: float = -10.0
    first_fold_min_trades: int = 5

    # Minimum trades per CT in inner CV evaluation (evaluate_on_validation).
    # Default 10 ensures statistical significance.  Lower for rare-event signal
    # models where each inner fold may have few entry signals.
    min_eval_trades: int = 10

    # Model
    model_type: str = "xgboost"

    # Validation
    n_inner_folds: int = 5  # Anzahl Inner-Folds für Nested CV
    embargo_bars: int = 0  # Embargo-Gap zwischen Train/Test Folds (AFML Ch. 7)
    sample_weights: bool = False  # Uniqueness-basierte Sample Weights (AFML Ch. 4)
    early_pruning_enabled: bool = False
    early_pruning_keep_ratio: float = 0.5
    early_pruning_min_survivors: int = 10
    early_pruning_min_folds_before_pruning_ratio: float = 0.3
    probability_calibration: bool = False
    calibration_method: str = "isotonic"
    meta_labeling: bool = False

    # Run seed from StrategyConfig.seed. None = the built-in seeds (42), where a
    # model's own random_state or a selector's own seed parameter still wins; a
    # set value feeds every seeded component and overrides those.
    seed: Optional[int] = None

    # Model Hyperparameters (from StrategyConfig, merged with per-asset grid overrides)
    model_hyperparameters: dict = field(default_factory=dict)

    # Session boundaries for indicator calculation (Opening Range, PDH/PDL).
    session_start_hour: Optional[int] = None
    session_end_hour: Optional[int] = None

    # Separate exit session: when trades may be closed (TP/SL/timeout).
    # Defaults to session_start_hour/session_end_hour when not set.
    # Allows wider exit window (e.g., full CFD hours) while keeping
    # Opening Range / PDH/PDL calculation on exchange hours.
    exit_session_start_hour: Optional[int] = None
    exit_session_end_hour: Optional[int] = None

    # Required features: always included in feature selection, bypass selection plugins
    required_features: List[str] = field(default_factory=list)

    # Columns the exit strategies read by name (sl_dist_column, range_column,
    # sl_level_column): kept through the fold clean-up, not forced into the model
    exit_columns: List[str] = field(default_factory=list)

    # Overnight financing as a fraction p.a. of the entry price, per calendar night held
    financing_rate: float = 0.0

    # Time-based entry filters (from FilterConfig)
    allowed_hours: Optional[list] = None
    allowed_days: Optional[list] = None
    # filters.entry_hours resolved for this asset (fwbg.data.trading_hours.TradingHours)
    entry_hours: Optional["TradingHours"] = None

    # Signal rules for composed entry signals (from strategy config)
    signal_rules: Optional[dict] = None

    # Grid über Model-Hyperparameters: Liste von HP-Dicts zum Durchsuchen
    # [None] = nur ctx-Default verwenden; [dict1, dict2] = Grid über Model-HPs
    grid_model_hyperparameters: List[Optional[dict]] = field(
        default_factory=lambda: [None]
    )

    # Regime-Filter Grid (from optimization config)
    regime_filter_grid: "RegimeFilterGridConfig" = None

    # Preprocessing (from Pipeline)
    preprocessing_plugins: List[dict] = None  # List of {"name": ..., "params": ...}

    @property
    def run_seed(self) -> int:
        """The seed in effect: ``seed``, or DEFAULT_RUN_SEED when none is set."""
        return DEFAULT_RUN_SEED if self.seed is None else self.seed

    @classmethod
    def create(
        cls, asset: "AssetConfig", strategy: "StrategyConfig"
    ) -> "SimulationContext":
        """
        Erstellt SimulationContext aus Asset- und Strategy-Config.

        Args:
            asset: AssetConfig für das zu optimierende Asset
            strategy: StrategyConfig mit allen Strategie-Parametern
        """
        opt = strategy.optimization
        regime = opt.regime_filter_grid
        grid_model_hyperparameters = opt.model_hyperparameters_grid

        # Model hyperparameters from base model config
        model_hp = dict(strategy.model.hyperparameters)

        # Required features from base model config
        req_feats = list(strategy.model.required_features)

        exit_cols: List[str] = []
        for es in strategy.exit_strategies:
            for key in EXIT_COLUMN_PARAMS:
                val = es.params.get(key)
                for v in val if isinstance(val, list) else [val]:
                    if v and v not in exit_cols:
                        exit_cols.append(v)

        return cls(
            symbol=asset.symbol,
            asset_class=asset.asset_class,
            # Cost-stress runs scale the spread (slippage is derived as
            # spread * 0.5 everywhere, so both scale together).
            spread=asset.spread * strategy.cost_multiplier,
            point=asset.point,
            spread_profile=asset.spread_profile.scaled(strategy.cost_multiplier)
            if asset.spread_profile
            else None,
            currencies=asset.currencies,
            min_trades=strategy.filters.min_trades,
            min_eval_trades=strategy.filters.min_eval_trades,
            min_rrr=strategy.filters.min_rrr,
            max_trade_bars=None,
            # Exit strategies list (grid_search iterates over these)
            exit_strategies=strategy.exit_strategies,
            long_enabled=strategy.model.long_enabled,
            short_enabled=strategy.model.short_enabled,
            # Pipeline: Indicators
            indicator_plugins=strategy.get_indicators(),
            # Pipeline: Feature Selection (list of plugins, chained)
            feature_selection_plugins=strategy.get_feature_selection() or None,
            # Model type
            model_type=strategy.model.type,
            # Grid über Model-Hyperparameters (from optimization)
            grid_model_hyperparameters=grid_model_hyperparameters or [None],
            # Model Hyperparameters
            model_hyperparameters=model_hp,
            # Session boundaries (not derived from model HP; set externally if needed)
            session_start_hour=None,
            session_end_hour=None,
            exit_session_start_hour=None,
            exit_session_end_hour=None,
            required_features=req_feats,
            exit_columns=exit_cols,
            financing_rate=strategy.financing_pct / 100.0,
            # Time-based entry filters
            allowed_hours=strategy.filters.allowed_hours,
            allowed_days=strategy.filters.allowed_days,
            entry_hours=resolve_entry_hours(strategy.filters.entry_hours, asset.symbol),
            # Signal rules for composed entry signals
            signal_rules=getattr(strategy, "signal_rules", None),
            # Regime-Filter Grid (from optimization)
            regime_filter_grid=regime,
            # Pipeline: Preprocessing
            preprocessing_plugins=strategy.get_preprocessing(),
            # Validation
            n_inner_folds=strategy.validation.n_inner_folds,
            embargo_bars=strategy.validation.embargo_bars,
            sample_weights=strategy.validation.sample_weights,
            early_pruning_enabled=strategy.validation.early_pruning.enabled,
            early_pruning_keep_ratio=strategy.validation.early_pruning.keep_ratio,
            early_pruning_min_survivors=strategy.validation.early_pruning.min_survivors,
            early_pruning_min_folds_before_pruning_ratio=strategy.validation.early_pruning.min_folds_before_pruning_ratio,
            probability_calibration=strategy.validation.probability_calibration,
            calibration_method=strategy.validation.calibration_method,
            meta_labeling=strategy.validation.meta_labeling,
            seed=strategy.seed,
        )

    def total_grid_combinations(self) -> int:
        """Berechnet Gesamtzahl der Grid-Kombinationen."""
        n_model_hp = (
            len(self.grid_model_hyperparameters)
            if self.grid_model_hyperparameters
            else 1
        )
        n_exit = len(self.exit_strategies) if self.exit_strategies else 1
        return n_exit * n_model_hp


# Type hint import für AssetConfig
if TYPE_CHECKING:
    from ...optimizer.asset_config import AssetConfig
