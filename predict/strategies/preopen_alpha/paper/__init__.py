"""Compatibility re-exports for the split ``paper`` package."""

# Re-exported for test patch-target compatibility (``paper.asyncio.sleep`` etc.).
import asyncio  # noqa: F401
import time  # noqa: F401

from ....core.util import append_jsonl as _append_jsonl
from ....core.util import atomic_write_json as _atomic_write_json
from .constants import (
    BAR_5M_VOL_BUFFER,
    BAR_BUFFER_SIZE,
    BINANCE_FAPI_MARKET_WS,
    BINANCE_FAPI_PUBLIC_WS,
    BINANCE_FAPI_REST,
    BINANCE_REST,
    BINANCE_WS,
    CHAINLINK_TOPIC,
    CLOB_BOOK_URL,
    CLOB_WS,
    DEFAULT_DATA_DIR,
    GAMMA_MARKET_URL,
    LOG,
    PERP_BAR_BUFFER_SIZE,
    RTDS_WS,
    SYMBOL_META,
    TWAP60_TOPIC,
    _utc_iso,
)
from .decision import (
    DecisionMixin,
)
from .inplay_loop import (
    InPlayLoopMixin,
)
from .market import (
    BookTickerTracker,
    LiveBook,
    MarketMeta,
    PricePoint,
    _clob_microstructure_snapshot,
    _dual_l1_opposed,
    _early_window_confidence,
    _effective_prior_up,
    _effective_top_price,
    _has_kline_gap,
    _kline_row_to_dict,
    _parse_e18,
)
from .report import (
    main,
    print_report,
)
from .runner import (
    PreOpenPaperRunner,
)
from .settlement import (
    SettlementMixin,
)
from .status import (
    StatusMixin,
)
from .store import (
    PaperStore,
)

__all__ = [
    "_append_jsonl",
    "_atomic_write_json",
    "_utc_iso",
    "BAR_5M_VOL_BUFFER",
    "BAR_BUFFER_SIZE",
    "BINANCE_FAPI_MARKET_WS",
    "BINANCE_FAPI_PUBLIC_WS",
    "BINANCE_FAPI_REST",
    "BINANCE_REST",
    "BINANCE_WS",
    "BookTickerTracker",
    "CHAINLINK_TOPIC",
    "CLOB_BOOK_URL",
    "CLOB_WS",
    "DEFAULT_DATA_DIR",
    "DecisionMixin",
    "GAMMA_MARKET_URL",
    "InPlayLoopMixin",
    "LOG",
    "LiveBook",
    "MarketMeta",
    "PERP_BAR_BUFFER_SIZE",
    "PaperStore",
    "PreOpenPaperRunner",
    "PricePoint",
    "RTDS_WS",
    "SYMBOL_META",
    "SettlementMixin",
    "StatusMixin",
    "TWAP60_TOPIC",
    "_clob_microstructure_snapshot",
    "_dual_l1_opposed",
    "_early_window_confidence",
    "_effective_prior_up",
    "_effective_top_price",
    "_has_kline_gap",
    "_kline_row_to_dict",
    "_parse_e18",
    "main",
    "print_report",
]
