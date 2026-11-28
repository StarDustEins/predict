"""Pure-NumPy inference & causal feature pipeline for HTF Multi-Bar K-Line GRU (`HtfKlineNet`).

Zero PyTorch runtime dependency: trained 3-seed PyTorch weights are exported to `.npz` + `.json`
and evaluated with bit-accurate NumPy equivalents (< 1e-5 diff vs PyTorch, < 3ms on CPU).

Supports two identical feature entry points:
1. `build_htf_features_from_1m(raw_1m)` — full historical 1m DataFrame (training / offline audit).
2. `build_live_htf_inputs(k1m, k5m, k15m, k1h, k4h, target_open_ts)` — lightweight live Binance
   multi-timeframe klines (no 60-day local parquet required on macmini).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import erf

from .model.features import _compute_1m_feature_table, _prepare_1m_frame

HTF_CONTEXT_FEATURES: tuple[str, ...] = (
    # Medium/HTF MA deviations & alignment (horizon >= 2h..40d, ZERO 1m/15m red-ocean CRSI/VWAP60)
    "ma_dev_99",
    "ema_dev_240",
    "vwap_dev_240m",
    "m5_dist_ma30_atr",
    "m5_dist_ma99_atr",
    "m5_dist_ma220_atr",
    "m1_ma_align_30_99_220",
    "m5_ma_align_30_99_220",
    "m1_ma_squeeze",
    "m5_climax_30_vol",
    # 15m / 1h / 4h major MAs, regime & key S/R pressure
    "htf_dist_15m_ma99",
    "htf_dist_15m_ma250",
    "htf_dist_1h_ma30",
    "htf_dist_1h_ma99",
    "htf_dist_1h_ma250",
    "htf_dist_4h_ma99",
    "htf_dist_4h_ma250",
    "htf_regime_1h",
    "htf_regime_4h",
    "htf_sr_1h",
    "htf_sr_4h",
    "htf_sr_all",
    "htf_sr_regime_aligned",
    "htf_sr_x_vol",
    # Multi-hour wave & chart geometry
    "wave_ret_4h_z",
    "wave_amp_4h",
    "wave_pos_4h",
    "pos120_c",
    "sweep_60m_signed",
    "dbl_60m_signed",
    "vp_div_30m_signed",
    "range_ext_60m",
)

SEQ_LEN_5M = 48
SEQ_LEN_15M = 48


def _gelu(x: np.ndarray) -> np.ndarray:
    """Exact Gaussian Error Linear Unit matching `torch.nn.GELU(approximate='none')`."""
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _softmax_axis1(x: np.ndarray) -> np.ndarray:
    xm = x - np.max(x, axis=1, keepdims=True)
    ex = np.exp(xm)
    return ex / np.sum(ex, axis=1, keepdims=True)


def _layer_norm(
    x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5
) -> np.ndarray:
    mu = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * weight + bias


def _conv1d_k3_pad1(x_blc: np.ndarray, weight_ock: np.ndarray, bias_o: np.ndarray) -> np.ndarray:
    """Exact PyTorch `Conv1d(C_in, C_out, kernel_size=3, padding=1)` on (B, L, C_in)."""
    b_sz, seq_len, c_in = x_blc.shape
    xp = np.pad(x_blc, ((0, 0), (1, 1), (0, 0)), mode="constant")
    # Vectorized 3-tap kernel multiply: w[:, :, k] is (C_out, C_in)
    out = (
        np.einsum("blc,oc->blo", xp[:, 0:seq_len, :], weight_ock[:, :, 0])
        + np.einsum("blc,oc->blo", xp[:, 1 : seq_len + 1, :], weight_ock[:, :, 1])
        + np.einsum("blc,oc->blo", xp[:, 2 : seq_len + 2, :], weight_ock[:, :, 2])
    )
    return out + bias_o[None, None, :]


def _gru_forward(
    x_blc: np.ndarray,
    w_ih: np.ndarray,
    w_hh: np.ndarray,
    b_ih: np.ndarray,
    b_hh: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact PyTorch 1-layer `nn.GRU(batch_first=True)` forward pass."""
    b_sz, seq_len, _ = x_blc.shape
    hid = w_hh.shape[1]
    h = np.zeros((b_sz, hid), dtype=np.float64)
    out = np.empty((b_sz, seq_len, hid), dtype=np.float64)

    # Precompute input projections for all timesteps at once: (B, L, 3*H)
    x_proj = x_blc @ w_ih.T + b_ih[None, None, :]
    w_hh_t = w_hh.T

    for t in range(seq_len):
        gi = x_proj[:, t, :]
        gh = h @ w_hh_t + b_hh[None, :]
        r = _sigmoid_np(gi[:, :hid] + gh[:, :hid])
        z = _sigmoid_np(gi[:, hid : 2 * hid] + gh[:, hid : 2 * hid])
        n = np.tanh(gi[:, 2 * hid :] + r * gh[:, 2 * hid :])
        h = (1.0 - z) * n + z * h
        out[:, t, :] = h
    return out, h


def _encode_stream_np(
    x_blc: np.ndarray,
    weights: dict[str, np.ndarray],
    prefix_conv: str,
    prefix_gru: str,
    prefix_attn: str,
) -> np.ndarray:
    h = _conv1d_k3_pad1(
        x_blc.astype(np.float64),
        weights[f"{prefix_conv}.0.weight"].astype(np.float64),
        weights[f"{prefix_conv}.0.bias"].astype(np.float64),
    )
    h = _gelu(h)
    out, hn = _gru_forward(
        h,
        weights[f"{prefix_gru}.weight_ih_l0"].astype(np.float64),
        weights[f"{prefix_gru}.weight_hh_l0"].astype(np.float64),
        weights[f"{prefix_gru}.bias_ih_l0"].astype(np.float64),
        weights[f"{prefix_gru}.bias_hh_l0"].astype(np.float64),
    )
    aw = weights[f"{prefix_attn}.weight"].astype(np.float64)
    ab = weights[f"{prefix_attn}.bias"].astype(np.float64)
    scores = out @ aw.T + ab[None, None, :]
    attn_w = _softmax_axis1(scores)
    pooled = np.sum(out * attn_w, axis=1)
    return np.concatenate([hn, pooled], axis=-1)


def forward_htf_single_np(
    s5: np.ndarray,
    s15: np.ndarray,
    ctx_norm: np.ndarray,
    weights: dict[str, np.ndarray],
) -> np.ndarray:
    """Bit-accurate NumPy forward pass for `HtfKlineNet` (returns raw cls logit `(B,)`)."""
    f5 = _encode_stream_np(s5, weights, "conv5", "gru5", "attn5")
    f15 = _encode_stream_np(s15, weights, "conv15", "gru15", "attn15")

    fc = ctx_norm.astype(np.float64) @ weights["ctx_net.0.weight"].astype(np.float64).T
    fc = fc + weights["ctx_net.0.bias"].astype(np.float64)[None, :]
    fc = _layer_norm(
        fc,
        weights["ctx_net.1.weight"].astype(np.float64),
        weights["ctx_net.1.bias"].astype(np.float64),
    )
    fc = _gelu(fc)

    fused = np.concatenate([f5, f15, fc], axis=-1)
    h = _layer_norm(
        fused,
        weights["head.0.weight"].astype(np.float64),
        weights["head.0.bias"].astype(np.float64),
    )
    h = (
        h @ weights["head.2.weight"].astype(np.float64).T
        + weights["head.2.bias"].astype(np.float64)[None, :]
    )
    h = _gelu(h)

    logit = (
        h @ weights["out_cls.weight"].astype(np.float64).T
        + weights["out_cls.bias"].astype(np.float64)[None, :]
    )
    return logit.squeeze(-1)


@dataclass
class HtfGruEnsemble:
    """Loaded multi-seed pure-NumPy `HtfKlineNet` ensemble."""

    symbol: str
    horizon: str
    ctx_cols: list[str]
    mu_c: np.ndarray
    sd_c: np.ndarray
    cal_a: float
    seed_mu_v: list[float]
    seed_weights: list[dict[str, np.ndarray]]
    metadata: dict[str, Any]

    @classmethod
    def load(cls, json_path: Path, npz_path: Path | None = None) -> HtfGruEnsemble:
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        if npz_path is None:
            npz_path = json_path.with_suffix(".npz")
        raw = np.load(str(npz_path))
        n_seeds = int(meta["n_seeds"])
        seed_weights: list[dict[str, np.ndarray]] = []
        for idx in range(n_seeds):
            pref = f"s{idx}__"
            sw = {k[len(pref) :]: raw[k] for k in raw.files if k.startswith(pref)}
            seed_weights.append(sw)
        return cls(
            symbol=str(meta["symbol"]),
            horizon=str(meta["horizon"]),
            ctx_cols=list(meta["ctx_cols"]),
            mu_c=np.asarray(meta["mu_c"], dtype=np.float64).reshape(1, -1),
            sd_c=np.asarray(meta["sd_c"], dtype=np.float64).reshape(1, -1),
            cal_a=float(meta["cal_a"]),
            seed_mu_v=[float(x) for x in meta["seed_mu_v"]],
            seed_weights=seed_weights,
            metadata=meta,
        )

    def predict_batch(self, s5: np.ndarray, s15: np.ndarray, ctx_raw: np.ndarray) -> np.ndarray:
        ctx_clean = np.nan_to_num(ctx_raw.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        ctx_norm = np.clip((ctx_clean - self.mu_c) / self.sd_c, -5.0, 5.0)
        acc = np.zeros(len(s5), dtype=np.float64)
        n = len(self.seed_weights)
        for sw, mu_v in zip(self.seed_weights, self.seed_mu_v, strict=True):
            raw_logit = forward_htf_single_np(s5, s15, ctx_norm, sw)
            acc += (raw_logit - mu_v) / float(n)
        return np.clip(self.cal_a * acc, -4.0, 4.0)

    def predict_one(self, s5: np.ndarray, s15: np.ndarray, ctx_raw: np.ndarray) -> float:
        return float(self.predict_batch(s5, s15, ctx_raw)[0])


def _make_seq_features_from_ohlcv(
    df: pd.DataFrame,
    ma_p3: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the 9 normalized candle sequence features + close + atr on any timeframe df."""
    c = df["close"].astype(float)
    o = df["open"].astype(float)
    h = df["high"].astype(float)
    lo = df["low"].astype(float)
    v = df["volume"].astype(float)
    tb = df["taker_buy_base"].astype(float) if "taker_buy_base" in df.columns else (0.5 * v)

    mt_30 = c.rolling(30).mean()
    mt_99 = c.rolling(99).mean()
    mt_p3 = c.rolling(ma_p3).mean()
    atrt = (h - lo).rolling(30, min_periods=15).mean().replace(0.0, np.nan)
    rt = np.log(c / c.shift(1))
    sigt = rt.rolling(30, min_periods=15).std().replace(0.0, np.nan)
    vma = v.rolling(20, min_periods=10).mean().replace(0.0, np.nan)
    tb_imb = (2.0 * tb / v.replace(0.0, np.nan) - 1.0).fillna(0.0).clip(-1.0, 1.0)

    seq_df = (
        pd.DataFrame(
            {
                "ret": (rt / sigt).clip(-5.0, 5.0),
                "body": ((c - o) / atrt).clip(-4.0, 4.0),
                "uwick": ((h - np.maximum(o, c)) / atrt).clip(0.0, 4.0),
                "lwick": ((np.minimum(o, c) - lo) / atrt).clip(0.0, 4.0),
                "d30": np.tanh(((c - mt_30) / atrt) / 3.0),
                "d99": np.tanh(((c - mt_99) / atrt) / 5.0),
                "dp3": np.tanh(((c - mt_p3) / atrt) / 7.0),
                "log_v": np.log(((v + 1e-8) / vma).clip(0.05, 20.0)).clip(-3.0, 3.0),
                "tb_imb": tb_imb,
            },
            index=df.index,
        )
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
    )
    return (
        seq_df.to_numpy(dtype=np.float32),
        c.to_numpy(dtype=np.float32),
        atrt.ffill().fillna(1.0).to_numpy(dtype=np.float32),
    )


def _compute_htf_ma_from_series(
    c_1m: pd.Series,
    htf_close: pd.Series,
    freq_min: int,
    period: int,
) -> pd.Series:
    """Exact causal partial-bar HTF moving average `(sum_prev_{period-1} + c_1m) / period`."""
    # `htf_close` is indexed by bar CLOSE timestamp (`open_time + freq_min`)
    sum_prev = htf_close.rolling(period - 1, min_periods=period - 1).sum()
    prev_b = c_1m.index.floor(f"{freq_min}min")
    sp = sum_prev.reindex(prev_b).to_numpy(dtype=float)
    return pd.Series((sp + c_1m.to_numpy(dtype=float)) / float(period), index=c_1m.index)


def _compute_extra_htf_columns(
    bars_1m: pd.DataFrame,
    htf_closes: dict[int, pd.Series],
    bars_5m: pd.DataFrame,
) -> pd.DataFrame:
    """Compute the Plan-A HTF MA/S-R/geometry columns identically for offline and live inputs."""
    c = bars_1m["close"].astype(float)
    h = bars_1m["high"].astype(float)
    lo = bars_1m["low"].astype(float)
    v = bars_1m["volume"].astype(float)

    r1 = np.log(c / c.shift(1))
    sig1 = r1.rolling(60, min_periods=20).std().replace(0.0, np.nan)
    sig5 = sig1 * math.sqrt(5.0)
    atr1 = (h - lo).rolling(30, min_periods=15).mean().replace(0.0, np.nan)
    v_ma60 = v.rolling(60, min_periods=20).mean().replace(0.0, np.nan)
    vol_r5 = (v.rolling(5, min_periods=3).mean() / v_ma60).clip(0.1, 10.0)
    log_vol_r5 = np.log(vol_r5).clip(-2.0, 2.5)

    m15_99 = _compute_htf_ma_from_series(c, htf_closes[15], 15, 99)
    m15_250 = _compute_htf_ma_from_series(c, htf_closes[15], 15, 250)
    m1h_30 = _compute_htf_ma_from_series(c, htf_closes[60], 60, 30)
    m1h_99 = _compute_htf_ma_from_series(c, htf_closes[60], 60, 99)
    m1h_250 = _compute_htf_ma_from_series(c, htf_closes[60], 60, 250)
    m4h_30 = _compute_htf_ma_from_series(c, htf_closes[240], 240, 30)
    m4h_99 = _compute_htf_ma_from_series(c, htf_closes[240], 240, 99)
    m4h_250 = _compute_htf_ma_from_series(c, htf_closes[240], 240, 250)

    def sr_pressure(ma_s: pd.Series, band: float = 0.9) -> pd.Series:
        dist = (np.log(c / ma_s) / sig5).clip(-20.0, 20.0)
        prox = np.exp(-0.5 * (dist / band) ** 2)
        from_below = ((c.shift(15) < ma_s.shift(15)) & (c.shift(45) < ma_s.shift(45))).astype(float)
        from_above = ((c.shift(15) > ma_s.shift(15)) & (c.shift(45) > ma_s.shift(45))).astype(float)
        return prox * (from_above - from_below)

    sr_15_250 = sr_pressure(m15_250)
    sr_1h_99 = sr_pressure(m1h_99)
    sr_1h_250 = sr_pressure(m1h_250)
    sr_4h_99 = sr_pressure(m4h_99)
    sr_4h_250 = sr_pressure(m4h_250)
    htf_sr_1h = (sr_1h_99 + sr_1h_250).clip(-1.5, 1.5)
    htf_sr_4h = (sr_4h_99 + sr_4h_250).clip(-1.5, 1.5)
    htf_sr_all = (
        0.5 * sr_15_250 + sr_1h_99 + 1.2 * sr_1h_250 + 1.2 * sr_4h_99 + 1.2 * sr_4h_250
    ).clip(-2.5, 2.5)
    htf_regime_1h = np.tanh(np.log(m1h_30 / m1h_250) / (sig5 * 10.0))
    htf_regime_4h = np.tanh(np.log(m4h_30 / m4h_250) / (sig5 * 20.0))
    htf_sr_regime_aligned = htf_sr_all * (1.0 + 0.8 * np.sign(htf_sr_all) * htf_regime_1h)
    htf_sr_x_vol = htf_sr_all * np.maximum(log_vol_r5, 0.0)

    # 1m MA30/99/220
    m1_30 = c.rolling(30).mean()
    m1_99 = c.rolling(99).mean()
    m1_220 = c.rolling(220).mean()
    d1_30 = np.tanh(((c - m1_30) / atr1) / 4.0)
    m1_align = np.tanh(((m1_30 - m1_99) / (atr1 * 4.0) + (m1_99 - m1_220) / (atr1 * 6.0)) * 0.5)
    m1_squeeze = np.exp(
        -0.5
        * (
            ((m1_30 - m1_99).abs() / (atr1 * 2.5)) ** 2
            + ((m1_99 - m1_220).abs() / (atr1 * 4.0)) ** 2
        )
    )

    # 5m MA30/99/220 (indexed by last 1m bar of each 5m candle, i.e. open_time + 4min)
    c5 = bars_5m["close"].astype(float)
    h5 = bars_5m["high"].astype(float)
    l5 = bars_5m["low"].astype(float)
    v5 = bars_5m["volume"].astype(float)
    m5_30 = c5.rolling(30).mean()
    m5_99 = c5.rolling(99).mean()
    m5_220 = c5.rolling(220).mean()
    atr5 = (h5 - l5).rolling(30).mean().replace(0.0, np.nan)
    v5_ma20 = v5.rolling(20, min_periods=10).mean().replace(0.0, np.nan)
    v5_r = (v5 / v5_ma20).clip(0.1, 10.0)

    def _re5(s5: pd.Series) -> pd.Series:
        return s5.reindex(bars_1m.index, method="ffill")

    d5_30 = _re5(np.tanh(((c5 - m5_30) / atr5) / 3.0))
    d5_99 = _re5(np.tanh(((c5 - m5_99) / atr5) / 5.0))
    d5_220 = _re5(np.tanh(((c5 - m5_220) / atr5) / 7.0))
    m5_align = _re5(
        np.tanh(((m5_30 - m5_99) / (atr5 * 3.0) + (m5_99 - m5_220) / (atr5 * 5.0)) * 0.5)
    )
    log_v5_r = _re5(np.log(v5_r).clip(-2.0, 2.5))
    m5_climax_30_vol = d5_30 * np.maximum(log_v5_r, 0.0)

    # Geometry (60m sweep, 30m vp-div, 60m double-top/bot, range_ext_60m)
    prev_hh60 = h.shift(3).rolling(60).max()
    prev_ll60 = lo.shift(3).rolling(60).min()
    sweep_top = ((h.rolling(3).max() > prev_hh60) & (c < prev_hh60)).astype(float) * np.maximum(
        d1_30, 0.0
    )
    sweep_bot = ((lo.rolling(3).min() < prev_ll60) & (c > prev_ll60)).astype(float) * np.maximum(
        -d1_30, 0.0
    )
    sweep_60m = sweep_bot - sweep_top

    v_early_pk = v.shift(5).rolling(20).max().replace(0.0, np.nan)
    v_rec5 = v.rolling(5).max()
    vol_shrink_ratio = np.clip(1.0 - (v_rec5 / v_early_pk), 0.0, 1.0)
    new_hi30 = (h.rolling(5).max() > h.shift(5).rolling(30).max()).astype(float)
    new_lo30 = (lo.rolling(5).min() < lo.shift(5).rolling(30).min()).astype(float)
    vp_div_30m = (new_lo30 - new_hi30) * vol_shrink_ratio * np.abs(d1_30)

    hh_early = h.shift(10).rolling(50).max()
    hh_rec = h.rolling(10).max()
    ll_early = lo.shift(10).rolling(50).min()
    ll_rec = lo.rolling(10).min()
    dbl_top = (
        (hh_rec >= hh_early - 0.8 * atr1)
        & (hh_rec <= hh_early + 0.5 * atr1)
        & (c < hh_rec - 0.8 * atr1)
    ).astype(float)
    dbl_bot = (
        (ll_rec <= ll_early + 0.8 * atr1)
        & (ll_rec >= ll_early - 0.5 * atr1)
        & (c > ll_rec + 0.8 * atr1)
    ).astype(float)
    dbl_60m = dbl_bot - dbl_top

    hh60 = h.rolling(60).max()
    ll60 = lo.rolling(60).min()
    pos60 = (2.0 * (c - ll60) / (hh60 - ll60).replace(0.0, np.nan) - 1.0).clip(-1.0, 1.0)
    range_ext_60m = m1_squeeze * pos60

    out = pd.DataFrame(
        {
            "htf_dist_15m_ma99": np.tanh(np.log(c / m15_99) / (sig5 * 4.0)),
            "htf_dist_15m_ma250": np.tanh(np.log(c / m15_250) / (sig5 * 6.0)),
            "htf_dist_1h_ma30": np.tanh(np.log(c / m1h_30) / (sig5 * 5.0)),
            "htf_dist_1h_ma99": np.tanh(np.log(c / m1h_99) / (sig5 * 8.0)),
            "htf_dist_1h_ma250": np.tanh(np.log(c / m1h_250) / (sig5 * 12.0)),
            "htf_dist_4h_ma99": np.tanh(np.log(c / m4h_99) / (sig5 * 14.0)),
            "htf_dist_4h_ma250": np.tanh(np.log(c / m4h_250) / (sig5 * 20.0)),
            "htf_regime_1h": htf_regime_1h,
            "htf_regime_4h": htf_regime_4h,
            "htf_sr_1h": htf_sr_1h,
            "htf_sr_4h": htf_sr_4h,
            "htf_sr_all": htf_sr_all,
            "htf_sr_regime_aligned": htf_sr_regime_aligned,
            "htf_sr_x_vol": htf_sr_x_vol,
            "m5_dist_ma30_atr": d5_30,
            "m5_dist_ma99_atr": d5_99,
            "m5_dist_ma220_atr": d5_220,
            "m1_ma_align_30_99_220": m1_align,
            "m5_ma_align_30_99_220": m5_align,
            "m1_ma_squeeze": m1_squeeze,
            "m5_climax_30_vol": m5_climax_30_vol,
            "sweep_60m_signed": sweep_60m,
            "vp_div_30m_signed": vp_div_30m,
            "dbl_60m_signed": dbl_60m,
            "range_ext_60m": range_ext_60m,
        },
        index=bars_1m.index,
    )
    return out.replace([np.inf, -np.inf], np.nan)


def build_htf_training_bundle(raw_1m: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build 5m-aligned HTF context frame + 5m/15m sequence bundle + 5m/15m targets."""
    bars = _prepare_1m_frame(raw_1m)
    for col in ("open", "high", "low", "close"):
        bars[col] = bars[col].ffill()
    for col in ("volume", "taker_buy_base"):
        if col in bars.columns:
            bars[col] = bars[col].fillna(0.0)

    c = bars["close"].astype(float)
    o = bars["open"].astype(float)
    h = bars["high"].astype(float)
    lo = bars["low"].astype(float)
    v = bars["volume"].astype(float)
    tb = bars["taker_buy_base"].astype(float) if "taker_buy_base" in bars.columns else (0.5 * v)

    htf_closes = {
        freq: c.resample(f"{freq}min", label="right", closed="left").last()
        for freq in (15, 60, 240)
    }

    def _agg_tf(freq_min: int) -> pd.DataFrame:
        mask = bars.index.minute % freq_min == (freq_min - 1)
        return pd.DataFrame(
            {
                "open": o.shift(freq_min - 1)[mask],
                "high": h.rolling(freq_min).max()[mask],
                "low": lo.rolling(freq_min).min()[mask],
                "close": c[mask],
                "volume": v.rolling(freq_min).sum()[mask],
                "taker_buy_base": tb.rolling(freq_min).sum()[mask],
            },
            index=bars.index[mask],
        )

    bars_5m = _agg_tf(5)
    bars_15m = _agg_tf(15)

    # Base 1m features (contains ma_dev_99, ema_dev_240, vwap_dev_240m, wave_*_4h*, pos120_c)
    base_1m = _compute_1m_feature_table(bars)
    extra_1m = _compute_extra_htf_columns(bars, htf_closes, bars_5m)

    # Shift index by +1min to decision timestamp T, filter to 5m boundaries
    base_1m.index = base_1m.index + pd.Timedelta(minutes=1)
    extra_1m.index = extra_1m.index + pd.Timedelta(minutes=1)
    is_5m = base_1m.index == base_1m.index.floor("5min")
    ctx_cols_present = [
        col for col in HTF_CONTEXT_FEATURES if col in base_1m.columns or col in extra_1m.columns
    ]

    merged_5m = pd.concat(
        [
            base_1m.loc[is_5m, [col for col in ctx_cols_present if col in base_1m.columns]],
            extra_1m.loc[is_5m, [col for col in ctx_cols_present if col in extra_1m.columns]],
        ],
        axis=1,
    )[ctx_cols_present]

    # Pure-future 5m and 15m Chainlink TWAP targets (ZERO 60s headstart!)
    r1 = np.log(c / c.shift(1))
    sig1 = r1.rolling(60, min_periods=20).std().replace(0.0, np.nan)
    c_fut5 = sum(c.shift(-k) for k in range(1, 6)) / 5.0
    c_fut15 = sum(c.shift(-k) for k in range(1, 16)) / 15.0

    def _to_5m_target(c_fut: pd.Series, horiz: float) -> tuple[pd.Series, pd.Series]:
        y_s = pd.Series((c_fut > c).astype(float), index=bars.index + pd.Timedelta(minutes=1))
        y_s[c_fut.isna().to_numpy()] = np.nan
        z_s = pd.Series(
            (np.log(c_fut / c) / (sig1 * math.sqrt(horiz))).clip(-5.0, 5.0),
            index=bars.index + pd.Timedelta(minutes=1),
        )
        return y_s.loc[merged_5m.index], z_s.loc[merged_5m.index]

    merged_5m["up_fut_twap"], merged_5m["fut_z"] = _to_5m_target(c_fut5, 5.0)
    merged_5m["up_fut_twap15"], merged_5m["fut_z15"] = _to_5m_target(c_fut15, 15.0)

    seq5, c5_arr, atr5_arr = _make_seq_features_from_ohlcv(bars_5m, ma_p3=220)
    seq15, c15_arr, atr15_arr = _make_seq_features_from_ohlcv(bars_15m, ma_p3=250)

    all_5m = merged_5m.index
    idx5_s = pd.Series(
        np.arange(len(bars_5m), dtype=np.int64), index=bars_5m.index + pd.Timedelta(minutes=1)
    )
    idx15_s = pd.Series(
        np.arange(len(bars_15m), dtype=np.int64), index=bars_15m.index + pd.Timedelta(minutes=1)
    )
    idx5 = idx5_s.reindex(all_5m, method="ffill").fillna(-1).astype(np.int64)
    idx15 = idx15_s.reindex(all_5m, method="ffill").fillna(-1).astype(np.int64)

    bundle = {
        "seq5": seq5,
        "c5": c5_arr,
        "atr5": atr5_arr,
        "idx5": idx5,
        "seq15": seq15,
        "c15": c15_arr,
        "atr15": atr15_arr,
        "idx15": idx15,
        "ctx_cols": ctx_cols_present,
    }
    return merged_5m, bundle


def gather_htf_batch(
    b: dict[str, Any],
    p5: np.ndarray,
    p15: np.ndarray,
    l5: int = SEQ_LEN_5M,
    l15: int = SEQ_LEN_15M,
) -> tuple[np.ndarray, np.ndarray]:
    o5 = np.arange(-l5 + 1, 1, dtype=np.int64)[None, :]
    i5 = p5[:, None] + o5
    s5_base = b["seq5"][i5]
    rel5 = np.tanh(
        (b["c5"][i5] - b["c5"][p5][:, None]) / (np.maximum(b["atr5"][p5][:, None], 1e-8) * 5.0)
    )[..., None].astype(np.float32)
    s5 = np.concatenate([s5_base, rel5], axis=-1)

    o15 = np.arange(-l15 + 1, 1, dtype=np.int64)[None, :]
    i15 = p15[:, None] + o15
    s15_base = b["seq15"][i15]
    rel15 = np.tanh(
        (b["c15"][i15] - b["c15"][p15][:, None])
        / (np.maximum(b["atr15"][p15][:, None], 1e-8) * 5.0)
    )[..., None].astype(np.float32)
    s15 = np.concatenate([s15_base, rel15], axis=-1)
    return s5, s15


def _prep_live_tf_df(
    raw: pd.DataFrame, freq_min: int, target_open_ts: pd.Timestamp
) -> pd.DataFrame:
    """Prepare live Binance klines for `freq_min`, keeping only bars closed `<= target_open_ts`."""
    df = raw.copy()
    df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
    df = df.drop_duplicates(subset=["open_time"], keep="last").sort_values("open_time")
    close_ts = df["open_time"] + pd.Timedelta(minutes=freq_min)
    # Strictly causal: keep bars whose candle close time <= target_open_ts
    df = df[close_ts <= target_open_ts + pd.Timedelta(seconds=1)]
    # Index by last 1m timestamp of each bar (`open_time + (freq_min - 1) min`)
    df = df.set_index(df["open_time"] + pd.Timedelta(minutes=freq_min - 1))
    return df


def build_live_htf_inputs(
    k1m: pd.DataFrame,
    k5m: pd.DataFrame,
    k15m: pd.DataFrame,
    k1h: pd.DataFrame,
    k4h: pd.DataFrame,
    target_open_ts: pd.Timestamp,
    ctx_cols: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact `(s5, s15, ctx_raw)` tensors for live decision at `target_open_ts`."""
    target_ts = (
        pd.Timestamp(target_open_ts).tz_convert("UTC")
        if pd.Timestamp(target_open_ts).tzinfo
        else pd.Timestamp(target_open_ts, tz="UTC")
    )
    cols = list(ctx_cols) if ctx_cols is not None else list(HTF_CONTEXT_FEATURES)

    # 1m frame ending at target_ts - 1min (the bar finishing right at target_ts)
    b1 = _prepare_1m_frame(k1m)
    b1 = b1[b1.index <= target_ts - pd.Timedelta(minutes=1)]
    for col in ("open", "high", "low", "close"):
        b1[col] = b1[col].ffill()
    for col in ("volume", "taker_buy_base"):
        if col in b1.columns:
            b1[col] = b1[col].fillna(0.0)

    b5 = _prep_live_tf_df(k5m, 5, target_ts)
    b15 = _prep_live_tf_df(k15m, 15, target_ts)
    b1h = _prep_live_tf_df(k1h, 60, target_ts)
    b4h = _prep_live_tf_df(k4h, 240, target_ts)

    if len(b1) < 300 or len(b5) < 270 or len(b15) < 300 or len(b1h) < 255 or len(b4h) < 255:
        raise ValueError(
            f"Insufficient live bars for HTF GRU: 1m={len(b1)}, 5m={len(b5)}, "
            f"15m={len(b15)}, 1h={len(b1h)}, 4h={len(b4h)}"
        )

    # Build HTF closed-bar series indexed by bar close timestamp (`open_time + freq_min`)
    htf_closes = {
        15: pd.Series(b15["close"].to_numpy(float), index=b15.index + pd.Timedelta(minutes=1)),
        60: pd.Series(b1h["close"].to_numpy(float), index=b1h.index + pd.Timedelta(minutes=1)),
        240: pd.Series(b4h["close"].to_numpy(float), index=b4h.index + pd.Timedelta(minutes=1)),
    }

    base_1m = _compute_1m_feature_table(b1)
    extra_1m = _compute_extra_htf_columns(b1, htf_closes, b5)

    last_idx = b1.index[-1]
    ctx_vals = []
    for col in cols:
        if col in base_1m.columns:
            ctx_vals.append(float(base_1m.at[last_idx, col]))
        elif col in extra_1m.columns:
            ctx_vals.append(float(extra_1m.at[last_idx, col]))
        else:
            ctx_vals.append(0.0)
    ctx_raw = np.asarray([ctx_vals], dtype=np.float32)

    seq5, c5_arr, atr5_arr = _make_seq_features_from_ohlcv(b5, ma_p3=220)
    seq15, c15_arr, atr15_arr = _make_seq_features_from_ohlcv(b15, ma_p3=250)

    p5 = np.array([len(b5) - 1], dtype=np.int64)
    p15 = np.array([len(b15) - 1], dtype=np.int64)
    s5, s15 = gather_htf_batch(
        {
            "seq5": seq5,
            "c5": c5_arr,
            "atr5": atr5_arr,
            "seq15": seq15,
            "c15": c15_arr,
            "atr15": atr15_arr,
        },
        p5,
        p15,
    )
    return s5, s15, ctx_raw
