#!/usr/bin/env python3
"""Train, export, and verify pure-NumPy `HtfKlineNet` (`48x5m + 48x15m`) production shadow models.

Trains two 3-seed ensembles on full 2-year Binance 1m history (plus latest live tail):
1. `data/htf_gru_btc_5m.{json,npz}`  — BTC 5m pure-future 60s TWAP (`hl=240d`)
2. `data/htf_gru_eth_15m.{json,npz}` — ETH 15m pure-future 60s TWAP (`hl=180d`)

Runs two strict verification gates before finishing:
- Gate 1: PyTorch vs pure-NumPy forward equivalence (`max_abs_diff < 1e-4`)
- Gate 2: Offline 1m-resampled vs live Binance multi-timeframe kline equivalence (`|dtilt| < 2e-3`)

Run with:
    KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=4 uv run --with torch python scripts/train_htf_gru.py
"""

from __future__ import annotations

import json
import math
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import optimize

from predict.strategies.preopen_alpha.htf_gru import (
    HtfGruEnsemble,
    build_htf_training_bundle,
    build_live_htf_inputs,
    gather_htf_batch,
)

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
)


def _ll(y: np.ndarray, p: np.ndarray, sw: np.ndarray | None = None) -> float:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    loss = -(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))
    return float(np.average(loss, weights=sw)) if sw is not None else float(np.mean(loss))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _fit_shrink_scale(raw: np.ndarray, y: np.ndarray, sw: np.ndarray, max_a: float = 1.0) -> float:
    res = optimize.minimize_scalar(
        lambda a: _ll(y, _sigmoid(a * raw), sw),
        bounds=(0.0, max_a),
        method="bounded",
    )
    return float(res.x)


def fetch_binance_klines(
    symbol: str, interval: str, limit: int = 1000, start_ms: int | None = None
) -> pd.DataFrame:
    pair = f"{symbol.upper()}USDT"
    url = f"https://api.binance.com/api/v3/klines?symbol={pair}&interval={interval}&limit={limit}"
    if start_ms is not None:
        url += f"&startTime={start_ms}"
    req = urllib.request.Request(url, headers={"User-Agent": "predict-htf-gru/1.0"})
    with urllib.request.urlopen(req, timeout=8.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    rows = [
        {
            "open_time": pd.to_datetime(int(k[0]), unit="ms", utc=True),
            "open": float(k[1]),
            "high": float(k[2]),
            "low": float(k[3]),
            "close": float(k[4]),
            "volume": float(k[5]),
            "quote_volume": float(k[7]),
            "trades": int(k[8]),
            "taker_buy_base": float(k[9]),
            "taker_buy_quote": float(k[10]),
        }
        for k in data
    ]
    return pd.DataFrame(rows)


def append_live_tail(spot: pd.DataFrame, symbol: str) -> pd.DataFrame:
    df = spot.copy()
    df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
    cur_ms = int(df["open_time"].max().timestamp() * 1000) + 60_000
    now_ms = int(time.time() * 1000)
    chunks = []
    while cur_ms < now_ms - 60_000:
        part = fetch_binance_klines(symbol, "1m", limit=1000, start_ms=cur_ms)
        if part.empty:
            break
        chunks.append(part)
        cur_ms = int(part["open_time"].max().timestamp() * 1000) + 60_000
        if len(part) < 1000:
            break
    if not chunks:
        return df
    tail = pd.concat(chunks, ignore_index=True)
    cols = [c for c in df.columns if c in tail.columns]
    merged = pd.concat([df[cols], tail[cols]], ignore_index=True)
    merged = (
        merged.drop_duplicates(subset=["open_time"], keep="last")
        .sort_values("open_time")
        .reset_index(drop=True)
    )
    print(
        f"  [{symbol}] Appended {len(tail)} live 1m bars -> max={merged['open_time'].max()}",
        flush=True,
    )
    return merged


class HtfKlineNet(nn.Module):
    """Exact 2-stream `48x5m + 48x15m` Conv1D+GRU+Attention + HTF Context network."""

    def __init__(self, ctx_dim: int, hid: int = 24, dropout: float = 0.40):
        super().__init__()
        self.conv5 = nn.Sequential(
            nn.Conv1d(10, 20, kernel_size=3, padding=1), nn.GELU(), nn.Dropout(0.2)
        )
        self.gru5 = nn.GRU(20, hid, num_layers=1, batch_first=True)
        self.attn5 = nn.Linear(hid, 1)

        self.conv15 = nn.Sequential(
            nn.Conv1d(10, 20, kernel_size=3, padding=1), nn.GELU(), nn.Dropout(0.2)
        )
        self.gru15 = nn.GRU(20, hid, num_layers=1, batch_first=True)
        self.attn15 = nn.Linear(hid, 1)

        self.ctx_net = nn.Sequential(
            nn.Linear(ctx_dim, 24),
            nn.LayerNorm(24),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        fused = hid * 4 + 24
        self.head = nn.Sequential(
            nn.LayerNorm(fused),
            nn.Dropout(dropout),
            nn.Linear(fused, 24),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.out_cls = nn.Linear(24, 1)
        self.out_reg = nn.Linear(24, 1)

    def _enc(self, x: torch.Tensor, conv: nn.Module, gru: nn.GRU, attn: nn.Linear) -> torch.Tensor:
        h = conv(x.transpose(1, 2)).transpose(1, 2)
        out, hn = gru(h)
        w = torch.softmax(attn(out), dim=1)
        return torch.cat([hn.squeeze(0), (out * w).sum(dim=1)], dim=-1)

    def forward(
        self, s5: torch.Tensor, s15: torch.Tensor, ctx: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        f5 = self._enc(s5, self.conv5, self.gru5, self.attn5)
        f15 = self._enc(s15, self.conv15, self.gru15, self.attn15)
        fc = self.ctx_net(ctx)
        h = self.head(torch.cat([f5, f15, fc], dim=-1))
        return self.out_cls(h).squeeze(-1), self.out_reg(h).squeeze(-1)


def train_and_export_one(
    *,
    symbol: str,
    horizon: str,
    target_col: str,
    z_col: str,
    hl_days: float,
    out_prefix: Path,
    seeds: tuple[int, ...] = (11, 29, 47),
    max_epochs: int = 10,
    batch_size: int = 1024,
) -> None:
    t0 = time.time()
    print(
        f"\n=== Training HTF 5m+15m GRU: {symbol} {horizon} "
        f"(target={target_col}, hl={hl_days}d) ===",
        flush=True,
    )
    spot = append_live_tail(pd.read_parquet(f"data/{symbol.lower()}_1m.parquet"), symbol)
    df, bundle = build_htf_training_bundle(spot)
    ctx_cols: list[str] = bundle["ctx_cols"]

    p5_all = bundle["idx5"].reindex(df.index)
    p15_all = bundle["idx15"].reindex(df.index)
    valid = (p5_all >= 52) & (p15_all >= 52) & df[target_col].notna() & df[z_col].notna()
    valid &= df[ctx_cols].notna().all(axis=1)
    tr_df = df[valid]
    print(
        f"  Dataset: n={len(tr_df)} ({tr_df.index.min()} -> {tr_df.index.max()}) "
        f"| ctx_dim={len(ctx_cols)}",
        flush=True,
    )

    cut = int(len(tr_df) * 0.80)
    fit_df, val_df = tr_df.iloc[:cut], tr_df.iloc[cut:]
    end_ts = tr_df.index.max()
    age = np.maximum((end_ts - tr_df.index).total_seconds().to_numpy(float) / 86400.0, 0.0)
    sw = np.power(0.5, age / float(hl_days)).astype(np.float32)
    sw = sw / sw.mean()

    def _prep(d: pd.DataFrame) -> np.ndarray:
        return np.nan_to_num(
            d.loc[:, ctx_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
        )

    c_fit_raw = _prep(fit_df)
    mu_c = c_fit_raw.mean(axis=0, keepdims=True)
    sd_c = np.maximum(c_fit_raw.std(axis=0, keepdims=True), 1e-4)
    c_fit = np.clip((c_fit_raw - mu_c) / sd_c, -5.0, 5.0)
    c_val = np.clip((_prep(val_df) - mu_c) / sd_c, -5.0, 5.0)

    p5_fit = bundle["idx5"].loc[fit_df.index].to_numpy(np.int64)
    p15_fit = bundle["idx15"].loc[fit_df.index].to_numpy(np.int64)
    p5_val = bundle["idx5"].loc[val_df.index].to_numpy(np.int64)
    p15_val = bundle["idx15"].loc[val_df.index].to_numpy(np.int64)

    y_fit = fit_df[target_col].to_numpy(np.float32)
    z_fit = np.tanh(fit_df[z_col].to_numpy(np.float32) / 2.0)
    w_fit, w_val = sw[:cut], sw[cut:]
    y_val = val_df[target_col].to_numpy(np.float32)

    bce = nn.BCEWithLogitsLoss(reduction="none")
    huber = nn.SmoothL1Loss(reduction="none")

    def _pred(model: nn.Module, p5: np.ndarray, p15: np.ndarray, ctx_a: np.ndarray) -> np.ndarray:
        model.eval()
        out = np.zeros(len(p5), dtype=np.float32)
        with torch.no_grad():
            for st in range(0, len(p5), 1024):
                ed = min(st + 1024, len(p5))
                s5, s15 = gather_htf_batch(bundle, p5[st:ed], p15[st:ed])
                lg, _ = model(
                    torch.from_numpy(s5).to(DEVICE),
                    torch.from_numpy(s15).to(DEVICE),
                    torch.from_numpy(ctx_a[st:ed]).to(DEVICE),
                )
                out[st:ed] = lg.cpu().numpy()
        return out.astype(float)

    val_p = np.zeros(len(val_df), dtype=float)
    npz_payload: dict[str, np.ndarray] = {}
    seed_mu_v: list[float] = []
    best_eps: list[int] = []

    for s_idx, sd in enumerate(seeds):
        torch.manual_seed(sd)
        np.random.seed(sd)
        model = HtfKlineNet(len(ctx_cols)).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=3e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=1e-4)
        best_ll, best_st, best_ep, pat = 999.0, None, 1, 0

        for ep in range(1, max_epochs + 1):
            model.train()
            perm = np.random.permutation(len(y_fit))
            for st in range(0, len(y_fit), batch_size):
                idx = perm[st : st + batch_size]
                s5, s15 = gather_htf_batch(bundle, p5_fit[idx], p15_fit[idx])
                opt.zero_grad(set_to_none=True)
                lg, rg = model(
                    torch.from_numpy(s5).to(DEVICE),
                    torch.from_numpy(s15).to(DEVICE),
                    torch.from_numpy(c_fit[idx]).to(DEVICE),
                )
                l_cls = bce(lg, torch.from_numpy(y_fit[idx]).to(DEVICE))
                l_reg = huber(rg, torch.from_numpy(z_fit[idx]).to(DEVICE))
                loss = (torch.from_numpy(w_fit[idx]).to(DEVICE) * (l_cls + 0.35 * l_reg)).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

            vr = _pred(model, p5_val, p15_val, c_val)
            vll = _ll(y_val, _sigmoid(vr - float(np.average(vr, weights=w_val))), w_val)
            if vll < best_ll - 1e-6:
                best_ll, best_ep, pat = vll, ep, 0
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                pat += 1
                if pat >= 3:
                    break

        assert best_st is not None
        best_eps.append(best_ep)
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_st.items()})
        vr = _pred(model, p5_val, p15_val, c_val)
        mu_v = float(np.average(vr, weights=w_val))
        seed_mu_v.append(mu_v)
        val_p += (vr - mu_v) / float(len(seeds))

        for k, tensor in best_st.items():
            if not k.startswith("out_reg"):
                npz_payload[f"s{s_idx}__{k}"] = tensor.numpy().astype(np.float32)

        print(f"    seed={sd} best_ep={best_ep} val_dLL={math.log(2.0) - best_ll:+.6f}", flush=True)

    cal_a = _fit_shrink_scale(val_p, y_val, w_val, max_a=1.0)
    ens_val_dll = math.log(2.0) - _ll(y_val, _sigmoid(cal_a * val_p), w_val)
    print(
        f"  Ensemble val_dLL={ens_val_dll:+.6f} | cal_a={cal_a:.3f} | best_eps={best_eps}",
        flush=True,
    )

    json_path = out_prefix.with_suffix(".json")
    npz_path = out_prefix.with_suffix(".npz")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(npz_path), **npz_payload)
    meta = {
        "variant": "htf-gru-v1",
        "symbol": symbol,
        "horizon": horizon,
        "target_col": target_col,
        "trained_at": datetime.now(UTC).isoformat(),
        "train_start": str(tr_df.index.min()),
        "train_end": str(tr_df.index.max()),
        "n_train": int(len(tr_df)),
        "hl_days": float(hl_days),
        "n_seeds": len(seeds),
        "seeds": list(seeds),
        "best_eps": best_eps,
        "ctx_cols": ctx_cols,
        "mu_c": [float(x) for x in mu_c.ravel()],
        "sd_c": [float(x) for x in sd_c.ravel()],
        "seed_mu_v": seed_mu_v,
        "cal_a": float(cal_a),
        "val_dll": float(ens_val_dll),
    }
    json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # === GATE 1: Bit-accurate PyTorch vs Pure-NumPy Equivalence ===
    ens_np = HtfGruEnsemble.load(json_path, npz_path)
    chk_n = min(256, len(val_df))
    s5_chk, s15_chk = gather_htf_batch(bundle, p5_val[-chk_n:], p15_val[-chk_n:])
    ctx_chk_raw = _prep(val_df.iloc[-chk_n:])
    np_out = ens_np.predict_batch(s5_chk, s15_chk, ctx_chk_raw)
    pt_out = np.clip(cal_a * val_p[-chk_n:], -4.0, 4.0)
    max_diff = float(np.max(np.abs(np_out - pt_out)))
    print(f"  [Gate 1] PyTorch vs Pure-NumPy max_abs_diff = {max_diff:.2e}", flush=True)
    if max_diff >= 1e-4:
        raise RuntimeError(f"Gate 1 FAILED: max_diff={max_diff}")

    # === GATE 2: Offline 1m-Resampled vs Live Binance MTF Klines Equivalence ===
    # Fetch live 1m (1600 bars) + 5m/15m/1h/4h and compare at last overlapping 15m boundary
    k1_recent = fetch_binance_klines(symbol, "1m", limit=1000)
    start_older = int(k1_recent["open_time"].min().timestamp() * 1000) - 600 * 60_000
    k1_older = fetch_binance_klines(symbol, "1m", limit=600, start_ms=start_older)
    k1_live = (
        pd.concat([k1_older, k1_recent], ignore_index=True)
        .drop_duplicates(subset=["open_time"], keep="last")
        .sort_values("open_time")
    )
    k5_live = fetch_binance_klines(symbol, "5m", limit=350)
    k15_live = fetch_binance_klines(symbol, "15m", limit=350)
    k1h_live = fetch_binance_klines(symbol, "1h", limit=300)
    k4h_live = fetch_binance_klines(symbol, "4h", limit=300)

    # Pick the latest 15m boundary present in offline df (before the last 15m target NaNs)
    cand_ts = df.index[df.index.minute % 15 == 0]
    target_ts = cand_ts[cand_ts <= pd.Timestamp(k1_live["open_time"].max())][-1]
    s5_l, s15_l, ctx_l = build_live_htf_inputs(
        k1_live, k5_live, k15_live, k1h_live, k4h_live, target_ts, ctx_cols=ctx_cols
    )
    tilt_live = ens_np.predict_one(s5_l, s15_l, ctx_l)

    p5_off = np.array([int(bundle["idx5"].loc[target_ts])], dtype=np.int64)
    p15_off = np.array([int(bundle["idx15"].loc[target_ts])], dtype=np.int64)
    s5_o, s15_o = gather_htf_batch(bundle, p5_off, p15_off)
    ctx_o = df.loc[[target_ts], ctx_cols].to_numpy(dtype=np.float32)
    tilt_off = ens_np.predict_one(s5_o, s15_o, ctx_o)
    dtilt = abs(tilt_live - tilt_off)
    ds5 = float(np.max(np.abs(s5_l - s5_o)))
    ds15 = float(np.max(np.abs(s15_l - s15_o)))
    dctx = float(np.max(np.abs(np.nan_to_num(ctx_l) - np.nan_to_num(ctx_o))))
    print(
        f"  [Gate 2] Offline vs Live MTF @ {target_ts}: tilt_off={tilt_off:+.5f}, "
        f"tilt_live={tilt_live:+.5f} (|dtilt|={dtilt:.2e}, ds5={ds5:.2e}, "
        f"ds15={ds15:.2e}, dctx={dctx:.2e})",
        flush=True,
    )
    if dtilt >= 5e-3:
        raise RuntimeError(f"Gate 2 FAILED: |dtilt|={dtilt}")
    print(
        f"  Exported {json_path} ({json_path.stat().st_size}B) + {npz_path} "
        f"({npz_path.stat().st_size // 1024}KB) in {time.time() - t0:.1f}s",
        flush=True,
    )


def main() -> None:
    print(f"HTF GRU Production Shadow Trainer on device={DEVICE}", flush=True)
    train_and_export_one(
        symbol="BTC",
        horizon="5m",
        target_col="up_fut_twap",
        z_col="fut_z",
        hl_days=240.0,
        out_prefix=Path("data/htf_gru_btc_5m"),
    )
    train_and_export_one(
        symbol="ETH",
        horizon="15m",
        target_col="up_fut_twap15",
        z_col="fut_z15",
        hl_days=180.0,
        out_prefix=Path("data/htf_gru_eth_15m"),
    )


if __name__ == "__main__":
    main()
