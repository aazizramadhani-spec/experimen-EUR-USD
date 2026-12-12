import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = ROOT_DIR / "config.json"

FALLBACK_CONFIG = {
    "strategy": "m15_asian_mr",
    "symbol": "EURUSD",
    "timeframe": "M1",
    "account_currency": "USD",
    "initial_balance": 200.0,
    "risk_per_trade": 0.01,
    "max_daily_loss": 0.03,
    "max_trades_per_day": 5,
    "max_losses_per_day": 0,
    "max_consecutive_losses": 3,
    "max_open_positions": 1,
    "leverage": 100.0,
    "contract_size": 100000.0,
    "tick_size": 0.00001,
    "tick_value": 1.0,
    "pip_size": 0.0001,
    "pip_value_per_lot": 10.0,
    "min_lot": 0.01,
    "lot_step": 0.01,
    "max_lot": 100.0,
    "stop_level_points": 0,
    "spread_pips_default": 1.0,
    "slippage_pips": 0.2,
    "commission_per_lot_round_turn": 0.0,
    "enforce_min_lot": True,
    "bb_std": 2.2,
    "rsi_oversold": 35.0,
    "adx_max": 30.0,
    "session_start_hour": 0,
    "session_end_hour": 7,
    "sl_atr_mult": 2.0,
    "min_risk_pips": 5.0,
    "max_risk_pips": 40.0,
    "max_spread_pips": 2.0,
    "max_spread_to_atr": 0.3,
    "atr_ratio_min": 0.5,
    "atr_ratio_max": 2.0,
    "adx_min": 18.0,
    "ema_distance_min_atr": 0.05,
    "pullback_max_atr": 0.5,
    "stop_atr_buffer": 0.1,
    "min_rr": 1.0,
    "target_rr": 1.8,
    "swing_lookback": 8,
    "warmup_bars": 300,
}

INT_KEYS = {
    "session_start_hour",
    "session_end_hour",
    "max_trades_per_day",
    "max_losses_per_day",
    "max_consecutive_losses",
    "max_open_positions",
    "swing_lookback",
    "warmup_bars",
    "stop_level_points",
}


def load_config(path=None):
    cfg = FALLBACK_CONFIG.copy()
    p = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if p.exists():
        with open(p, "r") as f:
            raw = json.load(f)
        cfg.update(normalize_config(raw, base=cfg))
    return cfg


def normalize_config(raw, base=None):
    cfg = (base or FALLBACK_CONFIG).copy()
    if not raw:
        return cfg
    aliases = dict(raw)
    if "risk_pct" in aliases and "risk_per_trade" not in aliases:
        aliases["risk_per_trade"] = float(aliases["risk_pct"]) / 100.0
    if "max_daily_loss_pct" in aliases and "max_daily_loss" not in aliases:
        aliases["max_daily_loss"] = float(aliases["max_daily_loss_pct"]) / 100.0
    if "min_rr_after_cost" in aliases and "min_rr" not in aliases:
        aliases["min_rr"] = float(aliases["min_rr_after_cost"])
    if "commission_round_turn_pips" in aliases and "commission_per_lot_round_turn" not in aliases:
        pip_val = float(aliases.get("pip_value_per_lot", cfg["pip_value_per_lot"]))
        aliases["commission_per_lot_round_turn"] = float(aliases["commission_round_turn_pips"]) * pip_val

    for k, v in aliases.items():
        if k not in cfg:
            continue
        if k in ("strategy", "symbol", "timeframe", "account_currency"):
            cfg[k] = str(v)
        elif k == "enforce_min_lot":
            cfg[k] = bool(v)
        elif k in INT_KEYS:
            try:
                cfg[k] = int(v)
            except (TypeError, ValueError):
                pass
        else:
            try:
                cfg[k] = float(v)
            except (TypeError, ValueError):
                pass
    return cfg


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(close, n=14):
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - (100 / (1 + rs))).fillna(50)


def atr(frame, n=14):
    prev = frame.close.shift(1)
    tr = pd.concat(
        [frame.high - frame.low, (frame.high - prev).abs(), (frame.low - prev).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def adx(frame, n=14):
    up = frame.high.diff()
    down = -frame.low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=frame.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=frame.index)
    a = atr(frame, n).replace(0, np.nan)
    plus_di = 100 * plus_dm.ewm(alpha=1 / n, adjust=False).mean() / a
    minus_di = 100 * minus_dm.ewm(alpha=1 / n, adjust=False).mean() / a
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean().fillna(0)


def round_lot(raw, step):
    if step <= 0:
        return raw
    return float(np.floor(raw / step + 1e-12) * step)


def _hour_mask(hours, start_h, end_h):
    start_h = int(start_h) % 24
    end_h = int(end_h) % 24
    if start_h == end_h:
        return np.ones(len(hours), dtype=bool)
    if start_h < end_h:
        return (hours >= start_h) & (hours < end_h)
    return (hours >= start_h) | (hours < end_h)


def load_market_data(csv_path, spread_default=1.0):
    df = pd.read_csv(csv_path)
    required = {"timestamp", "open", "high", "low", "close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Kolom CSV kurang: {sorted(missing)}")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    if df.timestamp.isna().any():
        raise ValueError("Ada timestamp yang tidak valid.")
    for c in ["open", "high", "low", "close"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if "spread_pips" not in df:
        df["spread_pips"] = float(spread_default)
        df["_spread_missing"] = True
    else:
        raw_spr = pd.to_numeric(df["spread_pips"], errors="coerce")
        df["_spread_missing"] = raw_spr.isna()
        df["spread_pips"] = raw_spr.fillna(float(spread_default))
    if "tick_volume" not in df:
        df["tick_volume"] = 0.0
    else:
        df["tick_volume"] = pd.to_numeric(df["tick_volume"], errors="coerce").fillna(0.0)
    df = df.dropna(subset=["timestamp", "open", "high", "low", "close"])
    df = df.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    if (df.high < df.low).any():
        raise ValueError("Data tidak valid: ditemukan high < low.")
    return df


def prepare_market_context(csv_path, spread_default=1.0):
    """Load M1 CSV once and precompute M1, M5, and M15 indicators without lookahead."""
    df = load_market_data(csv_path, spread_default=spread_default)
    return prepare_market_context_from_df(df)


def prepare_market_context_from_df(df):
    """Build market context directly from a validated M1 DataFrame."""
    df = df.copy()
    if "_spread_missing" not in df:
        df["_spread_missing"] = False
    spread_missing_count = int(df["_spread_missing"].sum())

    df["ema20"] = ema(df.close, 20)
    df["ema50"] = ema(df.close, 50)
    df["atr14"] = atr(df, 14)
    df["rsi14"] = rsi(df.close, 14)
    df["atr_ratio"] = df.atr14 / df.atr14.rolling(50).mean()
    df["pullback_atr"] = (df.close - df.ema20).abs() / df.atr14.replace(0, np.nan)
    df["spread_atr"] = (df.spread_pips * 0.0001) / df.atr14.replace(0, np.nan)

    po = df.open.shift(1)
    pc = df.close.shift(1)
    bull_eng = (df.close > df.open) & (pc < po) & (df.open <= pc) & (df.close >= po)
    bear_eng = (df.close < df.open) & (pc > po) & (df.open >= pc) & (df.close <= po)
    cr = (df.high - df.low).replace(0, np.nan)
    lw = (np.minimum(df.open, df.close) - df.low) / cr
    uw = (df.high - np.maximum(df.open, df.close)) / cr
    br = (df.close - df.open).abs() / cr
    df["bull_candle"] = bull_eng | ((lw >= 0.60) & (br >= 0.20) & (df.close > df.open))
    df["bear_candle"] = bear_eng | ((uw >= 0.60) & (br >= 0.20) & (df.close < df.open))

    # Shift M1 OPEN -> M1 CLOSE before resampling so HTF bars align strictly after bar close.
    m1_closed = df.set_index(df.timestamp + pd.Timedelta(minutes=1))

    m5 = (
        m1_closed[["open", "high", "low", "close"]]
        .resample("5min", label="right", closed="right")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna()
        .reset_index()
    )
    m5["ema20_m5"] = ema(m5.close, 20)
    m5["ema50_m5"] = ema(m5.close, 50)
    m5["atr_m5"] = atr(m5, 14)
    m5["adx_m5"] = adx(m5, 14)
    m5["ema_dist_atr"] = (m5.ema20_m5 - m5.ema50_m5) / m5.atr_m5.replace(0, np.nan)

    df["_close_ts"] = df.timestamp + pd.Timedelta(minutes=1)
    df = pd.merge_asof(
        df,
        m5[["timestamp", "ema20_m5", "ema50_m5", "adx_m5", "ema_dist_atr"]].rename(
            columns={"timestamp": "_close_ts"}
        ),
        on="_close_ts",
        direction="backward",
    )

    m15 = (
        m1_closed[["open", "high", "low", "close"]]
        .resample("15min", label="right", closed="right")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna()
    )
    m15["atr14"] = atr(m15, 14)
    m15["adx14"] = adx(m15, 14)
    m15["rsi14"] = rsi(m15.close, 14)
    m15["ma20"] = m15.close.rolling(20).mean()
    m15["sd20"] = m15.close.rolling(20).std()

    m15_overlay = m15[["ma20", "sd20"]].reset_index().rename(columns={"timestamp": "_close_ts"})
    df = pd.merge_asof(df, m15_overlay, on="_close_ts", direction="backward")
    df = df.drop(columns=["_close_ts", "_spread_missing"], errors="ignore")

    open_ns = df.timestamp.astype("int64").to_numpy()
    return {
        "df": df,
        "m15": m15,
        "n": len(df),
        "open_ns": open_ns,
        "unix": (open_ns // 1_000_000_000).astype(np.int64),
        "times": df.timestamp.to_numpy(),
        "open": df.open.to_numpy(),
        "high": df.high.to_numpy(),
        "low": df.low.to_numpy(),
        "close": df.close.to_numpy(),
        "spread_pips": df.spread_pips.to_numpy(),
        "spread_missing_bars": spread_missing_count,
    }


def _compute_floating_dd(eq_arr, lo_arr):
    """Peak-to-trough max drawdown using close equity peaks and worst intrabar floating troughs."""
    if len(eq_arr) == 0:
        return 0.0
    peaks = np.maximum.accumulate(eq_arr)
    dd = (lo_arr - peaks) / np.where(peaks > 0, peaks, 1.0) * 100.0
    return float(dd.min())


def _summarize_trades(sub_df, initial_balance, floating_dd_pct=None, closed_dd_pct=None):
    if sub_df.empty:
        return {
            "trades": 0,
            "win_rate_pct": 0.0,
            "profit_factor": None,
            "expectancy_r": None,
            "expectancy_usd": None,
            "net_r": 0.0,
            "net_profit": 0.0,
            "return_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "closed_max_drawdown_pct": 0.0,
            "floating_max_drawdown_pct": 0.0,
            "feasible_trades": 0,
            "tp_count": 0,
            "sl_count": 0,
            "gap_sl_count": 0,
            "average_win_usd": 0.0,
            "average_loss_usd": 0.0,
            "avg_actual_risk_pct": 0.0,
            "avg_spread_pips": 0.0,
            "total_commission": 0.0,
            "median_hold_min": 0.0,
            "max_hold_min": 0.0,
        }
    wins_usd = sub_df.loc[sub_df.net_pnl > 0, "net_pnl"]
    losses_usd = sub_df.loc[sub_df.net_pnl < 0, "net_pnl"]
    gp = float(wins_usd.sum())
    gl = float(abs(losses_usd.sum()))
    pf = gp / gl if gl > 0 else (999.0 if gp > 0 else None)

    base = float(sub_df.balance_after.iloc[0] - sub_df.net_pnl.iloc[0])
    eq_slice = base + sub_df.net_pnl.cumsum()
    peak = np.maximum(base, eq_slice.cummax())
    c_dd = float(((eq_slice - peak) / peak * 100.0).min()) if closed_dd_pct is None else float(closed_dd_pct)
    f_dd = float(floating_dd_pct) if floating_dd_pct is not None else min(c_dd, float(sub_df.max_adverse_dd_pct.min()))

    net_profit = float(sub_df.net_pnl.sum())
    ret_pct = (net_profit / base * 100.0) if base > 0 else 0.0

    return {
        "trades": int(len(sub_df)),
        "win_rate_pct": round(float((sub_df.net_pnl > 0).mean() * 100.0), 2),
        "profit_factor": round(float(pf), 3) if pf is not None else None,
        "expectancy_r": round(float(sub_df.r.mean()), 4),
        "expectancy_usd": round(float(sub_df.net_pnl.mean()), 4),
        "net_r": round(float(sub_df.r.sum()), 3),
        "net_profit": round(net_profit, 2),
        "return_pct": round(ret_pct, 2),
        "max_drawdown_pct": round(f_dd, 2),
        "closed_max_drawdown_pct": round(c_dd, 2),
        "floating_max_drawdown_pct": round(f_dd, 2),
        "feasible_trades": int(sub_df.broker_feasible.sum()),
        "tp_count": int((sub_df.reason == "TP").sum()),
        "sl_count": int((sub_df.reason == "SL").sum()),
        "gap_sl_count": int(sub_df.gap_filled.sum()),
        "average_win_usd": round(float(wins_usd.mean()), 4) if len(wins_usd) else 0.0,
        "average_loss_usd": round(float(losses_usd.mean()), 4) if len(losses_usd) else 0.0,
        "avg_actual_risk_pct": round(float(sub_df.actual_risk_pct.mean()), 3),
        "avg_spread_pips": round(float(sub_df.spread_pips.mean()), 3),
        "total_commission": round(float(sub_df.commission.sum()), 2),
        "median_hold_min": round(float(sub_df.hold_minutes.median()), 1),
        "max_hold_min": round(float(sub_df.hold_minutes.max()), 1),
    }


def _compute_breakdowns(tdf):
    if tdf.empty:
        return {"yearly": [], "monthly": [], "by_hour": [], "by_weekday": []}
    ts = pd.to_datetime(tdf["time"], utc=True)
    work = tdf.copy()
    work["year"] = ts.dt.year
    work["month"] = ts.dt.strftime("%Y-%m")
    work["hour"] = ts.dt.hour
    work["weekday"] = ts.dt.day_name().str[:3]
    work["weekday_num"] = ts.dt.day_of_week

    def agg_group(g):
        w = g.loc[g.net_pnl > 0, "net_pnl"].sum()
        l = abs(g.loc[g.net_pnl < 0, "net_pnl"].sum())
        pf = round(float(w / l), 3) if l > 0 else (999.0 if w > 0 else None)
        return {
            "trades": int(len(g)),
            "win_rate_pct": round(float((g.net_pnl > 0).mean() * 100.0), 2),
            "profit_factor": pf,
            "expectancy_r": round(float(g.r.mean()), 4),
            "net_r": round(float(g.r.sum()), 2),
            "net_pnl": round(float(g.net_pnl.sum()), 2),
        }

    yearly = [{"period": str(k), **agg_group(g)} for k, g in work.groupby("year")]
    monthly = [{"period": str(k), **agg_group(g)} for k, g in work.groupby("month")]
    by_hour = [{"hour": int(k), **agg_group(g)} for k, g in work.groupby("hour")]
    by_weekday = [
        {"day": str(g.weekday.iloc[0]), **agg_group(g)}
        for _, g in work.groupby("weekday_num")
    ]
    return {"yearly": yearly, "monthly": monthly, "by_hour": by_hour, "by_weekday": by_weekday}


def run_backtest(ctx, raw_cfg=None, start_bar=None, end_bar=None, data_source_label="M1 OHLC"):
    """Canonical unified backtest engine with gap-aware fills, floating equity DD, and broker spec checks."""
    cfg = normalize_config(raw_cfg) if raw_cfg is not None else load_config()
    n = ctx["n"]
    warmup = int(cfg["warmup_bars"])
    lo_bound = max(warmup, int(start_bar)) if start_bar is not None else warmup
    hi_bound = min(n, int(end_bar)) if end_bar is not None else n

    m1_open_ns = ctx["open_ns"]
    m1_times = ctx["times"]
    m1_op = ctx["open"]
    m1_hi = ctx["high"]
    m1_lo = ctx["low"]
    m1_cl = ctx["close"]
    m1_spr_pips = ctx["spread_pips"]

    pip = float(cfg["pip_size"])
    slip = float(cfg["slippage_pips"]) * pip
    comm_rt = float(cfg["commission_per_lot_round_turn"])
    tick_size = float(cfg.get("tick_size", 0.00001))
    tick_val = float(cfg.get("tick_value", 1.0))
    contract_size = float(cfg.get("contract_size", 100000.0))
    leverage = max(1.0, float(cfg.get("leverage", 100.0)))
    stop_level_pips = (int(cfg.get("stop_level_points", 0)) * tick_size / pip) if pip > 0 else 0.0

    # Derive pip_value_per_lot from tick_value/tick_size if contract spec is valid, else fallback
    pip_val = float(cfg["pip_value_per_lot"])
    if tick_size > 0 and tick_val > 0 and pip > 0:
        derived_pv = tick_val * (pip / tick_size)
        if np.isfinite(derived_pv) and derived_pv > 0:
            pip_val = derived_pv

    min_lot = float(cfg["min_lot"])
    lot_step = float(cfg["lot_step"])
    max_lot = float(cfg["max_lot"])
    enforce_min_lot = bool(cfg.get("enforce_min_lot", True))
    strategy = cfg.get("strategy", "m15_asian_mr")

    if strategy == "m5_m1_trend":
        df = ctx["df"]
        ema_dist = df.ema_dist_atr.to_numpy()
        e20_m5 = df.ema20_m5.to_numpy()
        e50_m5 = df.ema50_m5.to_numpy()
        trend = np.select(
            [
                (e20_m5 > e50_m5) & (ema_dist >= cfg["ema_distance_min_atr"]),
                (e20_m5 < e50_m5) & (ema_dist <= -cfg["ema_distance_min_atr"]),
            ],
            [1, -1],
            default=0,
        )
        adxv = df.adx_m5.to_numpy()
        rsiv = df.rsi14.to_numpy()
        ar = df.atr_ratio.to_numpy()
        sa = df.spread_atr.to_numpy()
        pb = df.pullback_atr.to_numpy()
        bull = df.bull_candle.to_numpy()
        bear = df.bear_candle.to_numpy()
        atrv = df.atr14.to_numpy()
        look = max(2, int(cfg["swing_lookback"]))
        slw = df.low.shift(1).rolling(look).min().to_numpy()
        sh = df.high.shift(1).rolling(look).max().to_numpy()

        valid = np.isfinite(ar) & np.isfinite(sa) & np.isfinite(pb) & np.isfinite(atrv) & np.isfinite(adxv)
        trend_ok = trend != 0
        adx_ok = adxv >= cfg["adx_min"]
        vol_ok = (ar >= cfg["atr_ratio_min"]) & (ar <= cfg["atr_ratio_max"])
        spread_ok = sa <= cfg["max_spread_to_atr"]
        pull_ok = pb <= cfg["pullback_max_atr"]
        buy = valid & (trend == 1) & adx_ok & vol_ok & spread_ok & pull_ok & (rsiv > 50) & bull & np.isfinite(slw)
        sell = valid & (trend == -1) & adx_ok & vol_ok & spread_ok & pull_ok & (rsiv < 50) & bear & np.isfinite(sh)
        raw_idx = np.flatnonzero(buy | sell)

        diag_base = {
            "bars": n,
            "bar_unit": "M1",
            "data_quality": data_source_label,
            "spread_missing_bars": int(ctx.get("spread_missing_bars", 0)),
            "funnel": [
                {"label": "Trend M5 tersedia", "count": int((valid & trend_ok).sum())},
                {"label": f"Lolos ADX >= {cfg['adx_min']:.0f}", "count": int((valid & trend_ok & adx_ok).sum())},
                {"label": "Lolos ATR regime", "count": int((valid & trend_ok & adx_ok & vol_ok).sum())},
                {"label": f"Lolos spread/ATR <= {cfg['max_spread_to_atr']:.2f}", "count": int((valid & trend_ok & adx_ok & vol_ok & spread_ok).sum())},
                {"label": f"Lolos pullback <= {cfg['pullback_max_atr']:.2f}", "count": int((valid & trend_ok & adx_ok & vol_ok & spread_ok & pull_ok).sum())},
                {"label": "Sinyal final", "count": int(buy.sum() + sell.sum())},
            ],
            "raw_signals": int(len(raw_idx)),
            "buy_raw": int(buy.sum()),
            "sell_raw": int(sell.sum()),
            "final_signal_bars": int(buy.sum() + sell.sum()),
        }

        def iter_candidates():
            for i in raw_idx:
                j = int(i) + 1
                if j < lo_bound or j >= hi_bound - 1:
                    continue
                side = "BUY" if buy[i] else "SELL"
                spr_e = float(m1_spr_pips[j]) * pip
                if side == "BUY":
                    sl_val = float(slw[i]) - cfg["stop_atr_buffer"] * float(atrv[i])
                else:
                    sl_val = float(sh[i]) + cfg["stop_atr_buffer"] * float(atrv[i]) + spr_e
                yield int(i), j, side, sl_val, int(trend[i]), float(rsiv[i]), float(adxv[i])

    else:
        m15 = ctx["m15"]
        cl15 = m15.close.to_numpy()
        ma = m15.ma20.to_numpy()
        sd = m15.sd20.to_numpy()
        adxv = m15.adx14.to_numpy()
        rsiv = m15.rsi14.to_numpy()
        atrv = m15.atr14.to_numpy()
        hrs = m15.index.hour.to_numpy()
        sig_times_ns = m15.index.astype("int64").to_numpy()

        valid = np.isfinite(ma) & np.isfinite(sd) & np.isfinite(adxv) & np.isfinite(rsiv) & np.isfinite(atrv) & (atrv > 0)
        sess_ok = _hour_mask(hrs, cfg["session_start_hour"], cfg["session_end_hour"])
        adx_ok = adxv <= cfg["adx_max"]
        bb_low = ma - cfg["bb_std"] * sd
        bb_high = ma + cfg["bb_std"] * sd
        rsi_os = cfg["rsi_oversold"]
        rsi_ob = 100.0 - rsi_os

        buy = valid & sess_ok & adx_ok & (cl15 < bb_low) & (rsiv < rsi_os)
        sell = valid & sess_ok & adx_ok & (cl15 > bb_high) & (rsiv > rsi_ob)
        raw_idx = np.flatnonzero(buy | sell)
        max_gap_ns = 120 * 1_000_000_000

        diag_base = {
            "bars": int(len(m15)),
            "bar_unit": "M15",
            "data_quality": data_source_label,
            "spread_missing_bars": int(ctx.get("spread_missing_bars", 0)),
            "funnel": [
                {"label": f"Sesi aktif ({int(cfg['session_start_hour']):02d}-{int(cfg['session_end_hour']):02d} UTC)", "count": int((valid & sess_ok).sum())},
                {"label": f"ADX <= {cfg['adx_max']:.0f}", "count": int((valid & sess_ok & adx_ok).sum())},
                {"label": f"Bollinger (±{cfg['bb_std']:.1f} SD)", "count": int((valid & sess_ok & adx_ok & ((cl15 < bb_low) | (cl15 > bb_high))).sum())},
                {"label": f"RSI < {rsi_os:.0f} / > {rsi_ob:.0f}", "count": int(len(raw_idx))},
            ],
            "raw_signals": int(len(raw_idx)),
            "buy_raw": int(buy.sum()),
            "sell_raw": int(sell.sum()),
            "final_signal_bars": int(len(raw_idx)),
        }

        def iter_candidates():
            for sig_i in raw_idx:
                t_close = sig_times_ns[sig_i]
                j = int(np.searchsorted(m1_open_ns, t_close, side="left"))
                if j < lo_bound or j >= hi_bound - 1:
                    continue
                if (m1_open_ns[j] - t_close) > max_gap_ns:
                    continue
                side = "BUY" if buy[sig_i] else "SELL"
                spr_e = float(m1_spr_pips[j]) * pip
                if side == "BUY":
                    sl_val = float(cl15[sig_i]) - cfg["sl_atr_mult"] * float(atrv[sig_i])
                else:
                    sl_val = float(cl15[sig_i]) + cfg["sl_atr_mult"] * float(atrv[sig_i]) + spr_e
                yield j - 1, j, side, sl_val, 0, float(rsiv[sig_i]), float(adxv[sig_i])

    # Validate broker specification once before executing
    spec_valid = (pip > 0 and pip_val > 0 and min_lot > 0 and lot_step >= 0 and contract_size > 0)

    balance = float(cfg["initial_balance"])
    trades = []
    rejects = []
    equity_points = [{"bar_index": lo_bound, "time": pd.Timestamp(m1_times[lo_bound]).isoformat(), "equity": round(balance, 4), "floating_low": round(balance, 4)}]

    # Track daily equity and global floating equity peak-to-trough
    current_day = None
    day_start_equity = balance
    day_trades = 0
    day_losses = 0
    consecutive_losses = 0
    last_exit = -1
    global_peak_equity = balance
    global_floating_dd_pct = 0.0
    split_peak = {"DEVELOPMENT": balance, "VALIDATION": balance, "FINAL TEST": balance}
    split_fdd = {"DEVELOPMENT": 0.0, "VALIDATION": 0.0, "FINAL TEST": 0.0}

    dev_cut = int(n * 0.6)
    val_cut = int(n * 0.8)

    def _split_name(bar_idx):
        if bar_idx < dev_cut:
            return "DEVELOPMENT"
        if bar_idx < val_cut:
            return "VALIDATION"
        return "FINAL TEST"

    for sig_m1_idx, j, side, sl, tr_val, rsi_val, adx_val in iter_candidates():
        if j <= last_exit:
            continue

        ts_entry = pd.Timestamp(m1_times[j])
        day = ts_entry.date()
        if current_day != day:
            current_day = day
            day_start_equity = balance
            day_trades = 0
            day_losses = 0
            consecutive_losses = 0

        if not spec_valid:
            rejects.append({"index": sig_m1_idx, "time": ts_entry.isoformat(), "side": side, "reason": "Spesifikasi broker tidak valid"})
            continue

        spr_pips_entry = float(m1_spr_pips[j])
        if strategy != "m5_m1_trend" and spr_pips_entry > cfg["max_spread_pips"]:
            rejects.append({"index": sig_m1_idx, "time": ts_entry.isoformat(), "side": side, "reason": "Spread entry melebihi batas"})
            continue
        if day_trades >= cfg["max_trades_per_day"]:
            rejects.append({"index": sig_m1_idx, "time": ts_entry.isoformat(), "side": side, "reason": "Batas transaksi harian"})
            continue
        if int(cfg.get("max_losses_per_day", 0)) > 0 and day_losses >= int(cfg["max_losses_per_day"]):
            rejects.append({"index": sig_m1_idx, "time": ts_entry.isoformat(), "side": side, "reason": "Batas maksimum rugi per hari"})
            continue
        if balance <= 0 or (day_start_equity - balance) / max(day_start_equity, 1e-9) >= cfg["max_daily_loss"]:
            rejects.append({"index": sig_m1_idx, "time": ts_entry.isoformat(), "side": side, "reason": "Batas kerugian harian"})
            continue
        if consecutive_losses >= cfg["max_consecutive_losses"]:
            rejects.append({"index": sig_m1_idx, "time": ts_entry.isoformat(), "side": side, "reason": "Batas loss beruntun"})
            continue

        spr_e = spr_pips_entry * pip
        if side == "BUY":
            entry = float(m1_op[j]) + spr_e + slip
            risk_price = entry - sl
            tp = entry + cfg["target_rr"] * risk_price
        else:
            entry = float(m1_op[j]) - slip
            risk_price = sl - entry
            tp = entry - cfg["target_rr"] * risk_price

        if not np.isfinite(risk_price) or risk_price <= 0:
            continue
        risk_pips = risk_price / pip

        if stop_level_pips > 0 and risk_pips < stop_level_pips:
            rejects.append({"index": sig_m1_idx, "time": ts_entry.isoformat(), "side": side, "reason": "Jarak SL di bawah stop level broker"})
            continue
        if strategy != "m5_m1_trend" and (risk_pips < cfg["min_risk_pips"] or risk_pips > cfg["max_risk_pips"]):
            rejects.append({"index": sig_m1_idx, "time": ts_entry.isoformat(), "side": side, "reason": "Jarak SL di luar rentang min/max"})
            continue

        risk_cash = balance * float(cfg["risk_per_trade"])
        loss_per_lot = risk_pips * pip_val
        raw_lot = risk_cash / loss_per_lot if loss_per_lot > 0 else 0.0
        lot = round_lot(raw_lot, lot_step)
        feasible = (lot + 1e-10) >= min_lot

        if enforce_min_lot and not feasible:
            rejects.append({"index": sig_m1_idx, "time": ts_entry.isoformat(), "side": side, "reason": "Lot di bawah minimum lot broker"})
            continue

        exec_lot = min(lot, max_lot) if feasible else raw_lot
        actual_risk = loss_per_lot * exec_lot
        if enforce_min_lot and actual_risk > risk_cash * 1.001:
            rejects.append({"index": sig_m1_idx, "time": ts_entry.isoformat(), "side": side, "reason": "Risiko lot melebihi batas"})
            continue

        margin_req = (exec_lot * contract_size * entry) / leverage
        if margin_req > balance:
            rejects.append({"index": sig_m1_idx, "time": ts_entry.isoformat(), "side": side, "reason": "Margin tidak mencukupi"})
            continue

        extra_cost_pips = 2.0 * float(cfg["slippage_pips"])
        est_cost = extra_cost_pips * pip_val * exec_lot + comm_rt * exec_lot
        est_reward = float(cfg["target_rr"]) * actual_risk - est_cost
        est_risk = actual_risk + est_cost
        if est_reward <= 0 or (est_reward / est_risk) < float(cfg["min_rr"]):
            rejects.append({"index": sig_m1_idx, "time": ts_entry.isoformat(), "side": side, "reason": "Net RR setelah biaya di bawah ambang"})
            continue

        # Gap-aware intrabar M1 execution + floating drawdown tracking
        exit_j = hi_bound - 1
        reason = "END_OF_DATA"
        gap_filled = False
        exit_price = (float(m1_cl[exit_j]) - slip) if side == "BUY" else (float(m1_cl[exit_j]) + float(m1_spr_pips[exit_j]) * pip + slip)

        trade_worst_eq = balance
        cur_split = _split_name(j)
        if balance > global_peak_equity:
            global_peak_equity = balance
        if balance > split_peak[cur_split]:
            split_peak[cur_split] = balance

        for k in range(j, hi_bound):
            spr_k = float(m1_spr_pips[k]) * pip
            op_k = float(m1_op[k])
            hi_k = float(m1_hi[k])
            lo_k = float(m1_lo[k])
            cl_k = float(m1_cl[k])

            # 1) Check open gap through SL first (realistic gap execution!)
            if side == "BUY":
                if op_k <= sl:
                    exit_j, reason, exit_price, gap_filled = k, "SL", op_k - slip, True
                    break
                # Worst intrabar mark-to-market before exit
                worst_px = max(sl, lo_k) - slip
                if lo_k <= sl:
                    exit_j, reason, exit_price = k, "SL", sl - slip
                    break
                if hi_k >= tp:
                    # Conservative: check worst floating on this bar first, then TP fill
                    eq_worst_k = balance + ((worst_px - entry) / pip) * pip_val * exec_lot - comm_rt * exec_lot
                    trade_worst_eq = min(trade_worst_eq, eq_worst_k)
                    exit_j, reason, exit_price = k, "TP", tp - slip
                    break
            else:
                ask_op_k = op_k + spr_k
                if ask_op_k >= sl:
                    exit_j, reason, exit_price, gap_filled = k, "SL", ask_op_k + slip, True
                    break
                ask_hi_k = hi_k + spr_k
                ask_lo_k = lo_k + spr_k
                worst_px = min(sl, ask_hi_k) + slip
                if ask_hi_k >= sl:
                    exit_j, reason, exit_price = k, "SL", sl + slip
                    break
                if ask_lo_k <= tp:
                    eq_worst_k = balance + ((entry - worst_px) / pip) * pip_val * exec_lot - comm_rt * exec_lot
                    trade_worst_eq = min(trade_worst_eq, eq_worst_k)
                    exit_j, reason, exit_price = k, "TP", tp + slip
                    break

            # Still open at end of bar k: update floating worst & check daily equity lock
            eq_worst_k = balance + (
                ((worst_px - entry) if side == "BUY" else (entry - worst_px)) / pip
            ) * pip_val * exec_lot - comm_rt * exec_lot
            trade_worst_eq = min(trade_worst_eq, eq_worst_k)
            k_day = pd.Timestamp(m1_times[k]).date()
            if k_day != current_day:
                eq_close_k = balance + (
                    (((cl_k - slip) - entry) if side == "BUY" else (entry - (cl_k + spr_k + slip))) / pip
                ) * pip_val * exec_lot - comm_rt * exec_lot
                current_day = k_day
                day_start_equity = eq_close_k
                day_trades = 0
                day_losses = 0
                consecutive_losses = 0

        pnl_pips = ((exit_price - entry) if side == "BUY" else (entry - exit_price)) / pip
        gross = pnl_pips * pip_val * exec_lot
        commission = comm_rt * exec_lot
        net = gross - commission
        balance_before = balance
        balance += net
        trade_worst_eq = min(trade_worst_eq, balance)

        # Update floating drawdowns
        dd_trade_global = ((trade_worst_eq - global_peak_equity) / global_peak_equity * 100.0) if global_peak_equity > 0 else 0.0
        global_floating_dd_pct = min(global_floating_dd_pct, dd_trade_global)
        if balance > global_peak_equity:
            global_peak_equity = balance

        dd_trade_split = ((trade_worst_eq - split_peak[cur_split]) / split_peak[cur_split] * 100.0) if split_peak[cur_split] > 0 else 0.0
        split_fdd[cur_split] = min(split_fdd[cur_split], dd_trade_split)
        if balance > split_peak[cur_split]:
            split_peak[cur_split] = balance

        adverse_trade_dd = ((trade_worst_eq - balance_before) / balance_before * 100.0) if balance_before > 0 else 0.0
        r_mult = net / actual_risk if actual_risk > 0 else 0.0
        actual_risk_pct = (actual_risk / balance_before * 100.0) if balance_before > 0 else 0.0

        ts_exit = pd.Timestamp(m1_times[exit_j])
        hold_min = max(1.0, (ts_exit - ts_entry).total_seconds() / 60.0)

        trades.append({
            "id": len(trades) + 1,
            "index": int(sig_m1_idx),
            "entry_index": int(j),
            "exit_index": int(exit_j),
            "time": ts_entry.isoformat(),
            "exit_time": ts_exit.isoformat(),
            "hold_minutes": round(hold_min, 1),
            "side": side,
            "entry": float(entry),
            "sl": float(sl),
            "tp": float(tp),
            "exit": float(exit_price),
            "reason": reason,
            "gap_filled": bool(gap_filled),
            "lot": round(float(exec_lot), 4),
            "lot_needed": round(float(raw_lot), 4),
            "margin_required": round(float(margin_req), 2),
            "broker_feasible": bool(feasible),
            "risk_pips": round(float(risk_pips), 2),
            "actual_risk_pct": round(float(actual_risk_pct), 4),
            "pnl_pips": round(float(pnl_pips), 2),
            "r": round(float(r_mult), 4),
            "gross_pnl": round(float(gross), 4),
            "commission": round(float(commission), 4),
            "net_pnl": round(float(net), 4),
            "balance_after": round(float(balance), 4),
            "max_adverse_dd_pct": round(float(adverse_trade_dd), 3),
            "trend": tr_val,
            "rsi": round(rsi_val, 2),
            "adx": round(adx_val, 2),
            "spread_pips": round(spr_pips_entry, 2),
        })
        equity_points.append({
            "bar_index": int(exit_j),
            "time": ts_exit.isoformat(),
            "equity": round(balance, 4),
            "floating_low": round(trade_worst_eq, 4),
        })
        day_trades += 1
        if net < 0:
            day_losses += 1
            consecutive_losses += 1
        else:
            consecutive_losses = 0
        last_exit = exit_j

    tdf = pd.DataFrame(trades)
    if not tdf.empty:
        tdf["split"] = np.where(
            tdf.entry_index < dev_cut,
            "DEVELOPMENT",
            np.where(tdf.entry_index < val_cut, "VALIDATION", "FINAL TEST"),
        )

    if tdf.empty:
        closed_dd = 0.0
    else:
        bal_seq = np.concatenate([[float(cfg["initial_balance"])], tdf.balance_after.to_numpy()])
        peak_seq = np.maximum.accumulate(bal_seq)
        closed_dd = float(((bal_seq - peak_seq) / peak_seq * 100.0).min())

    overall = _summarize_trades(
        tdf,
        float(cfg["initial_balance"]),
        floating_dd_pct=global_floating_dd_pct,
        closed_dd_pct=closed_dd,
    )
    overall["initial_balance"] = round(float(cfg["initial_balance"]), 2)
    overall["final_balance"] = round(float(balance), 2)

    splits = {}
    for s_name in ["DEVELOPMENT", "VALIDATION", "FINAL TEST"]:
        sub = tdf[tdf.split == s_name] if not tdf.empty else tdf
        splits[s_name] = _summarize_trades(
            sub,
            float(cfg["initial_balance"]),
            floating_dd_pct=split_fdd[s_name] if not sub.empty else 0.0,
        )

    reject_reasons = {}
    for r in rejects:
        reject_reasons[r["reason"]] = reject_reasons.get(r["reason"], 0) + 1

    diag = {
        **diag_base,
        "trade_count": len(trades),
        "reject_count": len(rejects),
        "reject_reasons": reject_reasons,
        "broker_feasible": int(sum(1 for t in trades if t["broker_feasible"])),
    }

    summary = {
        "strategy": strategy,
        "overall": overall,
        "splits": splits,
        "breakdowns": _compute_breakdowns(tdf),
        "config": cfg.copy(),
        "diagnostics": diag,
    }
    return trades, rejects, equity_points, summary


def run_stress_tests(ctx, cfg):
    """Run standardized execution cost stress tests on the active strategy."""
    scenarios = [
        ("Zero extra cost (spread only)", 0.0, 0.0),
        ("Baseline (0.2 pip slip, $0 comm)", float(cfg["slippage_pips"]), float(cfg["commission_per_lot_round_turn"])),
        ("Moderate ECN (0.3 slip, $5/lot)", 0.3, 5.0),
        ("Heavy Stress (0.3 slip, $7/lot)", 0.3, 7.0),
        ("Extreme Stress (0.5 slip, $10/lot)", 0.5, 10.0),
    ]
    out = []
    for label, slip_p, comm_usd in scenarios:
        sc_cfg = cfg.copy()
        sc_cfg["slippage_pips"] = slip_p
        sc_cfg["commission_per_lot_round_turn"] = comm_usd
        _, _, _, s = run_backtest(ctx, sc_cfg)
        ov = s["overall"]
        out.append({
            "scenario": label,
            "slippage_pips": slip_p,
            "commission_per_lot": comm_usd,
            "trades": ov["trades"],
            "win_rate_pct": ov["win_rate_pct"],
            "profit_factor": ov["profit_factor"],
            "expectancy_r": ov["expectancy_r"],
            "net_profit": ov["net_profit"],
            "return_pct": ov["return_pct"],
            "max_drawdown_pct": ov["max_drawdown_pct"],
            "final_test_pf": s["splits"]["FINAL TEST"]["profit_factor"],
        })
    return out


def _simulate_mc_paths(trades, cfg, n_sims=2000, block_size=1, seed=42):
    """Actual-lot-sizing Monte Carlo (supports IID block_size=1 and Block Bootstrap block_size>1)."""
    n_trades = len(trades)
    if n_trades == 0:
        return {"simulations": 0}

    rng = np.random.default_rng(seed)
    init_bal = float(cfg["initial_balance"])
    risk_pct = float(cfg["risk_per_trade"])
    pip_val = float(cfg["pip_value_per_lot"])
    tick_size = float(cfg.get("tick_size", 0.00001))
    tick_val = float(cfg.get("tick_value", 1.0))
    pip = float(cfg.get("pip_size", 0.0001))
    if tick_size > 0 and tick_val > 0 and pip > 0:
        pip_val = tick_val * (pip / tick_size)
    min_lot = float(cfg["min_lot"])
    lot_step = float(cfg["lot_step"])
    max_lot = float(cfg["max_lot"])
    comm_rt = float(cfg["commission_per_lot_round_turn"])
    enforce_min = bool(cfg.get("enforce_min_lot", True))

    pnl_pips_arr = np.array([t["pnl_pips"] for t in trades], dtype=float)
    risk_pips_arr = np.array([t["risk_pips"] for t in trades], dtype=float)

    # Sample index matrix (n_sims, n_trades) using IID or circular block bootstrap
    if block_size <= 1:
        idx_mat = rng.integers(0, n_trades, size=(n_sims, n_trades))
    else:
        n_blocks = int(np.ceil(n_trades / block_size))
        starts = rng.integers(0, n_trades, size=(n_sims, n_blocks))
        offsets = np.arange(block_size)[None, None, :]
        idx_mat = ((starts[:, :, None] + offsets) % n_trades).reshape(n_sims, n_blocks * block_size)[:, :n_trades]

    finals = np.empty(n_sims, dtype=float)
    max_dds = np.empty(n_sims, dtype=float)
    max_streaks = np.empty(n_sims, dtype=int)

    for s_i in range(n_sims):
        bal = init_bal
        peak = init_bal
        worst_dd = 0.0
        streak = 0
        best_streak = 0
        for idx in idx_mat[s_i]:
            rp = risk_pips_arr[idx]
            pp = pnl_pips_arr[idx]
            loss_per_lot = rp * pip_val
            raw_lot = (bal * risk_pct) / loss_per_lot if loss_per_lot > 0 else 0.0
            lot = np.floor(raw_lot / lot_step + 1e-12) * lot_step if lot_step > 0 else raw_lot
            if enforce_min and lot + 1e-10 < min_lot:
                continue
            exec_lot = min(lot, max_lot) if (lot + 1e-10 >= min_lot) else raw_lot
            net = pp * pip_val * exec_lot - comm_rt * exec_lot
            bal += net
            if bal > peak:
                peak = bal
            dd = (bal - peak) / peak * 100.0 if peak > 0 else 0.0
            if dd < worst_dd:
                worst_dd = dd
            if net < 0:
                streak += 1
                if streak > best_streak:
                    best_streak = streak
            else:
                streak = 0
            if bal <= 0:
                bal = 0.0
                break
        finals[s_i] = bal
        max_dds[s_i] = worst_dd
        max_streaks[s_i] = best_streak

    return {
        "simulations": int(n_sims),
        "block_size": int(block_size),
        "trades_per_sim": int(n_trades),
        "prob_profitable_pct": round(float((finals > init_bal).mean() * 100.0), 2),
        "final_balance_p5": round(float(np.percentile(finals, 5)), 2),
        "final_balance_p50": round(float(np.percentile(finals, 50)), 2),
        "final_balance_p95": round(float(np.percentile(finals, 95)), 2),
        "max_dd_p50_pct": round(float(np.percentile(max_dds, 50)), 2),
        "max_dd_p95_pct": round(float(np.percentile(max_dds, 5)), 2),
        "max_loss_streak_p50": int(np.percentile(max_streaks, 50)),
        "max_loss_streak_p95": int(np.percentile(max_streaks, 95)),
    }


def run_monte_carlo(trades, initial_balance=None, risk_per_trade=None, n_sims=2000, seed=42, cfg=None):
    """Run both actual-lot-sizing IID Monte Carlo and Block-Bootstrap (block=5) Monte Carlo."""
    if not trades:
        return {"simulations": 0}
    use_cfg = (cfg or FALLBACK_CONFIG).copy()
    if initial_balance is not None:
        use_cfg["initial_balance"] = float(initial_balance)
    if risk_per_trade is not None:
        use_cfg["risk_per_trade"] = float(risk_per_trade)
    iid = _simulate_mc_paths(trades, use_cfg, n_sims=n_sims, block_size=1, seed=seed)
    block = _simulate_mc_paths(trades, use_cfg, n_sims=n_sims, block_size=5, seed=seed + 1)
    return {
        **iid,
        "block_bootstrap": block,
    }


def run_walk_forward(ctx, cfg):
    """Evaluate fixed strategy rules sequentially across half-year chronological periods."""
    df = ctx["df"]
    ts = df["timestamp"]
    periods = [
        ("2023-H1", "2023-01-01", "2023-07-01"),
        ("2023-H2", "2023-07-01", "2024-01-01"),
        ("2024-H1", "2024-01-01", "2024-07-01"),
        ("2024-H2", "2024-07-01", "2025-01-01"),
        ("2025-H1", "2025-01-01", "2025-07-01"),
        ("2025-H2", "2025-07-01", "2026-01-01"),
    ]
    rows = []
    for label, s_str, e_str in periods:
        s_ts = pd.Timestamp(s_str, tz="UTC")
        e_ts = pd.Timestamp(e_str, tz="UTC")
        s_idx = int(ts.searchsorted(s_ts, side="left"))
        e_idx = int(ts.searchsorted(e_ts, side="left"))
        if e_idx - s_idx < 1000:
            continue
        _, _, _, res = run_backtest(ctx, cfg, start_bar=s_idx, end_bar=e_idx)
        ov = res["overall"]
        rows.append({
            "window": label,
            "trades": ov["trades"],
            "win_rate_pct": ov["win_rate_pct"],
            "profit_factor": ov["profit_factor"],
            "expectancy_r": ov["expectancy_r"],
            "net_profit": ov["net_profit"],
            "max_drawdown_pct": ov["max_drawdown_pct"],
        })
    return rows


def run_parameter_sensitivity(ctx, cfg):
    """Test parameter neighbors strictly on DEVELOPMENT + VALIDATION (never touching FINAL TEST)."""
    n = ctx["n"]
    dev_end = int(n * 0.6)
    val_end = int(n * 0.8)
    rows = []
    if cfg.get("strategy") == "m5_m1_trend":
        for adx_m in [25.0, 32.0, 38.0]:
            for rr in [2.5, 3.5]:
                for lb in [15, 25, 40]:
                    c = cfg.copy()
                    c.update({"adx_min": adx_m, "target_rr": rr, "swing_lookback": lb})
                    _, _, _, d = run_backtest(ctx, c, start_bar=cfg["warmup_bars"], end_bar=dev_end)
                    _, _, _, v = run_backtest(ctx, c, start_bar=dev_end, end_bar=val_end)
                    rows.append({
                        "label": f"adx>={adx_m:.0f}, lb={lb}, rr={rr:.1f}",
                        "dev_trades": d["overall"]["trades"],
                        "dev_pf": d["overall"]["profit_factor"],
                        "dev_exp_r": d["overall"]["expectancy_r"],
                        "val_trades": v["overall"]["trades"],
                        "val_pf": v["overall"]["profit_factor"],
                        "val_exp_r": v["overall"]["expectancy_r"],
                    })
    else:
        for bb in [2.0, 2.2]:
            for adx_m in [25.0, 30.0, 35.0]:
                for rr in [1.5, 1.8, 2.0]:
                    c = cfg.copy()
                    c.update({"bb_std": bb, "adx_max": adx_m, "target_rr": rr})
                    _, _, _, d = run_backtest(ctx, c, start_bar=cfg["warmup_bars"], end_bar=dev_end)
                    _, _, _, v = run_backtest(ctx, c, start_bar=dev_end, end_bar=val_end)
                    rows.append({
                        "label": f"bb={bb:.1f}, adx<={adx_m:.0f}, rr={rr:.1f}",
                        "dev_trades": d["overall"]["trades"],
                        "dev_pf": d["overall"]["profit_factor"],
                        "dev_exp_r": d["overall"]["expectancy_r"],
                        "val_trades": v["overall"]["trades"],
                        "val_pf": v["overall"]["profit_factor"],
                        "val_exp_r": v["overall"]["expectancy_r"],
                    })
    return rows
