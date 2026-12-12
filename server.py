from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
from pathlib import Path
import json
import sys
import threading
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
MT5_PY_DIR = PROJECT_ROOT / "mt5_connector" / "python"
for p in (PROJECT_ROOT, MT5_PY_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import engine  # noqa: E402
from forward_test import ForwardTester  # noqa: E402
from historical_downloader import download_and_adapt_mt5_history, load_saved_manifest  # noqa: E402
from tick_processor import simulate_broker_backtest_with_ticks  # noqa: E402

CSV_PATH = PROJECT_ROOT / "EURUSD_M1.csv"
if not CSV_PATH.exists():
    CSV_PATH = ROOT / "EURUSD_M1.csv"
CONFIG_PATH = PROJECT_ROOT / "config.json"
LOCK = threading.RLock()

BASE_CFG = engine.load_config(CONFIG_PATH if CONFIG_PATH.exists() else None)
print(f"Loading EURUSD M1 data from {CSV_PATH}...")
CTX = engine.prepare_market_context(CSV_PATH, spread_default=BASE_CFG["spread_pips_default"])
df = CTX["df"]
print(
    f"Loaded {CTX['n']:,} bars ({len(CTX['m15']):,} M15 bars) from "
    f"{df.timestamp.iloc[0]} to {df.timestamp.iloc[-1]}"
)

FORWARD_RUNNER = ForwardTester()

state = {
    "config": BASE_CFG.copy(),
    "trades": [],
    "rejects": [],
    "equity": [],
    "summary": {},
    "analysis": None,
    "broker_backtest": None,
}


def apply_config(newcfg=None):
    cfg = engine.load_config(CONFIG_PATH if CONFIG_PATH.exists() else None)
    if newcfg:
        cfg = engine.normalize_config(newcfg, base=cfg)
    trades, rejects, equity_points, summary = engine.run_backtest(CTX, cfg)
    with LOCK:
        state.update({
            "config": cfg,
            "trades": trades,
            "rejects": rejects,
            "equity": equity_points,
            "summary": summary,
            "analysis": None,
        })
    return summary


apply_config()


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def _json(self, obj, code=200):
        raw = json.dumps(obj, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_body(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        return json.loads(body or b"{}")

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path == "/api/meta":
            with LOCK:
                summary = state["summary"]
                equity = state["equity"]
            self._json({
                "bars": CTX["n"],
                "start": df.timestamp.iloc[0].isoformat(),
                "end": df.timestamp.iloc[-1].isoformat(),
                "columns": list(df.columns),
                "summary": summary,
                "equity": equity,
            })
            return

        if u.path == "/api/candles":
            start = max(0, int(q.get("start", [max(0, CTX["n"] - 1500)])[0]))
            limit = min(10000, max(100, int(q.get("limit", [1500])[0])))
            end = min(CTX["n"], start + limit)
            with LOCK:
                bb_std = float(state["config"].get("bb_std", 2.2))
            chunk = df.iloc[start:end]
            times = CTX["unix"][start:end]
            op = CTX["open"][start:end]
            hi = CTX["high"][start:end]
            lo = CTX["low"][start:end]
            cl = CTX["close"][start:end]
            e20v = chunk.ema20.to_numpy()
            e50v = chunk.ema50.to_numpy()
            ma20v = chunk.ma20.to_numpy()
            sd20v = chunk.sd20.to_numpy()

            candles = [
                {"time": int(t), "open": float(o), "high": float(h), "low": float(l), "close": float(c)}
                for t, o, h, l, c in zip(times, op, hi, lo, cl)
            ]
            e20 = [{"time": int(t), "value": float(v)} for t, v in zip(times, e20v) if np.isfinite(v)]
            e50 = [{"time": int(t), "value": float(v)} for t, v in zip(times, e50v) if np.isfinite(v)]
            bb_u = [
                {"time": int(t), "value": float(m + bb_std * s)}
                for t, m, s in zip(times, ma20v, sd20v)
                if np.isfinite(m) and np.isfinite(s)
            ]
            bb_l = [
                {"time": int(t), "value": float(m - bb_std * s)}
                for t, m, s in zip(times, ma20v, sd20v)
                if np.isfinite(m) and np.isfinite(s)
            ]
            self._json({
                "start": start,
                "end": end,
                "total": CTX["n"],
                "candles": candles,
                "ema20": e20,
                "ema50": e50,
                "bb_upper": bb_u,
                "bb_lower": bb_l,
            })
            return

        if u.path == "/api/trades":
            start = int(q.get("start", [0])[0])
            end = int(q.get("end", [CTX["n"]])[0])
            with LOCK:
                ts = state["trades"]
                rs = state.get("rejects", [])
            out = [t for t in ts if start <= t["entry_index"] < end]
            self._json({"trades": out, "rejected": rs[:500]})
            return

        if u.path == "/api/equity":
            with LOCK:
                self._json({"equity": state["equity"]})
            return

        if u.path == "/api/summary":
            with LOCK:
                self._json(state["summary"])
            return

        if u.path == "/api/export":
            with LOCK:
                t = state["trades"]
            self._json({"trades": t})
            return

        if u.path == "/api/analyze":
            with LOCK:
                cached = state["analysis"]
                cfg = state["config"].copy()
                trades = list(state["trades"])
            if cached is None:
                analysis = {
                    "stress_tests": engine.run_stress_tests(CTX, cfg),
                    "monte_carlo": engine.run_monte_carlo(trades, cfg=cfg, n_sims=2000),
                    "walk_forward": engine.run_walk_forward(CTX, cfg),
                    "sensitivity": engine.run_parameter_sensitivity(CTX, cfg),
                }
                with LOCK:
                    if state["config"] == cfg:
                        state["analysis"] = analysis
                cached = analysis
            self._json(cached)
            return

        if u.path == "/api/mt5/status":
            with LOCK:
                step_res = FORWARD_RUNNER.step()
                manifest = load_saved_manifest()
                broker_bt = state.get("broker_backtest")
            self._json({
                "paper_only": True,
                "heartbeat": step_res["heartbeat"],
                "spec": step_res["spec"],
                "forward": step_res["snapshot"],
                "manifest": manifest,
                "broker_backtest": broker_bt,
            })
            return

        return super().do_GET()

    def do_POST(self):
        if self.path == "/api/run":
            try:
                cfg = self._read_body()
                summary = apply_config(cfg)
                with LOCK:
                    equity = state["equity"]
                self._json({"summary": summary, "equity": equity})
            except Exception as e:
                self._json({"error": str(e)}, 400)
            return

        if self.path == "/api/mt5/forward_step":
            try:
                body = self._read_body()
                if body.get("bridge_dir"):
                    FORWARD_RUNNER.reader.set_bridge_dir(body["bridge_dir"])
                with LOCK:
                    step_res = FORWARD_RUNNER.step()
                self._json(step_res)
            except Exception as e:
                self._json({"error": str(e)}, 400)
            return

        if self.path == "/api/mt5/import":
            try:
                body = self._read_body()
                bdir = body.get("bridge_dir") or (str(FORWARD_RUNNER.reader.bridge_dir) if FORWARD_RUNNER.reader.bridge_dir else "auto")
                manifest = download_and_adapt_mt5_history(bdir, body.get("start_utc"), body.get("end_utc"))
                self._json(manifest)
            except Exception as e:
                self._json({"error": str(e)}, 400)
            return

        if self.path == "/api/mt5/backtest_broker":
            try:
                manifest = load_saved_manifest()
                if not manifest or not manifest.get("adapted_m1_path"):
                    self._json({"error": "Belum ada data historis broker MT5. Klik Import Data MT5 terlebih dahulu."}, 400)
                    return
                m1_df = engine.load_market_data(manifest["adapted_m1_path"])
                ticks_df = pd.read_csv(manifest["adapted_ticks_path"]) if manifest.get("adapted_ticks_path") else None
                with LOCK:
                    cfg = state["config"].copy()
                spec = manifest.get("symbol_spec")
                if spec:
                    cfg.update({
                        "contract_size": float(spec.get("contract_size", cfg["contract_size"])),
                        "tick_size": float(spec.get("trade_tick_size", cfg["tick_size"])),
                        "tick_value": float(spec.get("trade_tick_value", cfg["tick_value"])),
                        "pip_size": float(spec.get("pip_size", cfg["pip_size"])),
                        "pip_value_per_lot": float(spec.get("pip_value_per_lot", cfg["pip_value_per_lot"])),
                        "min_lot": float(spec.get("volume_min", cfg["min_lot"])),
                        "lot_step": float(spec.get("volume_step", cfg["lot_step"])),
                        "max_lot": float(spec.get("volume_max", cfg["max_lot"])),
                        "stop_level_points": int(spec.get("stops_level", 0)),
                        "leverage": float(spec.get("leverage", cfg["leverage"])),
                        "account_currency": str(spec.get("account_currency", cfg["account_currency"])),
                    })
                res = simulate_broker_backtest_with_ticks(m1_df, ticks_df, cfg)
                with LOCK:
                    state["broker_backtest"] = res["summary"]
                    dukascopy_ov = state["summary"]["overall"]
                self._json({"broker_summary": res["summary"], "dukascopy_baseline": dukascopy_ov})
            except Exception as e:
                self._json({"error": str(e)}, 400)
            return

        self._json({"error": "not found"}, 404)


if __name__ == "__main__":
    print("Open http://127.0.0.1:8000")
    ThreadingHTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
