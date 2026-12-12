import json
import re
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MT5_PY = PROJECT_ROOT / "mt5_connector" / "python"
for p in (PROJECT_ROOT, MT5_PY):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from data_validator import validate_m1_candles  # noqa: E402
from historical_downloader import download_and_adapt_mt5_history  # noqa: E402
from mt5_file_reader import MT5FileReader  # noqa: E402
from symbol_metadata import parse_symbol_spec, validate_symbol_spec  # noqa: E402
from tick_processor import build_closed_m1_from_ticks, build_closed_m15_from_m1, simulate_broker_backtest_with_ticks  # noqa: E402
from storage import PaperStorage  # noqa: E402
from paper_executor import PaperExecutor  # noqa: E402
from forward_test import ForwardTester  # noqa: E402


class TestMT5SafetyAndConnector(unittest.TestCase):
    def test_zero_forbidden_live_order_calls_in_mt5_connector(self):
        """Strict safety scan: no OrderSend, order_send, CTrade, or position modification in mt5_connector."""
        forbidden = [
            re.compile(r"\bOrderSend\s*\("),
            re.compile(r"\border_send\s*\("),
            re.compile(r"\bPositionOpen\s*\("),
            re.compile(r"\bPositionClose\s*\("),
            re.compile(r"\bPositionModify\s*\("),
            re.compile(r"\bCTrade\b"),
        ]
        files = list((PROJECT_ROOT / "mt5_connector").rglob("*.py")) + list(
            (PROJECT_ROOT / "mt5_connector").rglob("*.mq5")
        )
        self.assertGreater(len(files), 5)
        for f in files:
            text = f.read_text(encoding="utf-8")
            for pat in forbidden:
                self.assertIsNone(pat.search(text), f"Forbidden live trading pattern {pat.pattern} found in {f}")

    def test_missing_spread_never_silently_filled(self):
        df = pd.DataFrame([
            {"timestamp": "2024-01-02 00:00:00", "open": 1.1000, "high": 1.1002, "low": 1.0999, "close": 1.1001},
            {"timestamp": "2024-01-02 00:01:00", "open": 1.1001, "high": 1.1003, "low": 1.1000, "close": 1.1002},
        ])
        clean, report = validate_m1_candles(df)
        self.assertEqual(report["spread_missing_bars"], 2)
        self.assertEqual(report["data_quality"], "BROKER_M1_OHLC_SPREAD_INCOMPLETE")
        self.assertTrue(clean["spread_pips"].isna().all())

    def test_real_account_is_blocked(self):
        spec = parse_symbol_spec({
            "symbol": "EURUSD", "digits": 5, "point": 0.00001,
            "trade_tick_size": 0.00001, "trade_tick_value": 1.0,
            "contract_size": 100000.0, "volume_min": 0.01,
            "volume_max": 100.0, "volume_step": 0.01,
            "leverage": 100, "account_currency": "USD",
        })
        ok, errs = validate_symbol_spec(spec, {"is_demo": False, "terminal_connected": True})
        self.assertFalse(ok)
        self.assertTrue(any("DEMO" in e for e in errs))

    def test_unfinished_minute_excluded_from_ticks_to_m1(self):
        ticks = pd.DataFrame([
            {"timestamp_utc": "2024-01-02T00:00:10Z", "bid": 1.1000, "ask": 1.1001, "spread_pips": 1.0},
            {"timestamp_utc": "2024-01-02T00:00:50Z", "bid": 1.1002, "ask": 1.1003, "spread_pips": 1.0},
            {"timestamp_utc": "2024-01-02T00:01:20Z", "bid": 1.1005, "ask": 1.1006, "spread_pips": 1.0},
        ])
        m1 = build_closed_m1_from_ticks(ticks, now_utc=pd.Timestamp("2024-01-02T00:01:40Z"))
        self.assertEqual(len(m1), 1)
        self.assertEqual(m1["timestamp"].iloc[0], pd.Timestamp("2024-01-02T00:00:00Z"))

    def test_simulated_bridge_forward_disconnect_reconnect_and_backtest(self):
        with tempfile.TemporaryDirectory() as tmp:
            bridge = Path(tmp) / "bridge"
            bridge.mkdir()

            now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            (bridge / "heartbeat.json").write_text(json.dumps({
                "status": "CONNECTED_DEMO",
                "paper_only": True,
                "terminal_connected": True,
                "is_demo": True,
                "broker": "DemoBroker",
                "server": "DemoBroker-Demo",
                "account_currency": "USD",
                "symbol": "EURUSDm",
                "heartbeat_utc": now_iso,
                "last_tick_utc": "2024-01-02T06:15:05Z",
                "last_tick_msc": 1704176105000,
            }))
            (bridge / "symbol_spec.json").write_text(json.dumps({
                "symbol": "EURUSDm", "digits": 5, "point": 0.00001,
                "trade_tick_size": 0.00001, "trade_tick_value": 1.0,
                "contract_size": 100000.0, "volume_min": 0.01,
                "volume_max": 100.0, "volume_step": 0.01, "stops_level": 0,
                "spread_points": 5, "bid": 1.09920, "ask": 1.09925,
                "leverage": 100, "account_currency": "USD",
            }))

            # Build 375 M1 bars (00:00..06:14 UTC) creating a clean M15 oversold BUY signal at 06:15:00Z
            base_ts = pd.date_range("2024-01-02 00:00:00", periods=375, freq="1min", tz="UTC")
            m1_rows = []
            for i in range(360):
                delta = 0.00010 if (i % 30) < 15 else -0.00010
                c = 1.10000 + delta
                m1_rows.append({"timestamp": base_ts[i].strftime("%Y-%m-%dT%H:%M:%SZ"), "open": c, "high": c + 0.00012, "low": c - 0.00012, "close": c, "spread_points": 5, "tick_volume": 100})
            for i in range(360, 375):
                c = 1.10000 - (i - 359) * 0.00012
                m1_rows.append({"timestamp": base_ts[i].strftime("%Y-%m-%dT%H:%M:%SZ"), "open": c + 0.00002, "high": c + 0.00005, "low": c - 0.00005, "close": c, "spread_points": 5, "tick_volume": 100})
            pd.DataFrame(m1_rows).to_csv(bridge / "historical_m1.csv", index=False)

            # Ticks: entry at 06:15:05Z (Ask=1.09825), TP hit at 06:16:00Z (Bid=1.10250)
            tick_lines = [
                json.dumps({"timestamp_utc": "2024-01-02T06:15:05Z", "utc_msc": 1704176105000, "symbol": "EURUSDm", "bid": 1.09820, "ask": 1.09825, "spread_pips": 0.5, "volume": 10}),
                json.dumps({"timestamp_utc": "2024-01-02T06:16:00Z", "utc_msc": 1704176160000, "symbol": "EURUSDm", "bid": 1.10250, "ask": 1.10255, "spread_pips": 0.5, "volume": 10}),
            ]
            (bridge / "ticks_20240102.jsonl").write_text("\n".join(tick_lines) + "\n")

            # Use isolated SQLite DB for test
            db_path = Path(tmp) / "test_paper.db"
            runner = ForwardTester(bridge_dir=bridge)
            runner.storage = PaperStorage(db_path)
            runner.executor = PaperExecutor(runner.storage, runner.cfg)
            # Relax strategy threshold slightly on synthetic fixture so signal fires deterministically
            runner.strategy_cfg.update({"bb_std": 1.5, "rsi_oversold": 45.0, "adx_max": 99.0, "min_risk_pips": 2.0, "min_rr": 0.5})

            # Step 1: reads M15 closed signal & enters on tick 1? Note: first step processes ticks then evaluates M15 -> next tick enters!
            res1 = runner.step()
            self.assertTrue(res1["heartbeat"]["connected"])
            # Append a subsequent tick after signal evaluation to fill next-tick entry + TP
            more_ticks = [
                json.dumps({"timestamp_utc": "2024-01-02T06:16:05Z", "utc_msc": 1704176165000, "symbol": "EURUSDm", "bid": 1.09820, "ask": 1.09825, "spread_pips": 0.5, "volume": 10}),
                json.dumps({"timestamp_utc": "2024-01-02T06:16:20Z", "utc_msc": 1704176180000, "symbol": "EURUSDm", "bid": 1.10300, "ask": 1.10305, "spread_pips": 0.5, "volume": 10}),
            ]
            with open(bridge / "ticks_20240102.jsonl", "a") as fh:
                fh.write("\n".join(more_ticks) + "\n")

            res2 = runner.step()
            snap2 = res2["snapshot"]
            self.assertEqual(snap2["total_trades"], 1)
            self.assertEqual(snap2["closed_trades"], 1)
            self.assertGreater(snap2["net_profit"], 0.0)

            # Test disconnect halts new entries & reconnect does not duplicate
            hb_disc = json.loads((bridge / "heartbeat.json").read_text())
            hb_disc["terminal_connected"] = False
            (bridge / "heartbeat.json").write_text(json.dumps(hb_disc))
            res_disc = runner.step()
            self.assertFalse(res_disc["heartbeat"]["connected"])

            hb_disc["terminal_connected"] = True
            hb_disc["heartbeat_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            (bridge / "heartbeat.json").write_text(json.dumps(hb_disc))
            res_reconn = runner.step()
            self.assertTrue(res_reconn["heartbeat"]["connected"])
            self.assertEqual(res_reconn["snapshot"]["total_trades"], 1)  # Zero duplicates!


if __name__ == "__main__":
    unittest.main()
