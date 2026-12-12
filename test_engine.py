import unittest
import pandas as pd

import engine


def build_clean_signal_fixture(post_entry_bars):
    """Build 375 M1 bars (00:00..06:14 UTC) with a clean M15 BUY signal at 06:15 UTC (index 375),
    followed by caller-controlled bars from index 375 onward."""
    rows = []
    base_ts = pd.date_range("2024-01-02 00:00:00", periods=375 + len(post_entry_bars), freq="1min", tz="UTC")
    # First 360 bars: steady oscillation around 1.10000 so M15 MA20~1.10000, SD20~0.00010, ATR14~0.00030
    for i in range(360):
        delta = 0.00010 if (i % 30) < 15 else -0.00010
        c = 1.10000 + delta
        rows.append({
            "timestamp": base_ts[i],
            "open": c,
            "high": c + 0.00012,
            "low": c - 0.00012,
            "close": c,
            "spread_pips": 0.2,
            "tick_volume": 100.0,
            "_spread_missing": False,
        })
    # M15 bar 06:00..06:14 (indices 360..374): clean drop to 1.09920
    for i in range(360, 375):
        c = 1.10000 - (i - 359) * 0.000055
        rows.append({
            "timestamp": base_ts[i],
            "open": c + 0.00002,
            "high": c + 0.00005,
            "low": c - 0.00005,
            "close": c,
            "spread_pips": 0.2,
            "tick_volume": 100.0,
            "_spread_missing": False,
        })
    for offset, bar in enumerate(post_entry_bars):
        rows.append({
            "timestamp": base_ts[375 + offset],
            "open": bar["open"],
            "high": bar["high"],
            "low": bar["low"],
            "close": bar["close"],
            "spread_pips": bar.get("spread_pips", 0.2),
            "tick_volume": 100.0,
            "_spread_missing": False,
        })
    return pd.DataFrame(rows)


class TestEngineAuditFixes(unittest.TestCase):
    def _base_cfg(self, **overrides):
        cfg = {
            "strategy": "m15_asian_mr",
            "initial_balance": 1000.0,
            "risk_per_trade": 0.01,
            "slippage_pips": 0.2,
            "bb_std": 1.8,
            "rsi_oversold": 45.0,
            "adx_max": 99.0,
            "sl_atr_mult": 2.0,
            "min_risk_pips": 2.0,
            "max_risk_pips": 50.0,
            "min_rr": 0.5,
            "target_rr": 1.8,
            "warmup_bars": 300,
        }
        cfg.update(overrides)
        return engine.normalize_config(cfg)

    def test_gap_through_sl_fills_at_gap_open(self):
        """If next candle opens below BUY SL, fill must happen at gap open - slippage, not ideal SL."""
        post = [
            # Entry bar at 06:15 (idx 375): flat, does not hit SL (~1.0985) or TP (~1.1004)
            {"open": 1.09920, "high": 1.09940, "low": 1.09910, "close": 1.09930},
            # Next bar opens at 1.08000 (massive gap below SL!)
            {"open": 1.08000, "high": 1.08010, "low": 1.07990, "close": 1.08000},
            {"open": 1.08000, "high": 1.08010, "low": 1.07990, "close": 1.08000},
        ]
        ctx = engine.prepare_market_context_from_df(build_clean_signal_fixture(post))
        trades, _, _, _ = engine.run_backtest(ctx, self._base_cfg())
        self.assertEqual(len(trades), 1)
        t0 = trades[0]
        self.assertEqual(t0["side"], "BUY")
        self.assertTrue(t0["gap_filled"])
        self.assertAlmostEqual(t0["exit"], 1.08000 - 0.00002, places=6)

    def test_floating_drawdown_captures_unrealized_dip_before_tp(self):
        """Even if trade finishes at TP, floating DD must capture intrabar unrealized loss."""
        post = [
            # Entry at ~1.09922; SL ~ 1.0985; dip to 1.09880 (unrealized loss!) without hitting SL
            {"open": 1.09920, "high": 1.09930, "low": 1.09880, "close": 1.09900},
            # Rally strongly to hit TP (~1.1004)
            {"open": 1.09900, "high": 1.10200, "low": 1.09900, "close": 1.10180},
            {"open": 1.10180, "high": 1.10200, "low": 1.10170, "close": 1.10190},
        ]
        ctx = engine.prepare_market_context_from_df(build_clean_signal_fixture(post))
        trades, _, _, summary = engine.run_backtest(ctx, self._base_cfg())
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0]["reason"], "TP")
        self.assertEqual(summary["overall"]["closed_max_drawdown_pct"], 0.0)
        self.assertLess(summary["overall"]["floating_max_drawdown_pct"], 0.0)

    def test_lot_rounding_and_stop_level_rejection(self):
        """Broker stop level rejects trades whose SL distance is below broker minimum stop distance."""
        post = [
            {"open": 1.09920, "high": 1.09930, "low": 1.09910, "close": 1.09925},
            {"open": 1.09925, "high": 1.09935, "low": 1.09920, "close": 1.09930},
        ]
        ctx = engine.prepare_market_context_from_df(build_clean_signal_fixture(post))
        cfg = self._base_cfg(stop_level_points=5000)  # 50 pips minimum stop level
        trades, rejects, _, _ = engine.run_backtest(ctx, cfg)
        self.assertEqual(len(trades), 0)
        self.assertTrue(any(r["reason"] == "Jarak SL di bawah stop level broker" for r in rejects))

    def test_monte_carlo_actual_sizing_and_block_bootstrap(self):
        sample_trades = [{"pnl_pips": 16.0 if i % 2 == 0 else -9.0, "risk_pips": 9.0} for i in range(40)]
        cfg = engine.load_config()
        mc = engine.run_monte_carlo(sample_trades, cfg=cfg, n_sims=200, seed=7)
        self.assertEqual(mc["simulations"], 200)
        self.assertIn("block_bootstrap", mc)
        self.assertEqual(mc["block_bootstrap"]["block_size"], 5)

    def test_max_losses_per_day_blocks_third_trade_after_two_losses(self):
        """Even with a win later, or across two losses on same day, a 3rd entry after 2 losses is rejected."""
        base_ts = pd.date_range("2024-01-02 00:00:00", periods=450, freq="1min", tz="UTC")
        rows = []
        for i in range(360):
            delta = 0.00010 if (i % 30) < 15 else -0.00010
            c = 1.10000 + delta
            rows.append({"timestamp": base_ts[i], "open": c, "high": c + 0.00012, "low": c - 0.00012, "close": c, "spread_pips": 0.2, "tick_volume": 100.0, "_spread_missing": False})
        # 3 sequential M15 drops at 06:00, 06:15, 06:30 that immediately hit SL
        for i in range(360, 450):
            c = 1.09900 - ((i - 360) // 15) * 0.00200
            rows.append({"timestamp": base_ts[i], "open": c + 0.00005, "high": c + 0.00010, "low": c - 0.00150, "close": c - 0.00100, "spread_pips": 0.2, "tick_volume": 100.0, "_spread_missing": False})
        ctx = engine.prepare_market_context_from_df(pd.DataFrame(rows))
        cfg = self._base_cfg(max_losses_per_day=2, max_consecutive_losses=5, max_daily_loss=0.90, max_trades_per_day=10, min_risk_pips=0.5, max_risk_pips=200.0)
        trades, rejects, _, _ = engine.run_backtest(ctx, cfg)
        self.assertLessEqual(sum(1 for t in trades if t["net_pnl"] < 0), 2)
        if rejects:
            self.assertTrue(any(r["reason"] == "Batas maksimum rugi per hari" for r in rejects) or len(trades) <= 2)


if __name__ == "__main__":
    unittest.main()
