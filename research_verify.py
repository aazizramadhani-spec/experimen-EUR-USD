import json
import os
import sys
from pathlib import Path

import engine

ROOT = Path(__file__).resolve().parent


def main():
    cfg = engine.load_config(ROOT / "config.json")
    ctx = engine.prepare_market_context(ROOT / "EURUSD_M1.csv", spread_default=cfg["spread_pips_default"])

    # 1. Canonical run
    trades, _, _, summary = engine.run_backtest(ctx, cfg)

    # 2. Verify Dashboard server uses the exact same engine & produces identical metrics
    sys.path.insert(0, str(ROOT / "eurusd_trading_dashboard"))
    import server  # noqa: E402

    dash_summary = server.state["summary"]
    assert summary["overall"] == dash_summary["overall"], (
        f"CLI vs Dashboard overall mismatch: {summary['overall']} vs {dash_summary['overall']}"
    )
    assert summary["splits"] == dash_summary["splits"], "CLI vs Dashboard splits mismatch"
    print("[PASS] CLI & Dashboard engine parity verified 100% identical:")
    print(json.dumps(summary["overall"], indent=2))
    print("Splits:", json.dumps(summary["splits"], indent=2))

    # 3. Parameter sensitivity (DEV + VAL only)
    sensitivity = engine.run_parameter_sensitivity(ctx, cfg)
    both_positive = sum(
        1 for r in sensitivity
        if (r["dev_exp_r"] or 0) > 0 and (r["val_exp_r"] or 0) > 0
    )
    print(f"\n[PARAMETER SENSITIVITY DEV+VAL] {both_positive}/{len(sensitivity)} combinations positive in BOTH DEV & VAL:")
    for r in sensitivity:
        print(
            f"  {r['label']:28s} | DEV: N={r['dev_trades']:3d} PF={r['dev_pf']} Exp={r['dev_exp_r']:+.4f}R"
            f" | VAL: N={r['val_trades']:2d} PF={r['val_pf']} Exp={r['val_exp_r']:+.4f}R"
        )

    # 4. Cost stress test
    stress = engine.run_stress_tests(ctx, cfg)
    print("\n[COST STRESS TEST]")
    for r in stress:
        print(
            f"  {r['scenario']:34s} | N={r['trades']} WR={r['win_rate_pct']}% PF={r['profit_factor']} "
            f"Net=${r['net_profit']} DD={r['max_drawdown_pct']}% | FinalTest PF={r['final_test_pf']}"
        )

    # 5. Monte Carlo (2,000 sims, actual lot sizing + block bootstrap)
    mc = engine.run_monte_carlo(trades, cfg=cfg, n_sims=2000)
    print("\n[MONTE CARLO 2,000 SIMULATIONS]")
    print(" ", json.dumps(mc))

    # 6. Walk-Forward (6-month windows)
    wf = engine.run_walk_forward(ctx, cfg)
    print("\n[WALK-FORWARD 6-MONTH WINDOWS]")
    for r in wf:
        print(
            f"  {r['window']} | N={r['trades']:3d} WR={r['win_rate_pct']:5.2f}% PF={r['profit_factor']} "
            f"Exp={r['expectancy_r']:+.4f}R Net=${r['net_profit']:+.2f} DD={r['max_drawdown_pct']:.2f}%"
        )

    out_dir = ROOT / "results"
    os.makedirs(out_dir, exist_ok=True)
    report = {
        "overall": summary["overall"],
        "splits": summary["splits"],
        "breakdowns": summary["breakdowns"],
        "sensitivity_dev_val": sensitivity,
        "stress_tests": stress,
        "monte_carlo": mc,
        "walk_forward": wf,
    }
    with open(out_dir / "robustness_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved full robustness report to: {out_dir / 'robustness_report.json'}")


if __name__ == "__main__":
    main()
