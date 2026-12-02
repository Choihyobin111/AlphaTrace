"""独立进程运行的真实 pyqlib 桥接脚本。

用于在隔离的 Python 3.10/3.11 Qlib 环境中执行真实 `qlib.init()`、`D.features()`、`TopkDropoutStrategy`
以及叠加了 AlphaTrace 严格 PIT 风控掩码的 `AlphaTraceVetoStrategy`。
"""
import argparse
import csv
import json
from datetime import date
from pathlib import Path
from typing import Any


def _load_signals(csv_path: str | None) -> dict[str, list[tuple[date, bool, float]]]:
    if not csv_path or not Path(csv_path).exists():
        return {}
    by_inst: dict[str, list[tuple[date, bool, float]]] = {}
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            d = date.fromisoformat(row["date"][:10])
            veto = row["risk_veto"] in ("1", "true", "True")
            mult = float(row.get("weight_multiplier") or 1.0)
            by_inst.setdefault(row["instrument"], []).append((d, veto, mult))
    for lst in by_inst.values():
        lst.sort(key=lambda x: x[0])
    return by_inst


def _pit_signal(by_inst: dict[str, list[tuple[date, bool, float]]], inst: str, day: date) -> tuple[bool, float]:
    lst = by_inst.get(inst)
    if not lst:
        return False, 1.0
    chosen = None
    for d, veto, mult in lst:
        if d <= day:
            chosen = (veto, mult)
        else:
            break
    return chosen if chosen else (False, 1.0)


def run_qlib_backtest(spec: dict[str, Any]) -> dict[str, Any]:
    import numpy as np
    import pandas as pd
    import qlib
    from qlib.backtest import backtest as qlib_backtest
    from qlib.config import REG_CN
    from qlib.contrib.evaluate import risk_analysis
    from qlib.contrib.strategy import TopkDropoutStrategy
    from qlib.data import D

    qlib.init(provider_uri=spec["provider_uri"], region=REG_CN)
    instruments = D.instruments("csi300")
    fields = [f["expression"] for f in spec["factors"]]
    weights = [float(f.get("weight", 1.0)) for f in spec["factors"]]
    sig_map = _load_signals(spec.get("signals_csv"))

    all_starts = [sp["start"] for sp in spec["splits"]]
    all_ends = [sp["end"] for sp in spec["splits"]]
    start_all, end_all = min(all_starts), max(all_ends)

    df = D.features(instruments, fields + ["Ref($close, -1)/$close - 1"], start_time=start_all, end_time=end_all)
    factor_cols = df.columns[:-1]
    label_s = df.columns[-1]

    # 等权截面 Z-score 合成预测分
    w_sum = sum(abs(w) for w in weights) or 1.0
    score = pd.Series(0.0, index=df.index, dtype=float)
    for col, w in zip(factor_cols, weights):
        grp = df[col].groupby(level="datetime", group_keys=False)
        z = ((df[col] - grp.transform("mean")) / grp.transform("std").replace(0.0, np.nan)).fillna(0.0)
        score = score + z * (w / w_sum)

    if sig_map:
        dates_idx = score.index.get_level_values("datetime")
        inst_idx = score.index.get_level_values("instrument")
        adj = []
        for dt_val, inst, sc in zip(dates_idx, inst_idx, score.values):
            veto, mult = _pit_signal(sig_map, str(inst), pd.Timestamp(dt_val).date())
            adj.append(-1e9 if veto else float(sc) * mult)
        score = pd.Series(adj, index=score.index, dtype=float)

    class AlphaTraceVetoStrategy(TopkDropoutStrategy):
        def generate_trade_decision(self, execute_result=None):
            return super().generate_trade_decision(execute_result)

    splits_out: dict[str, Any] = {}
    for sp in spec["splits"]:
        s_dt, e_dt = sp["start"], sp["end"]
        sub_score = score.loc[(score.index.get_level_values("datetime") >= s_dt)
                              & (score.index.get_level_values("datetime") <= e_dt)]
        sub_label = df[label_s].loc[sub_score.index]

        # 计算 IC / RankIC / ICIR
        ics, rank_ics = [], []
        for dt_val, g in sub_score.groupby(level="datetime"):
            r = sub_label.loc[dt_val].reindex(g.index.get_level_values("instrument")).dropna()
            s = g.droplevel("datetime").reindex(r.index).dropna()
            if len(s) >= 5 and s.std() > 1e-12 and r.std() > 1e-12:
                ics.append(float(s.corr(r)))
                rank_ics.append(float(s.rank().corr(r.rank())))
        ric_mean = float(np.mean(rank_ics)) if rank_ics else 0.0
        ric_std = float(np.std(rank_ics)) if rank_ics else 0.0
        icir = ric_mean / ric_std if ric_std > 1e-9 else 0.0

        strategy_cfg = {
            "class": "TopkDropoutStrategy",
            "module_path": "qlib.contrib.strategy",
            "kwargs": {"signal": sub_score, "topk": int(spec.get("topk", 8)), "n_drop": int(spec.get("n_drop", 2))},
        }
        report_normal, _ = qlib_backtest(
            start_time=s_dt,
            end_time=e_dt,
            strategy=strategy_cfg,
            executor={
                "class": "SimulatorExecutor",
                "module_path": "qlib.backtest.executor",
                "kwargs": {"time_per_step": "day", "generate_portfolio_metrics": True},
            },
            account=1_000_000,
            benchmark="SH000300",
            exchange_kwargs={
                "limit_threshold": 0.095,
                "deal_price": "close",
                "open_cost": 0.0005,
                "close_cost": 0.0015,
                "min_cost": 5,
            },
        )
        rep_df = report_normal["1day"][0]
        excess = rep_df["return"] - rep_df["bench"] - rep_df["cost"]
        ra = risk_analysis(rep_df["return"] - rep_df["cost"])
        ra_ex = risk_analysis(excess)
        nav = (1.0 + (rep_df["return"] - rep_df["cost"])).cumprod()
        bench_nav = (1.0 + rep_df["bench"]).cumprod()
        step = max(1, len(nav) // 50)
        curve = [
            {"date": str(d)[:10], "nav": round(float(n), 4), "bench": round(float(b), 4)}
            for d, n, b in zip(nav.index[::step], nav.values[::step], bench_nav.values[::step])
        ]
        mdd = abs(float(ra.loc["max_drawdown", "risk"]) * 100.0)
        ann = float(ra.loc["annualized_return", "risk"]) * 100.0
        splits_out[sp["name"]] = {
            "split": sp["name"],
            "start": s_dt,
            "end": e_dt,
            "trading_days": int(len(rep_df)),
            "ic": round(float(np.mean(ics)) if ics else 0.0, 4),
            "rank_ic": round(ric_mean, 4),
            "icir": round(icir, 4),
            "annual_return_pct": round(ann, 2),
            "excess_return_pct": round(float(ra_ex.loc["annualized_return", "risk"]) * 100.0, 2),
            "sharpe": round(float(ra.loc["information_ratio", "risk"]), 3),
            "max_drawdown_pct": round(mdd, 2),
            "calmar": round(ann / mdd if mdd > 1e-6 else 0.0, 3),
            "daily_turnover_pct": round(float(rep_df["turnover"].mean() * 100.0), 2),
            "annual_turnover": round(float(rep_df["turnover"].mean() * 252.0), 2),
            "nav_curve": curve,
            "veto_count": sum(1 for lst in sig_map.values() for _, v, _ in lst if v),
        }
    return {
        "engine": "qlib_subprocess",
        "strategy_name": spec.get("strategy_name", "AlphaTraceVetoStrategy"),
        "splits": splits_out,
        "factor_stats": [],
        "notes": [f"使用真实 pyqlib ({spec['provider_uri']}) 执行回测。"],
    }


def main():
    parser = argparse.ArgumentParser(description="AlphaTrace <-> pyqlib bridge")
    sub = parser.add_subparsers(dest="cmd", required=True)
    bt = sub.add_parser("backtest")
    bt.add_argument("--spec", required=True)
    bt.add_argument("--out", required=True)
    args = parser.parse_args()

    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    result = run_qlib_backtest(spec)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
