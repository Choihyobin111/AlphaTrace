"""独立进程运行的真实 pyqlib 桥接脚本。

用于在隔离的 Python 3.10/3.11 Qlib 环境中执行真实 `qlib.init()`、`D.features()`、`TopkDropoutStrategy`
以及叠加了 AlphaTrace 严格 PIT 风控掩码的 `AlphaTraceVetoStrategy`。
"""
import argparse
import csv
import json
import os
from datetime import date
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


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


def _normalize_qlib_expr(expr: str) -> tuple[str, bool]:
    """将本地单参数 Rank(x) / CSZScore(x) 包装兼容为原生 pyqlib 表达式，并返回是否需截面 rank。"""
    s = expr.strip()
    need_rank = False
    while True:
        if s.startswith("Rank(") and s.endswith(")") and "," not in s[5:-1].split(")")[-1]:
            # 检查是否是单参数 Rank(...) 而非 Rank(x, N)
            inner = s[5:-1].strip()
            depth, has_top_comma = 0, False
            for ch in inner:
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                elif ch == "," and depth == 0:
                    has_top_comma = True
                    break
            if not has_top_comma:
                s = inner
                need_rank = True
                continue
        if s.startswith("CSZScore(") and s.endswith(")"):
            s = s[9:-1].strip()
            continue
        break
    return s, need_rank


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
    normed = [_normalize_qlib_expr(f["expression"]) for f in spec["factors"]]
    fields = [expr for expr, _ in normed]
    need_ranks = [nr for _, nr in normed]
    weights = [float(f.get("weight", 1.0)) for f in spec["factors"]]
    sig_map = _load_signals(spec.get("signals_csv"))

    all_starts = [sp["start"] for sp in spec["splits"]]
    all_ends = [sp["end"] for sp in spec["splits"]]
    train_win = spec.get("train_window") or {"start": "2021-01-01", "end": "2023-12-31"}
    start_all = min(all_starts + [train_win["start"]])
    end_all = max(all_ends + [train_win["end"]])

    # 额外拉取 1日收益（用于 IC/RankIC 评测）与 5日收益（仅在 Train 窗口拟合低换手 Ridge 权重，末端留 5 日防泄露）
    df = D.features(
        instruments,
        fields + ["Ref($close, -1)/$close - 1", "Ref($close, -5)/$close - 1"],
        start_time=start_all,
        end_time=end_all,
    )
    factor_cols = list(df.columns[:-2])
    label_1d = df.columns[-2]
    label_5d = df.columns[-1]

    # 截面标准化每个因子（如含单参数 Rank 包装则先做截面分位秩），并计算新增因子与已有因子的最大相关性
    z_df = pd.DataFrame(index=df.index, dtype=float)
    z_cols: list[pd.Series] = []
    for col, nr in zip(factor_cols, need_ranks):
        raw = df[col].groupby(level="datetime", group_keys=False).rank(pct=True) if nr else df[col]
        grp = raw.groupby(level="datetime", group_keys=False)
        z = ((raw - grp.transform("mean")) / grp.transform("std").replace(0.0, np.nan)).fillna(0.0)
        z = z.clip(-3.0, 3.0)
        z_df[col] = z
        z_cols.append(z)

    corr_max = 0.0
    if len(z_cols) >= 2:
        last_z = z_cols[-1]
        for prev_z in z_cols[:-1]:
            c = float(abs(last_z.corr(prev_z)))
            if np.isfinite(c):
                corr_max = max(corr_max, c)

    # 严格仅在 Train 窗口拟合强正则 Ridge 因子组合模型（呼应 R&D-Agent-Quant 因子+模型联合优化，绝不碰 Valid/Test）
    from sklearn.linear_model import Ridge

    dt_idx = z_df.index.get_level_values("datetime")
    tr_start = pd.Timestamp(train_win["start"])
    tr_end = pd.Timestamp(train_win["end"]) - pd.Timedelta(days=8)  # 留出 5 个交易日缓冲，杜绝 5日标签跨界泄露到 Valid
    tr_mask = (dt_idx >= tr_start) & (dt_idx <= tr_end) & df[label_5d].notna()

    learned_weights: dict[str, float] = {}
    if int(tr_mask.sum()) >= 500:
        X_tr = z_df.loc[tr_mask].values
        y_tr = df.loc[tr_mask, label_5d].clip(-0.30, 0.30).values
        ridge = Ridge(alpha=1000.0, fit_intercept=True)
        ridge.fit(X_tr, y_tr)
        raw_score = pd.Series(ridge.predict(z_df.values), index=z_df.index, dtype=float)
        coef_norm = float(np.sum(np.abs(ridge.coef_))) or 1.0
        for f_meta, coef in zip(spec["factors"], ridge.coef_):
            learned_weights[f_meta.get("id", f_meta["expression"])] = round(float(coef / coef_norm), 4)
    else:
        w_sum = sum(abs(w) for w in weights) or 1.0
        raw_score = pd.Series(0.0, index=z_df.index, dtype=float)
        for col, w in zip(factor_cols, weights):
            raw_score = raw_score + z_df[col] * (w / w_sum)

    # 严格因果 5 日 EMA 信号平滑：只使用过去与当日信号，有效压降无效换手与交易摩擦
    ema_span = int(spec.get("signal_ema_span", 5))
    if ema_span > 1:
        score = raw_score.groupby(level="instrument", group_keys=False).transform(
            lambda s: s.ewm(span=ema_span, min_periods=1).mean()
        )
    else:
        score = raw_score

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
        s_ts, e_ts = pd.Timestamp(s_dt), pd.Timestamp(e_dt)
        sub_score = score.loc[(score.index.get_level_values("datetime") >= s_ts)
                              & (score.index.get_level_values("datetime") <= e_ts)]
        sub_label = df[label_1d].loc[sub_score.index]

        # 计算 IC / RankIC / ICIR
        ics, rank_ics = [], []
        for dt_val, g in sub_score.groupby(level="datetime"):
            r = sub_label.xs(dt_val, level="datetime").reindex(g.index.get_level_values("instrument")).dropna()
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
            "kwargs": {"signal": sub_score, "topk": int(spec.get("topk", 30)), "n_drop": int(spec.get("n_drop", 3))},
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
        net_ret = (rep_df["return"] - rep_df["cost"]).fillna(0.0)
        bench_ret_s = rep_df["bench"].fillna(0.0)
        ra = risk_analysis(net_ret)
        nav = (1.0 + net_ret).cumprod()
        bench_nav = (1.0 + bench_ret_s).cumprod()
        step = max(1, len(nav) // 50)
        curve = [
            {"date": str(d)[:10], "nav": round(float(n), 4), "bench": round(float(b), 4)}
            for d, n, b in zip(nav.index[::step], nav.values[::step], bench_nav.values[::step])
        ]
        # 使用复利净值计算年化收益与最大回撤（避免 Qlib 默认 mode="sum" 导致回撤超过 100%）
        n_days = max(len(nav), 1)
        total_ret = float(nav.iloc[-1]) - 1.0 if len(nav) else 0.0
        bench_total = float(bench_nav.iloc[-1]) - 1.0 if len(bench_nav) else 0.0
        ann = (((1.0 + total_ret) ** (252.0 / n_days) - 1.0) if total_ret > -0.99 else -0.99) * 100.0
        bench_ann = (((1.0 + bench_total) ** (252.0 / n_days) - 1.0) if bench_total > -0.99 else -0.99) * 100.0
        excess_ann = ann - bench_ann
        peaks = nav.cummax()
        mdd = float(((peaks - nav) / peaks.replace(0.0, np.nan)).max() * 100.0) if len(nav) else 0.0
        splits_out[sp["name"]] = {
            "split": sp["name"],
            "start": s_dt,
            "end": e_dt,
            "trading_days": int(len(rep_df)),
            "ic": round(float(np.mean(ics)) if ics else 0.0, 4),
            "rank_ic": round(ric_mean, 4),
            "icir": round(icir, 4),
            "annual_return_pct": round(ann, 2),
            "excess_return_pct": round(excess_ann, 2),
            "sharpe": round(float(ra.loc["information_ratio", "risk"]), 3),
            "max_drawdown_pct": round(mdd, 2),
            "calmar": round(ann / mdd if mdd > 1e-6 else 0.0, 3),
            "daily_turnover_pct": round(float(rep_df["turnover"].mean() * 100.0), 2),
            "annual_turnover": round(float(rep_df["turnover"].mean() * 252.0), 2),
            "nav_curve": curve,
            "veto_count": sum(1 for lst in sig_map.values() for d_sig, v, _ in lst if v and date.fromisoformat(s_dt) <= d_sig <= date.fromisoformat(e_dt)),
        }
    return {
        "engine": "qlib_subprocess",
        "strategy_name": spec.get("strategy_name", "AlphaTraceVetoStrategy"),
        "splits": splits_out,
        "factor_stats": [{"max_corr_with_existing": round(corr_max, 4), "learned_weights": learned_weights}],
        "notes": [
            f"使用真实 pyqlib ({spec['provider_uri']}) CSI300 执行回测（Top{spec.get('topk', 30)}/Drop{spec.get('n_drop', 3)}，"
            f"Train-only Ridge 5日目标拟合 + {ema_span}日因果EMA平滑）。"
        ],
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
