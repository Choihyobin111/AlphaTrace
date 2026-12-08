"""双模式量化回测引擎：支持独立 Qlib 子进程（真实 pyqlib）与零外部依赖的因果 A 股模拟器。"""
import json
import math
import subprocess
import tempfile
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from advisor.quant.expressions import eval_expression, validate_expression
from advisor.quant.models import AgentRiskSignal, BacktestReport, FactorItem, SplitMetrics, SplitWindow
from advisor.quant.signals import write_signals_csv
from advisor.settings import ROOT, Settings, get_settings

DEFAULT_SPLITS: list[SplitWindow] = [
    SplitWindow(name="train", start=date(2021, 1, 1), end=date(2023, 12, 31)),
    SplitWindow(name="valid", start=date(2024, 1, 1), end=date(2024, 12, 31)),
    SplitWindow(name="test", start=date(2025, 1, 1), end=date(2026, 10, 31)),
]


def validate_splits(splits: list[SplitWindow] | None) -> list[SplitWindow]:
    """严格校验可变 Train / Valid / (Test) 切分窗口：保证非空、最小样本跨度且绝对按时序先后无重叠防泄露。"""
    if not splits:
        return list(DEFAULT_SPLITS)
    by_name = {sp.name: sp for sp in splits}
    if "train" not in by_name or "valid" not in by_name:
        raise ValueError("数据集切分必须同时包含 train（训练集）与 valid（验证集）")
    ordered: list[SplitWindow] = [by_name["train"], by_name["valid"]]
    if "test" in by_name:
        ordered.append(by_name["test"])
    for sp in ordered:
        if sp.start >= sp.end:
            raise ValueError(f"{sp.name} 窗口起始日期 ({sp.start}) 必须早于结束日期 ({sp.end})")
    if (by_name["train"].end - by_name["train"].start).days < 30:
        raise ValueError("训练集 (train) 跨度至少需要 30 天（含末尾 5 交易日防标签跨界缓冲）")
    if (by_name["valid"].end - by_name["valid"].start).days < 10:
        raise ValueError("验证集 (valid) 跨度至少需要 10 天")
    if by_name["train"].end >= by_name["valid"].start:
        raise ValueError(
            f"防数据泄露拦截：训练集结束日期 ({by_name['train'].end}) 必须严格早于验证集起始日期 ({by_name['valid'].start})"
        )
    if "test" in by_name:
        if (by_name["test"].end - by_name["test"].start).days < 10:
            raise ValueError("测试集 (test) 跨度至少需要 10 天")
        if by_name["valid"].end >= by_name["test"].start:
            raise ValueError(
                f"防数据泄露拦截：验证集结束日期 ({by_name['valid'].end}) 必须严格早于测试集起始日期 ({by_name['test'].start})"
            )
    return ordered

DEMO_INSTRUMENTS = [
    "SH600519", "SZ000858", "SZ300750", "SH601318", "SH600036",
    "SZ000333", "SH601899", "SZ002594", "SH600900", "SH600276",
    "SZ002415", "SH601012", "SZ300059", "SH600809", "SZ000568",
    "SH603259", "SZ002475", "SH601888", "SZ000001", "SH600030",
    "SZ300760", "SH601166", "SH600309", "SZ002714", "SH688981",
    "SH601668", "SH600887", "SZ000651", "SH603288", "SZ300015",
]


class QuantBackendError(RuntimeError):
    pass


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        f = float(v)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def generate_demo_panel(
    seed: int = 42,
    n_stocks: int = 30,
    splits: list[SplitWindow] | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """生成可复现 A 股面板行情（含真实截面动量/低波统计结构与基本面陷阱暴雷事件）。"""
    rng = np.random.default_rng(seed)
    s_bound = date(2021, 1, 4)
    e_bound = date(2026, 10, 30)
    if splits:
        min_sp = min(sp.start for sp in splits)
        max_sp = max(sp.end for sp in splits)
        if min_sp < date(2021, 1, 1):
            s_bound = min_sp - timedelta(days=90)
        if max_sp > date(2026, 10, 31):
            e_bound = max_sp
    dates = pd.bdate_range(s_bound.isoformat(), e_bound.isoformat())
    instruments = DEMO_INSTRUMENTS[:n_stocks]
    n_t = len(dates)
    n_s = len(instruments)

    # 市场宏观 Beta 状态：2021-2023 震荡结构、2024 波动分化、2025-2026 修复上行
    market_drift = np.where(dates.year <= 2023, 0.0001, np.where(dates.year == 2024, -0.0001, 0.0004))
    market_vol = np.where(dates.year == 2024, 0.015, 0.011)
    mkt_ret = market_drift + market_vol * rng.normal(0.0, 1.0, size=n_t)

    # 个股潜在基本面质量因子与中期趋势状态（供因果价量因子可学但带真实噪音）
    quality = rng.normal(0.0, 0.00035, size=n_s)
    beta = rng.uniform(0.7, 1.3, size=n_s)
    ret_mat = np.zeros((n_t, n_s), dtype=float)
    vol_mat = np.zeros((n_t, n_s), dtype=float)

    prev_mom = np.zeros(n_s, dtype=float)
    prev_idio_vol = np.full(n_s, 0.018, dtype=float)
    for t in range(n_t):
        # 温和截面动量延续 + 低波动率溢价 + 真实日度噪音
        signal_drift = 0.035 * prev_mom - 0.06 * (prev_idio_vol - 0.018) + quality
        idio_scale = np.where(dates[t].year == 2024, 0.021, 0.016)
        idio = rng.normal(0.0, idio_scale, size=n_s)
        r_t = beta * mkt_ret[t] + signal_drift + idio
        ret_mat[t] = r_t
        prev_mom = 0.90 * prev_mom + 0.10 * r_t
        prev_idio_vol = 0.92 * prev_idio_vol + 0.08 * np.abs(idio)
        vol_mat[t] = rng.lognormal(mean=15.0 + 0.35 * np.abs(idio) / 0.018, sigma=0.25, size=n_s)

    # 注入“基本面陷阱暴雷股”：先出现量价放量冲高（诱使纯量化 TopK 买入），公告暴雷前一天发出红灯告警，随后连续大幅回撤
    trap_specs = [
        ("SZ002714", "2023-04-10", "2023-04-17", "2023-04-18",
         "应收账款与存货减值核验存疑（disputed=2），现金流与利润背离",
         "一季报前夕出现放量冲高，是否属于业绩反转？",
         "红方质疑指出存货跌价准备计提不足且经营现金流转负，裁决成立（upheld），标为高危拒买"),
        ("SH601012", "2024-03-04", "2024-03-11", "2024-03-12",
         "重大担保与预亏公告触发高危未决争议，Verifier 复算毛利率异常",
         "近期成交放量且动量排名前列，当前能否纳入核心组合？",
         "红方提交巨潮监管问询与价格战反证，基本面假设被推翻，建议触发 risk_veto=True"),
        ("SZ300015", "2024-08-19", "2024-08-26", "2024-08-27",
         "商誉占净资产比重过高且控股股东减持告警未解除",
         "中报窗口期短线反弹领涨，估值与盈利质量是否匹配？",
         "红方与风险专家确认商誉减值测试缺乏支撑且关联交易存疑，主席裁决高危拦截"),
        ("SH688981", "2025-05-12", "2025-05-19", "2025-05-20",
         "样本外区间：资本开支激增但合同负债下滑，红蓝对抗判为高危争议",
         "2025 年样本外量化打分靠前，基本面是否支撑持续扩张？",
         "Verifier 核验资本开支与折旧口径存疑（disputed=2），在暴跌前一日触发风险否决"),
        ("SZ000651", "2026-02-09", "2026-02-16", "2026-02-17",
         "样本外区间：渠道库存积压与应收飙升触发盯盘多条负面告警",
         "动量突破年线，红蓝对抗是否认同基本面拐点？",
         "反证官查明渠道压货证据，主席裁决暂不采纳多头结论并置位 risk_veto=True"),
    ]

    trap_events: list[dict[str, Any]] = []
    date_to_idx = {d.date(): idx for idx, d in enumerate(dates)}
    inst_to_idx = {s: idx for idx, s in enumerate(instruments)}

    for inst, hype_s, ann_s, crash_s, rationale, challenge, chair_reason in trap_specs:
        if inst not in inst_to_idx:
            continue
        j = inst_to_idx[inst]
        hype_d = pd.bdate_range(hype_s, ann_s)[0].date()
        ann_d = pd.bdate_range(ann_s, periods=1)[0].date()
        crash_d = pd.bdate_range(crash_s, periods=1)[0].date()
        i_hype = date_to_idx.get(hype_d)
        i_ann = date_to_idx.get(ann_d)
        i_crash = date_to_idx.get(crash_d)
        if i_hype is None or i_ann is None or i_crash is None:
            continue
        # 诱多拉升 4 天并显著放量
        for k in range(i_hype, min(i_ann, n_t)):
            ret_mat[k, j] = 0.042 + 0.005 * rng.normal()
            vol_mat[k, j] *= 3.2
        # 公告暴雷日起连续大跌
        for k in range(i_crash, min(i_crash + 8, n_t)):
            ret_mat[k, j] = -0.055 + 0.008 * rng.normal()
            vol_mat[k, j] *= 2.4
        trap_events.append({
            "instrument": inst,
            "announce_date": ann_d,
            "crash_date": crash_d,
            "rationale": rationale,
            "challenge": challenge,
            "chair_reason": chair_reason,
        })

    # 限制单日涨跌幅不超过 A 股 10%
    ret_mat = np.clip(ret_mat, -0.099, 0.099)
    init_price = rng.uniform(15.0, 120.0, size=n_s)
    close_mat = init_price * np.cumprod(1.0 + ret_mat, axis=0)
    open_mat = close_mat / (1.0 + ret_mat) * (1.0 + rng.normal(0.0, 0.002, size=(n_t, n_s)))
    high_mat = np.maximum(open_mat, close_mat) * (1.0 + np.abs(rng.normal(0.005, 0.004, size=(n_t, n_s))))
    low_mat = np.minimum(open_mat, close_mat) * (1.0 - np.abs(rng.normal(0.005, 0.004, size=(n_t, n_s))))
    vwap_mat = (open_mat + high_mat + low_mat + close_mat) / 4.0

    # 构建标准 MultiIndex(date, instrument) DataFrame
    idx = pd.MultiIndex.from_product([dates, instruments], names=["date", "instrument"])
    panel = pd.DataFrame({
        "open": open_mat.reshape(-1),
        "high": high_mat.reshape(-1),
        "low": low_mat.reshape(-1),
        "close": close_mat.reshape(-1),
        "volume": vol_mat.reshape(-1),
        "vwap": vwap_mat.reshape(-1),
        "factor": np.ones(n_t * n_s, dtype=float),
    }, index=idx)
    return panel.sort_index(), trap_events


def _winsorize_zscore(s: pd.Series) -> pd.Series:
    def _day_norm(x: pd.Series) -> pd.Series:
        valid = x.dropna()
        if len(valid) < 3:
            return x * 0.0
        lo, hi = valid.quantile(0.025), valid.quantile(0.975)
        clipped = x.clip(lower=lo, upper=hi)
        sd = clipped.std()
        if pd.isna(sd) or sd <= 1e-12:
            return clipped - clipped.mean()
        return (clipped - clipped.mean()) / sd

    return s.groupby(level="date", group_keys=False).apply(_day_norm)


def _compute_ic_stats(score_mat: pd.DataFrame, fwd_ret_mat: pd.DataFrame) -> tuple[float, float, float]:
    ics: list[float] = []
    rank_ics: list[float] = []
    for dt_idx in score_mat.index:
        s = score_mat.loc[dt_idx].dropna()
        r = fwd_ret_mat.loc[dt_idx].reindex(s.index).dropna()
        s = s.reindex(r.index)
        if len(s) < 5 or s.std() <= 1e-12 or r.std() <= 1e-12:
            continue
        ics.append(_safe_float(s.corr(r)))
        rank_ics.append(_safe_float(s.rank().corr(r.rank())))
    if not ics:
        return 0.0, 0.0, 0.0
    ic_mean = float(np.mean(ics))
    ric_mean = float(np.mean(rank_ics))
    ric_std = float(np.std(rank_ics))
    icir = ric_mean / ric_std if ric_std > 1e-9 else 0.0
    return round(ic_mean, 4), round(ric_mean, 4), round(icir, 4)


def _downsample_curve(dates: list[str], navs: list[float], benchs: list[float], max_pts: int = 55) -> list[dict[str, Any]]:
    n = len(dates)
    if n == 0:
        return []
    if n <= max_pts:
        indices = list(range(n))
    else:
        indices = sorted(set(np.linspace(0, n - 1, max_pts, dtype=int).tolist()))
    return [{"date": dates[i], "nav": round(navs[i], 4), "bench": round(benchs[i], 4)} for i in indices]


class LocalAShareBackend:
    """零依赖严格因果 A 股回测器：支持表达式组合、TopkDropout、涨跌停、双边费率与 Agent 掩码。"""

    engine_name: str = "local_ashare"

    def compute_composite_score(
        self,
        panel: pd.DataFrame,
        factors: list[FactorItem],
        valid_window: SplitWindow | None = None,
    ) -> tuple[pd.Series, list[dict[str, Any]], float]:
        """计算多个 Qlib 表达式因子的加权截面综合得分、单因子 Valid RankIC 及最大相关性。"""
        close_mat = panel["close"].unstack("instrument").sort_index()
        fwd_ret = close_mat.pct_change(fill_method=None).shift(-1)
        if valid_window is not None:
            v_mask = (fwd_ret.index.date >= valid_window.start) & (fwd_ret.index.date <= valid_window.end)
            fwd_valid = fwd_ret.loc[v_mask]
        else:
            fwd_valid = fwd_ret

        normed: dict[str, pd.Series] = {}
        stats: list[dict[str, Any]] = []
        total_weight = sum(max(abs(f.weight), 1e-6) for f in factors) or 1.0
        composite = pd.Series(0.0, index=panel.index, dtype=float)

        for f in factors:
            ok, msg, ast_stats = validate_expression(f.expression)
            if not ok:
                raise ValueError(f"因子 {f.id} 校验失败：{msg}")
            raw = eval_expression(f.expression, panel)
            z = _winsorize_zscore(raw).fillna(0.0)
            normed[f.id] = z
            composite = composite + z * (f.weight / total_weight)
            s_mat = z.unstack("instrument").sort_index()
            s_val = s_mat.reindex(fwd_valid.index)
            ic, ric, icir = _compute_ic_stats(s_val, fwd_valid)
            stats.append({
                "id": f.id,
                "name": f.name,
                "expression": f.expression,
                "valid_ic": ic,
                "valid_rank_ic": ric,
                "valid_icir": icir,
                "node_count": ast_stats["node_count"],
                "max_window": ast_stats["max_window"],
            })

        corr_max = 0.0
        if len(factors) >= 2:
            df_factors = pd.DataFrame(normed)
            if valid_window is not None:
                d_vals = df_factors.index.get_level_values("date").date
                df_sub = df_factors[(d_vals >= valid_window.start) & (d_vals <= valid_window.end)]
            else:
                df_sub = df_factors
            if len(df_sub) > 10:
                arr = df_sub.corr().abs().fillna(0.0).to_numpy(copy=True)
                np.fill_diagonal(arr, 0.0)
                corr_max = round(_safe_float(arr.max()), 4)

        return composite, stats, corr_max

    def run_backtest(
        self,
        panel: pd.DataFrame,
        score: pd.Series,
        splits: list[SplitWindow] | None = None,
        signals: list[AgentRiskSignal] | None = None,
        strategy_name: str = "TopkDropout",
        topk: int = 8,
        n_drop: int = 2,
        open_cost: float = 0.0005,
        close_cost: float = 0.0015,
        min_cost: float = 5.0,
        limit_threshold: float = 0.095,
        initial_cash: float = 1_000_000.0,
        factor_stats: list[dict[str, Any]] | None = None,
        notes: list[str] | None = None,
    ) -> BacktestReport:
        splits = splits or DEFAULT_SPLITS
        close_mat = panel["close"].unstack("instrument").sort_index()
        ret_mat = close_mat.pct_change(fill_method=None).fillna(0.0)
        fwd_ret_mat = close_mat.pct_change(fill_method=None).shift(-1)
        score_mat = score.unstack("instrument").reindex(close_mat.index)

        # 按标的建立严格时点索引的 Agent 信号列表
        sig_by_inst: dict[str, list[AgentRiskSignal]] = {}
        for s in signals or []:
            sig_by_inst.setdefault(s.instrument, []).append(s)
        for lst in sig_by_inst.values():
            lst.sort(key=lambda x: x.date)

        def _pit_signal(inst: str, day: date) -> tuple[bool, float]:
            lst = sig_by_inst.get(inst)
            if not lst:
                return False, 1.0
            chosen: AgentRiskSignal | None = None
            for item in lst:
                if item.date <= day:
                    chosen = item
                else:
                    break
            if chosen is None:
                return False, 1.0
            return chosen.risk_veto, float(chosen.weight_multiplier)

        all_dates = close_mat.index
        split_results: dict[str, SplitMetrics] = {}

        for sp in splits:
            mask = (all_dates.date >= sp.start) & (all_dates.date <= sp.end)
            sp_dates = all_dates[mask]
            if len(sp_dates) < 5:
                continue

            # 1. 计算算法层 IC / RankIC / ICIR（在调仓日前夜分数 vs 次日收益上计算）
            # 若带风控掩码，被 veto 的标的当日信号不参与候选买入评价
            sp_score = score_mat.loc[sp_dates].copy()
            veto_triggers = 0
            if signals:
                for dt_idx in sp_dates:
                    d_day = dt_idx.date()
                    for inst in sp_score.columns:
                        veto, mult = _pit_signal(inst, d_day)
                        if veto:
                            sp_score.loc[dt_idx, inst] = np.nan
                        elif mult < 1.0 and pd.notna(sp_score.loc[dt_idx, inst]):
                            sp_score.loc[dt_idx, inst] *= mult

            ic, rank_ic, icir = _compute_ic_stats(sp_score, fwd_ret_mat.loc[sp_dates])

            # 2. 按交易日推进模拟 TopkDropoutStrategy（t-1 收盘生成信号 -> t 日按规则换仓）
            cash = initial_cash
            holdings: dict[str, float] = {}  # inst -> shares
            nav_list: list[float] = []
            bench_list: list[float] = []
            date_strs: list[str] = []
            turnovers: list[float] = []
            bench_val = 1.0

            for idx_pos, dt_idx in enumerate(sp_dates):
                d_day = dt_idx.date()
                prices = close_mat.loc[dt_idx]
                day_rets = ret_mat.loc[dt_idx]

                # 计算开盘前盯市总资产与基准
                if idx_pos > 0:
                    bench_val *= (1.0 + _safe_float(day_rets.mean()))
                total_asset_pre = cash + sum(sh * _safe_float(prices.get(inst)) for inst, sh in holdings.items())
                if total_asset_pre <= 0:
                    total_asset_pre = cash

                traded_notional = 0.0
                if idx_pos > 0:
                    prev_dt = sp_dates[idx_pos - 1]
                    prev_day = prev_dt.date()
                    raw_scores = score_mat.loc[prev_dt].dropna()

                    # 检查严格 PIT Agent 风控掩码（使用 <= prev_day 可得信号）
                    adj_scores: dict[str, float] = {}
                    vetoed_today: set[str] = set()
                    for inst, sc in raw_scores.items():
                        veto, mult = _pit_signal(inst, prev_day) if signals else (False, 1.0)
                        if veto:
                            vetoed_today.add(inst)
                        else:
                            adj_scores[inst] = float(sc) * mult

                    ranked = sorted(adj_scores.items(), key=lambda kv: (-kv[1], kv[0]))
                    top_pool = [inst for inst, _ in ranked[: max(topk * 2, topk + n_drop)]]
                    rank_pos = {inst: r for r, (inst, _) in enumerate(ranked)}

                    # 强制因风控剔除 + 常规 TopkDropout 末位淘汰 n_drop 只
                    to_sell: list[str] = []
                    for inst in list(holdings.keys()):
                        if inst in vetoed_today:
                            to_sell.append(inst)
                            veto_triggers += 1

                    remaining_held = [inst for inst in holdings if inst not in to_sell]
                    # 不在 topk 且按排名最差的最多再淘汰 n_drop 只
                    out_of_top = [inst for inst in remaining_held if rank_pos.get(inst, 999999) >= topk]
                    out_of_top.sort(key=lambda inst: -rank_pos.get(inst, 999999))
                    to_sell.extend(out_of_top[:n_drop])

                    for inst in to_sell:
                        # A 股跌停不可卖出
                        if _safe_float(day_rets.get(inst)) <= -limit_threshold:
                            continue
                        px = _safe_float(prices.get(inst))
                        if px <= 0:
                            continue
                        notional = holdings.pop(inst) * px
                        fee = max(min_cost, notional * close_cost) if notional > 0 else 0.0
                        cash += max(notional - fee, 0.0)
                        traded_notional += notional

                    # 买入补齐至 topk
                    need_slots = max(topk - len(holdings), 0)
                    if need_slots > 0 and cash > 1000:
                        candidates = [
                            inst for inst in top_pool
                            if inst not in holdings
                            and inst not in vetoed_today
                            and _safe_float(day_rets.get(inst)) < limit_threshold
                        ][:need_slots]
                        if candidates:
                            per_slot = (cash * 0.98) / len(candidates)
                            for inst in candidates:
                                px = _safe_float(prices.get(inst))
                                if px <= 0:
                                    continue
                                shares = int(per_slot // (px * 100)) * 100
                                if shares <= 0:
                                    continue
                                notional = shares * px
                                fee = max(min_cost, notional * open_cost)
                                if cash >= notional + fee:
                                    cash -= (notional + fee)
                                    holdings[inst] = holdings.get(inst, 0.0) + shares
                                    traded_notional += notional

                total_asset_post = cash + sum(sh * _safe_float(prices.get(inst)) for inst, sh in holdings.items())
                nav_norm = total_asset_post / initial_cash
                nav_list.append(nav_norm)
                bench_list.append(bench_val)
                date_strs.append(d_day.isoformat())
                turnovers.append(traded_notional / max(total_asset_pre, 1.0) / 2.0)

            nav_arr = np.array(nav_list, dtype=float)
            bench_arr = np.array(bench_list, dtype=float)
            daily_rets = np.diff(nav_arr) / np.maximum(nav_arr[:-1], 1e-12)
            n_days = len(nav_arr)
            total_ret = nav_arr[-1] / nav_arr[0] - 1.0
            bench_ret = bench_arr[-1] / bench_arr[0] - 1.0
            ann_ret = (1.0 + total_ret) ** (252.0 / max(n_days - 1, 1)) - 1.0 if total_ret > -0.99 else -0.99
            ann_bench = (1.0 + bench_ret) ** (252.0 / max(n_days - 1, 1)) - 1.0 if bench_ret > -0.99 else -0.99
            excess_ann = ann_ret - ann_bench

            ret_std = float(np.std(daily_rets, ddof=1)) if len(daily_rets) > 2 else 0.0
            sharpe = (float(np.mean(daily_rets)) / ret_std * math.sqrt(252.0)) if ret_std > 1e-12 else 0.0

            peaks = np.maximum.accumulate(nav_arr)
            drawdowns = (peaks - nav_arr) / np.maximum(peaks, 1e-12)
            mdd_pct = float(np.max(drawdowns) * 100.0)
            calmar = (ann_ret * 100.0 / mdd_pct) if mdd_pct > 1e-6 else 0.0
            daily_turn_pct = float(np.mean(turnovers) * 100.0) if turnovers else 0.0

            split_results[sp.name] = SplitMetrics(
                split=sp.name,
                start=sp.start.isoformat(),
                end=sp.end.isoformat(),
                trading_days=n_days,
                ic=ic,
                rank_ic=rank_ic,
                icir=icir,
                annual_return_pct=round(_safe_float(ann_ret * 100.0), 2),
                excess_return_pct=round(_safe_float(excess_ann * 100.0), 2),
                sharpe=round(_safe_float(sharpe), 3),
                max_drawdown_pct=round(_safe_float(mdd_pct), 2),
                calmar=round(_safe_float(calmar), 3),
                daily_turnover_pct=round(_safe_float(daily_turn_pct), 2),
                annual_turnover=round(_safe_float(daily_turn_pct / 100.0 * 252.0), 2),
                nav_curve=_downsample_curve(date_strs, nav_list, bench_list),
                veto_count=veto_triggers,
            )

        return BacktestReport(
            engine="local_ashare",
            strategy_name=strategy_name,
            splits=split_results,
            factor_stats=factor_stats or [],
            notes=notes or [],
        )


class QlibSubprocessBackend:
    """独立虚拟环境真实 pyqlib 子进程调度器（需要设置 QLIB_PYTHON 与 QLIB_DATA_DIR）。"""

    engine_name: str = "qlib_subprocess"

    def __init__(self, qlib_python: str, qlib_data_dir: str):
        self.qlib_python = qlib_python
        self.qlib_data_dir = qlib_data_dir
        self.bridge_script = ROOT / "qlib_bridge" / "run_qlib.py"

    @classmethod
    def is_available(cls, settings: Settings | None = None) -> bool:
        s = settings or get_settings()
        try:
            return bool(
                s.qlib_python
                and s.qlib_data_dir
                and Path(s.qlib_python).exists()
                and (Path(s.qlib_data_dir) / "calendars" / "day.txt").exists()
                and (ROOT / "qlib_bridge" / "run_qlib.py").exists()
            )
        except OSError:
            return False

    def run_backtest(
        self,
        factors: list[FactorItem],
        splits: list[SplitWindow] | None = None,
        signals: list[AgentRiskSignal] | None = None,
        strategy_name: str = "AlphaTraceVetoStrategy",
        topk: int = 30,
        n_drop: int = 3,
        signal_ema_span: int = 5,
        factor_set: str = "alpha158",
        model_type: str = "lightgbm",
        train_window: SplitWindow | None = None,
    ) -> BacktestReport:
        splits = splits or DEFAULT_SPLITS
        eff_train = train_window or next((sp for sp in splits if sp.name == "train"), DEFAULT_SPLITS[0])
        with tempfile.TemporaryDirectory(prefix="alphatrace_qlib_") as tmp:
            tmp_dir = Path(tmp)
            sig_csv = write_signals_csv(signals or [], tmp_dir / "signals.csv") if signals else None
            spec_path = tmp_dir / "spec.json"
            out_path = tmp_dir / "out.json"
            spec = {
                "provider_uri": self.qlib_data_dir,
                "strategy_name": strategy_name,
                "topk": topk,
                "n_drop": n_drop,
                "signal_ema_span": signal_ema_span,
                "factor_set": factor_set,
                "model_type": model_type,
                "train_window": eff_train.model_dump(mode="json"),
                "factors": [f.model_dump(mode="json") for f in factors],
                "splits": [sp.model_dump(mode="json") for sp in splits],
                "signals_csv": str(sig_csv) if sig_csv else None,
            }
            spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
            proc = subprocess.run(
                [self.qlib_python, str(self.bridge_script), "backtest", "--spec", str(spec_path), "--out", str(out_path)],
                capture_output=True,
                text=True,
                timeout=600,
            )
            if proc.returncode != 0 or not out_path.exists():
                raise QuantBackendError(f"Qlib 子进程执行失败：{proc.stderr or proc.stdout}")
            data = json.loads(out_path.read_text(encoding="utf-8"))
            return BacktestReport.model_validate(data)


def get_backend(settings: Settings | None = None) -> LocalAShareBackend | QlibSubprocessBackend:
    s = settings or get_settings()
    if QlibSubprocessBackend.is_available(s):
        return QlibSubprocessBackend(s.qlib_python, s.qlib_data_dir)
    return LocalAShareBackend()
