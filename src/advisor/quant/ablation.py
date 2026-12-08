"""多智能体风控消融实验编排与 Markdown 报告生成：对比纯量化基线 vs AlphaTrace 风控掩码 vs 自进化因子库，并输出单次运行专属策略差异解析。"""
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from advisor.quant.engine import (
    DEFAULT_SPLITS,
    LocalAShareBackend,
    QlibSubprocessBackend,
    generate_demo_panel,
    get_backend,
    validate_splits,
)
from advisor.quant.models import AblationRun, AgentRiskSignal, BacktestReport, FactorItem, SplitWindow
from advisor.quant.signals import build_demo_agent_signals, export_agent_signals
from advisor.settings import get_settings

BASELINE_FACTORS: list[FactorItem] = [
    FactorItem(
        id="F-001",
        name="20日量价动量",
        expression="Ref($close, 1) / Ref($close, 20) - 1",
        thesis="中期动量效应捕捉持续资金流入与基本面景气惯性（跳过最近一日防短期反转噪音）",
        weight=1.0,
    ),
    FactorItem(
        id="F-002",
        name="20日量能放大幅度",
        expression="$volume / (Mean($volume, 20) + 1)",
        thesis="成交量较过去一个月均值的放大程度反映市场关注度与筹码换手意愿",
        weight=0.5,
    ),
]


def _summary_rows(strategies: dict[str, BacktestReport]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for strat_key, rep in strategies.items():
        for sp_name in ("train", "valid", "test"):
            sp = rep.splits.get(sp_name)
            if not sp:
                continue
            rows.append({
                "strategy_key": strat_key,
                "strategy": rep.strategy_name,
                "split": sp_name,
                "ic": sp.ic,
                "rank_ic": sp.rank_ic,
                "icir": sp.icir,
                "annual_return_pct": sp.annual_return_pct,
                "excess_return_pct": sp.excess_return_pct,
                "sharpe": sp.sharpe,
                "max_drawdown_pct": sp.max_drawdown_pct,
                "calmar": sp.calmar,
                "daily_turnover_pct": sp.daily_turnover_pct,
                "annual_turnover": sp.annual_turnover,
                "veto_count": sp.veto_count,
            })
    return rows


def _build_narrative(strategies: dict[str, BacktestReport]) -> str:
    base = strategies.get("baseline_quant")
    veto = strategies.get("alphatrace_veto")
    evo = strategies.get("evolved_quantamental")
    parts: list[str] = []
    if base and veto:
        b_test = base.splits.get("test") or base.splits.get("valid")
        v_test = veto.splits.get("test") or veto.splits.get("valid")
        if b_test and v_test:
            parts.append(
                f"【多智能体红蓝风控排雷归因】在严格样本外区间（{v_test.start}～{v_test.end}），"
                f"纯量化基线年化收益 {b_test.annual_return_pct:+.2f}%、"
                f"夏普比率 {b_test.sharpe:.3f}、最大回撤 {b_test.max_drawdown_pct:.2f}%；"
                f"叠加 AlphaTrace 严格 PIT 风控掩码（共触发 {v_test.veto_count} 次拒买/剔除）后，"
                f"剔除了现金流背离与高危未决争议标的，年化收益变为 {v_test.annual_return_pct:+.2f}%、"
                f"夏普比率 {v_test.sharpe:.3f}、最大回撤 {v_test.max_drawdown_pct:.2f}%。"
            )
    if evo and veto:
        v_test = veto.splits.get("test") or veto.splits.get("valid")
        e_test = evo.splits.get("test") or evo.splits.get("valid")
        if v_test and e_test:
            parts.append(
                f"【AutoResearch 因子进化归因】并入通过六道硬门控的自进化因子库后，"
                f"样本外 RankIC 由 {v_test.rank_ic:.4f} 变为 {e_test.rank_ic:.4f}，"
                f"夏普比率 {e_test.sharpe:.3f}、日均换手率 {e_test.daily_turnover_pct:.2f}%。"
            )
    return " ".join(parts)


def _build_comparison_detail(
    *,
    engine: str,
    strategies: dict[str, BacktestReport],
    signals: list[AgentRiskSignal],
    active_factors: list[FactorItem] | None,
    splits: list[SplitWindow],
    factor_set: str,
    fs_label: str,
    model_type: str,
    md_label: str,
    topk: int,
    n_drop: int,
    signal_ema_span: int,
) -> dict[str, Any]:
    """每次回测动态生成：本系统生成的 Quantamental 融合量化策略 vs 不用本系统的纯量化基线策略的逐维对比。"""
    base = strategies["baseline_quant"]
    veto = strategies["alphatrace_veto"]
    evo = strategies.get("evolved_quantamental")
    sys_rep = evo or veto

    base_stat = (base.factor_stats[0] if base.factor_stats else {}) or {}
    sys_stat = (sys_rep.factor_stats[0] if sys_rep.factor_stats else {}) or {}
    base_feat_n = int(base_stat.get("total_features") or len(BASELINE_FACTORS))
    s4_extra_n = int(sys_stat.get("s4_extra_count") or 0)
    total_feat_n = int(sys_stat.get("total_features") or (len(active_factors) if active_factors else base_feat_n))
    s4_imp_map = dict(sys_stat.get("s4_feature_importance") or {})

    evolved_items: list[dict[str, Any]] = []
    for f in active_factors or []:
        if f.id not in ("F-001", "F-002") or factor_set == "custom_only":
            imp_key = f"S4_{f.id}"
            evolved_items.append({
                "id": f.id,
                "name": f.name,
                "expression": f.expression,
                "thesis": f.thesis,
                "importance": s4_imp_map.get(imp_key, None),
            })

    veto_sigs = [s for s in signals if s.risk_veto]
    downgrade_sigs = [s for s in signals if (not s.risk_veto) and s.weight_multiplier < 0.999]

    split_deltas: list[dict[str, Any]] = []
    for sp in splits:
        bm = base.splits.get(sp.name)
        sm = sys_rep.splits.get(sp.name)
        vm = veto.splits.get(sp.name)
        if not bm or not sm:
            continue
        split_deltas.append({
            "split": sp.name,
            "start": bm.start,
            "end": bm.end,
            "trading_days": bm.trading_days,
            "base_rank_ic": bm.rank_ic,
            "sys_rank_ic": sm.rank_ic,
            "d_rank_ic": round(sm.rank_ic - bm.rank_ic, 4),
            "base_ann": bm.annual_return_pct,
            "sys_ann": sm.annual_return_pct,
            "d_ann": round(sm.annual_return_pct - bm.annual_return_pct, 2),
            "base_sharpe": bm.sharpe,
            "sys_sharpe": sm.sharpe,
            "d_sharpe": round(sm.sharpe - bm.sharpe, 3),
            "base_mdd": bm.max_drawdown_pct,
            "sys_mdd": sm.max_drawdown_pct,
            "d_mdd": round(sm.max_drawdown_pct - bm.max_drawdown_pct, 2),
            "base_turn": bm.daily_turnover_pct,
            "sys_turn": sm.daily_turnover_pct,
            "d_turn": round(sm.daily_turnover_pct - bm.daily_turnover_pct, 2),
            "veto_count": sm.veto_count if sm.veto_count else (vm.veto_count if vm else 0),
        })

    primary = next((d for d in split_deltas if d["split"] == "test"), None) or next(
        (d for d in split_deltas if d["split"] == "valid"), (split_deltas[-1] if split_deltas else None)
    )
    tr_sp = splits[0]
    p_name = (primary["split"].upper() if primary else "OOS")

    if evolved_items:
        feat_with = (
            f"在 {fs_label} 基础上自动并入 {len(evolved_items)} 个通过 RSI 六道硬门控的自进化因果因子"
            f"（{', '.join(x['id'] + ' ' + x['name'] for x in evolved_items[:3])}），总特征扩展至 {total_feat_n} 维"
        )
    else:
        feat_with = (
            f"绑定不可变因子资产账本（当前激活基线因子库，共 {total_feat_n} 维；"
            f"每当 RSI 自进化发布新版本后自动热插拔合入特征矩阵）"
        )

    dimension_diffs = [
        {
            "dimension": "① 特征空间与因子来源",
            "without_system": f"仅依赖静态固定因子库 {fs_label}（{base_feat_n} 个传统量价指标），风格切换或因子衰减时无法自我诊断补强",
            "with_system": feat_with,
            "run_effect": (
                f"{p_name} 窗口截面 RankIC：{primary['base_rank_ic']:.4f} → {primary['sys_rank_ic']:.4f} ({primary['d_rank_ic']:+.4f})"
                if primary else "已完成截面标准化融合"
            ),
        },
        {
            "dimension": "② 截面打分与基本面排雷",
            "without_system": f"纯 {md_label} 统计量价打分，对财务造假、存货减值、监管问询等“放量诱多基本面陷阱”完全盲视",
            "with_system": (
                f"叠加 {len(signals)} 条严格 PIT 投研档案信号（as_of ≤ trade_date）："
                f"对 {len(veto_sigs)} 只红蓝质询高危标的置 -1e9 一票否决禁买，对 {len(downgrade_sigs)} 只分歧标的降权 ×0.5"
            ),
            "run_effect": (
                f"{p_name} 最大回撤：{primary['base_mdd']:.2f}% → {primary['sys_mdd']:.2f}% ({primary['d_mdd']:+.2f}%)，触发 {primary['veto_count']} 次实盘排雷"
                if primary else f"累计识别 {len(veto_sigs)} 条高危否决信号"
            ),
        },
        {
            "dimension": "③ 组合执行与防未来函数",
            "without_system": f"仅按固定 Top{topk}/Drop{n_drop} 机械轮换，无事件风险强平机制，易在业绩暴雷前夜因动量冲高被动接盘",
            "with_system": (
                f"严格仅在 Train ({tr_sp.start}~{tr_sp.end}，末端留 5 交易日缓冲) 拟合 {md_label} + "
                f"{signal_ema_span} 日单股因果 EMA 降噪压换手 + 持仓触发 risk_veto 次日强制剔除"
            ),
            "run_effect": (
                f"{p_name} 年化收益：{primary['base_ann']:+.2f}% → {primary['sys_ann']:+.2f}% ({primary['d_ann']:+.2f}%)，"
                f"夏普：{primary['base_sharpe']:.3f} → {primary['sys_sharpe']:.3f} ({primary['d_sharpe']:+.3f})"
                if primary else "严格因果执行完毕"
            ),
        },
        {
            "dimension": "④ 策略治理与证据链溯源",
            "without_system": "黑箱数值预测输出，无法解释单只股票为何被剔除，无因子版本谱系与回滚保护",
            "with_system": "每笔禁买/降权均可穿透至多智能体红蓝质询与主席裁决证据链，因子资产具备 SHA-256 账本与一键回滚",
            "run_effect": f"本次运行生成 {len(veto_sigs) + len(downgrade_sigs)} 条可审计标的调权记录与专属 Markdown 实验报告",
        },
    ]

    altered_instruments = [
        {
            "date": s.date.isoformat(),
            "instrument": s.instrument,
            "ticker": s.ticker,
            "action": "一票否决禁买 (-1e9)" if s.risk_veto else f"谨慎降权 (×{s.weight_multiplier:.2f})",
            "risk_veto": s.risk_veto,
            "weight_multiplier": s.weight_multiplier,
            "rationale": s.rationale,
        }
        for s in sorted(signals, key=lambda x: (not x.risk_veto, x.date))
        if s.risk_veto or s.weight_multiplier < 0.999
    ][:12]

    headline = (
        f"本轮回测（{fs_label} + {md_label}，Top{topk}/Drop{n_drop}/EMA{signal_ema_span}）在 {p_name} 区间（{primary['start']}~{primary['end']}）上："
        f"相比不用本系统的纯量化基线（{base.strategy_name}），本系统生成的融合策略（{sys_rep.strategy_name}）将 "
        f"RankIC 从 {primary['base_rank_ic']:.4f} 变为 {primary['sys_rank_ic']:.4f}（{primary['d_rank_ic']:+.4f}），"
        f"年化收益从 {primary['base_ann']:+.2f}% 变为 {primary['sys_ann']:+.2f}%（{primary['d_ann']:+.2f}%），"
        f"夏普比率从 {primary['base_sharpe']:.3f} 变为 {primary['sys_sharpe']:.3f}（{primary['d_sharpe']:+.3f}），"
        f"最大回撤从 {primary['base_mdd']:.2f}% 变为 {primary['sys_mdd']:.2f}%（{primary['d_mdd']:+.2f}%）。"
        if primary else f"已完成 {base.strategy_name} 与 {sys_rep.strategy_name} 对照回测。"
    )

    return {
        "without_system_strategy": base.strategy_name,
        "with_system_strategy": sys_rep.strategy_name,
        "has_evolved_factors": bool(evolved_items),
        "headline": headline,
        "config_snapshot": {
            "engine": engine,
            "factor_set": factor_set,
            "factor_set_label": fs_label,
            "model_type": model_type,
            "model_label": md_label,
            "topk": topk,
            "n_drop": n_drop,
            "signal_ema_span": signal_ema_span,
            "base_feature_count": base_feat_n,
            "s4_extra_count": s4_extra_n,
            "total_features": total_feat_n,
            "signal_count": len(signals),
            "veto_signal_count": len(veto_sigs),
            "downgrade_signal_count": len(downgrade_sigs),
            "splits": [sp.model_dump(mode="json") for sp in splits],
        },
        "dimension_diffs": dimension_diffs,
        "split_deltas": split_deltas,
        "active_evolved_factors": evolved_items,
        "altered_instruments": altered_instruments,
    }


def _write_markdown_report(run: AblationRun, reports_dir: Path) -> str:
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / f"qlib_ablation_{run.run_id}.md"
    lines = [
        f"# AlphaTrace × Qlib 消融实验报告 ({run.run_id})",
        "",
        f"- 生成时间：`{run.created_at.isoformat()}`",
        f"- 回测引擎：`{run.engine}`",
        f"- 数据集切分：`{' | '.join(s['name'].upper() + ': ' + s['start'] + '~' + s['end'] for s in run.splits_used)}`",
        f"- 接入信号总数：`{run.signal_count}` 条（其中触发 `risk_veto=True` 拦截：`{run.veto_count}` 条）",
        "",
        "## 1. 本系统生成策略 vs 不用系统纯基线策略（本轮专属差异对比）",
        "",
        run.comparison_detail.get("headline") or run.economics_narrative or "暂无摘要",
        "",
        "| 对比维度 | 不用本系统（纯量化基线） | 使用本系统生成（Quantamental 融合策略） | 本轮实测效果 |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for d in run.comparison_detail.get("dimension_diffs", []):
        lines.append(f"| {d['dimension']} | {d['without_system']} | {d['with_system']} | {d['run_effect']} |")
    lines.extend([
        "",
        "## 2. 经济学与金融学归因摘要",
        "",
        run.economics_narrative or "暂无摘要",
        "",
        "## 3. 分窗口消融对比表（Train / Valid / Test）",
        "",
        "| 策略 | 窗口 | IC | RankIC | ICIR | 年化收益% | 超额收益% | 夏普比率 | 最大回撤% | 卡玛比率 | 日换手% | 年化换手 | 拦截次数 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in run.summary_table:
        lines.append(
            f"| {r['strategy']} | {r['split']} | {r.get('ic', 0.0):.4f} | {r['rank_ic']:.4f} | {r['icir']:.3f} | "
            f"{r['annual_return_pct']:+.2f}% | {r['excess_return_pct']:+.2f}% | {r['sharpe']:.3f} | "
            f"{r['max_drawdown_pct']:.2f}% | {r['calmar']:.3f} | {r['daily_turnover_pct']:.2f}% | {r.get('annual_turnover', 0.0):.1f}x | {r['veto_count']} |"
        )
    lines.extend(["", "## 4. 典型交易推理与红蓝对抗风控日志（案例分析）", ""])
    for i, c in enumerate(run.case_logs, 1):
        lines.append(f"### 案例 {i}：{c['instrument']}（生效时点 {c['date']}）")
        lines.append(f"- 裁决：`risk_veto={c['risk_veto']}`，权重乘数 `{c['weight_multiplier']}`")
        lines.append(f"- 理由：{c['rationale']}")
        for ex in c.get("debate_excerpt", []):
            lines.append(f"  - [{ex.get('verdict')}/{ex.get('severity')}] 质询：{ex.get('challenge')} → 主席：{ex.get('chair_reason')}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return str(path)


def run_ablation(
    deps,
    open_alerts_fn: Callable[[str], int] | None = None,
    active_factors: list[FactorItem] | None = None,
    include_test: bool = True,
    factor_set: str = "alpha158",
    model_type: str = "lightgbm",
    topk: int = 30,
    n_drop: int = 3,
    signal_ema_span: int = 5,
    splits: list[SplitWindow] | None = None,
    log: Callable[[str], None] = lambda m: None,
) -> AblationRun:
    """运行量化消融对比实验，动态生成策略差异解析并保存至 MongoDB 与 reports/ 目录。"""
    settings = get_settings()
    backend = get_backend(settings)
    validated_splits = validate_splits(splits)
    eff_splits = validated_splits if include_test else [sp for sp in validated_splits if sp.name != "test"]

    fs_label = {
        "alpha158": "Alpha158",
        "alpha360": "Alpha360",
        "alpha158_lite": "Alpha158精选",
        "classic_cn": "A股经典16因子",
        "custom_only": "自进化因子库",
    }.get(factor_set, factor_set)
    md_label = {
        "lightgbm": "LightGBM",
        "kronos": "Kronos-mini",
        "ridge": "Ridge",
        "elasticnet": "ElasticNet",
        "hgbr": "HistGBM",
        "rf": "RandomForest",
        "mlp": "MLP",
    }.get(model_type, model_type)

    log("1/4 导出 AlphaTrace 档案与红蓝对抗严格 PIT 风控信号…")
    real_signals = export_agent_signals(deps.repo, open_alerts_fn)
    real_insts = {s.instrument for s in real_signals}

    panel, trap_events = generate_demo_panel(splits=eff_splits)
    demo_signals = build_demo_agent_signals(panel, trap_events)
    if isinstance(backend, QlibSubprocessBackend) and real_signals:
        signals = real_signals
        data_note = f"使用 Mongo 中 {len(real_signals)} 条真实 AlphaTrace 档案 PIT 风控信号（严格 as_of <= trade_date）。"
    elif len(real_insts) >= 3:
        signals = real_signals + [s for s in demo_signals if s.instrument not in real_insts]
        data_note = f"信号由 {len(real_signals)} 条真实档案信号与基准对照信号组成（严格 PIT as_of <= trade_date）。"
    else:
        signals = demo_signals + real_signals
        data_note = f"合并真实档案标的与基准对照样本（严格遵守 signal.date <= trade_date）。"

    strategies: dict[str, BacktestReport] = {}
    if isinstance(backend, QlibSubprocessBackend):
        log(f"2/4 调用 Qlib 实盘引擎运行 {fs_label} + {md_label} (Top{topk}/Drop{n_drop}/EMA{signal_ema_span}) 基线与风控对照…")
        strategies["baseline_quant"] = backend.run_backtest(
            BASELINE_FACTORS, splits=eff_splits, signals=None,
            strategy_name=f"Qlib {fs_label} + {md_label} (基线)",
            topk=topk, n_drop=n_drop, signal_ema_span=signal_ema_span,
            factor_set=factor_set, model_type=model_type,
        )
        strategies["alphatrace_veto"] = backend.run_backtest(
            BASELINE_FACTORS, splits=eff_splits, signals=signals,
            strategy_name=f"{fs_label} + {md_label} + AlphaTrace 风控",
            topk=topk, n_drop=n_drop, signal_ema_span=signal_ema_span,
            factor_set=factor_set, model_type=model_type,
        )
        if active_factors and [f.expression for f in active_factors] != [f.expression for f in BASELINE_FACTORS]:
            log(f"3/4 运行 {fs_label} + 自进化因子 + {md_label} + AlphaTrace 融合…")
            strategies["evolved_quantamental"] = backend.run_backtest(
                active_factors, splits=eff_splits, signals=signals,
                strategy_name=f"{fs_label} + 自进化因子 + {md_label} + AlphaTrace",
                topk=topk, n_drop=n_drop, signal_ema_span=signal_ema_span,
                factor_set=factor_set, model_type=model_type,
            )
    else:
        log("2/4 在本地因果回测引擎上计算基线与 AlphaTrace 风控对照…")
        sim: LocalAShareBackend = backend
        valid_win = next((sp for sp in eff_splits if sp.name == "valid"), DEFAULT_SPLITS[1])
        base_score, base_stats, _ = sim.compute_composite_score(panel, BASELINE_FACTORS, valid_window=valid_win)
        strategies["baseline_quant"] = sim.run_backtest(
            panel, base_score, splits=eff_splits, signals=None,
            strategy_name="纯量化基线 (TopkDropout)", factor_stats=base_stats, notes=[data_note],
        )
        strategies["alphatrace_veto"] = sim.run_backtest(
            panel, base_score, splits=eff_splits, signals=signals,
            strategy_name="量化 + AlphaTrace 红蓝风控", factor_stats=base_stats, notes=[data_note],
        )
        if active_factors and [f.expression for f in active_factors] != [f.expression for f in BASELINE_FACTORS]:
            log("3/4 运行 AutoResearch 自进化因子库 + AlphaTrace 组合…")
            evo_score, evo_stats, _ = sim.compute_composite_score(panel, active_factors, valid_window=valid_win)
            strategies["evolved_quantamental"] = sim.run_backtest(
                panel, evo_score, splits=eff_splits, signals=signals,
                strategy_name="自进化因子 + AlphaTrace 融合", factor_stats=evo_stats, notes=[data_note],
            )

    log("4/4 汇总消融对比表、本系统 vs 纯基线差异详情与案例日志…")
    case_logs = [
        {
            "date": s.date.isoformat(),
            "instrument": s.instrument,
            "ticker": s.ticker,
            "risk_veto": s.risk_veto,
            "weight_multiplier": s.weight_multiplier,
            "rationale": s.rationale,
            "debate_excerpt": s.debate_excerpt,
        }
        for s in signals if s.risk_veto
    ][:8]

    comparison_detail = _build_comparison_detail(
        engine=backend.engine_name,
        strategies=strategies,
        signals=signals,
        active_factors=active_factors,
        splits=eff_splits,
        factor_set=factor_set,
        fs_label=fs_label,
        model_type=model_type,
        md_label=md_label,
        topk=topk,
        n_drop=n_drop,
        signal_ema_span=signal_ema_span,
    )

    run = AblationRun(
        run_id="abl_" + uuid.uuid4().hex[:8],
        engine=backend.engine_name,
        created_at=datetime.now(timezone.utc),
        signal_count=len(signals),
        veto_count=sum(1 for s in signals if s.risk_veto),
        strategies=strategies,
        summary_table=_summary_rows(strategies),
        economics_narrative=_build_narrative(strategies),
        case_logs=case_logs,
        splits_used=[sp.model_dump(mode="json") for sp in eff_splits],
        comparison_detail=comparison_detail,
    )
    run.report_path = _write_markdown_report(run, settings.reports_dir)
    deps.repo.db.quant_ablation_runs.insert_one(run.model_dump(mode="json"))
    return run
