"""切入点 2 消融实验编排与 Markdown 报告生成：对比纯量化基线 vs AlphaTrace 风控掩码 vs 进化因子库。"""
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from advisor.quant.engine import DEFAULT_SPLITS, LocalAShareBackend, QlibSubprocessBackend, generate_demo_panel, get_backend
from advisor.quant.models import AblationRun, BacktestReport, FactorItem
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


def _write_markdown_report(run: AblationRun, reports_dir: Path) -> str:
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / f"qlib_ablation_{run.run_id}.md"
    lines = [
        f"# AlphaTrace × Qlib 消融实验报告 ({run.run_id})",
        "",
        f"- 生成时间：`{run.created_at.isoformat()}`",
        f"- 回测引擎：`{run.engine}`",
        f"- 接入信号总数：`{run.signal_count}` 条（其中触发 `risk_veto=True` 拦截：`{run.veto_count}` 条）",
        "",
        "## 1. 经济学与金融学归因摘要",
        "",
        run.economics_narrative or "暂无摘要",
        "",
        "## 2. 分窗口消融对比表（Train / Valid / Test）",
        "",
        "| 策略 | 窗口 | IC | RankIC | ICIR | 年化收益% | 超额收益% | 夏普比率 | 最大回撤% | 卡玛比率 | 日换手% | 年化换手 | 拦截次数 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in run.summary_table:
        lines.append(
            f"| {r['strategy']} | {r['split']} | {r.get('ic', 0.0):.4f} | {r['rank_ic']:.4f} | {r['icir']:.3f} | "
            f"{r['annual_return_pct']:+.2f}% | {r['excess_return_pct']:+.2f}% | {r['sharpe']:.3f} | "
            f"{r['max_drawdown_pct']:.2f}% | {r['calmar']:.3f} | {r['daily_turnover_pct']:.2f}% | {r.get('annual_turnover', 0.0):.1f}x | {r['veto_count']} |"
        )
    lines.extend(["", "## 3. 典型交易推理与红蓝对抗风控日志（案例分析）", ""])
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
    log: Callable[[str], None] = lambda m: None,
) -> AblationRun:
    """运行量化消融对比实验，保存至 MongoDB 与 reports/ 目录。"""
    settings = get_settings()
    backend = get_backend(settings)
    splits = DEFAULT_SPLITS if include_test else DEFAULT_SPLITS[:2]

    fs_label = {
        "alpha158": "Alpha158",
        "alpha360": "Alpha360",
        "alpha158_lite": "Alpha158精选",
        "classic_cn": "A股经典16因子",
        "custom_only": "自进化因子库",
    }.get(factor_set, factor_set)
    md_label = {
        "lightgbm": "LightGBM",
        "ridge": "Ridge",
        "elasticnet": "ElasticNet",
        "hgbr": "HistGBM",
        "rf": "RandomForest",
        "mlp": "MLP",
    }.get(model_type, model_type)

    log("1/4 导出 AlphaTrace 档案与红蓝对抗严格 PIT 风控信号…")
    real_signals = export_agent_signals(deps.repo, open_alerts_fn)
    real_insts = {s.instrument for s in real_signals}

    panel, trap_events = generate_demo_panel()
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
            BASELINE_FACTORS, splits=splits, signals=None,
            strategy_name=f"Qlib {fs_label} + {md_label} (基线)",
            topk=topk, n_drop=n_drop, signal_ema_span=signal_ema_span,
            factor_set=factor_set, model_type=model_type,
        )
        strategies["alphatrace_veto"] = backend.run_backtest(
            BASELINE_FACTORS, splits=splits, signals=signals,
            strategy_name=f"{fs_label} + {md_label} + AlphaTrace 风控",
            topk=topk, n_drop=n_drop, signal_ema_span=signal_ema_span,
            factor_set=factor_set, model_type=model_type,
        )
        if active_factors and [f.expression for f in active_factors] != [f.expression for f in BASELINE_FACTORS]:
            log(f"3/4 运行 {fs_label} + 自进化因子 + {md_label} + AlphaTrace 融合…")
            strategies["evolved_quantamental"] = backend.run_backtest(
                active_factors, splits=splits, signals=signals,
                strategy_name=f"{fs_label} + 自进化因子 + {md_label} + AlphaTrace",
                topk=topk, n_drop=n_drop, signal_ema_span=signal_ema_span,
                factor_set=factor_set, model_type=model_type,
            )
    else:
        log("2/4 在本地因果回测引擎上计算基线与 AlphaTrace 风控对照…")
        sim: LocalAShareBackend = backend
        valid_win = DEFAULT_SPLITS[1]
        base_score, base_stats, _ = sim.compute_composite_score(panel, BASELINE_FACTORS, valid_window=valid_win)
        strategies["baseline_quant"] = sim.run_backtest(
            panel, base_score, splits=splits, signals=None,
            strategy_name="纯量化基线 (TopkDropout)", factor_stats=base_stats, notes=[data_note],
        )
        strategies["alphatrace_veto"] = sim.run_backtest(
            panel, base_score, splits=splits, signals=signals,
            strategy_name="量化 + AlphaTrace 红蓝风控", factor_stats=base_stats, notes=[data_note],
        )
        if active_factors and [f.expression for f in active_factors] != [f.expression for f in BASELINE_FACTORS]:
            log("3/4 运行 S4 AutoResearch 进化因子库 + AlphaTrace 组合…")
            evo_score, evo_stats, _ = sim.compute_composite_score(panel, active_factors, valid_window=valid_win)
            strategies["evolved_quantamental"] = sim.run_backtest(
                panel, evo_score, splits=splits, signals=signals,
                strategy_name="S4 进化因子 + AlphaTrace 融合", factor_stats=evo_stats, notes=[data_note],
            )

    log("4/4 汇总消融对比表、经济学归因与案例日志…")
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
    )
    run.report_path = _write_markdown_report(run, settings.reports_dir)
    deps.repo.db.quant_ablation_runs.insert_one(run.model_dump(mode="json"))
    return run
