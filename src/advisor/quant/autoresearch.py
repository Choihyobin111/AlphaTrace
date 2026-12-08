"""切入点 4（S4 AutoResearch）：Valid 诊断 → 因子猜想/表达式生成 → Train/Valid 回测 → 六道硬门控 → 审批/发布/回滚 → 锁定 OOS 终测。

严格隔离原则：
- 独立集合 quant_factor_assets / quant_evo_runs / quant_evo_events / quant_ablation_runs，不污染既有 RSI S1-S3 集合；
- 进化、诊断与六道门控阶段只准使用 Train 与 Valid 窗口，绝不触碰 Test 窗口；
- 仅在人类批准或显式触发 evaluate_locked_test 时才计算并披露 2025-2026 严格 OOS 表现。
"""
import uuid
from datetime import date, datetime, timezone
from typing import Any, Callable

from pydantic import BaseModel, Field
from pymongo import ASCENDING, DESCENDING
from pymongo.database import Database
from pymongo.errors import DuplicateKeyError

from advisor.harness import Budget
from advisor.quant.ablation import BASELINE_FACTORS, run_ablation
from advisor.quant.engine import DEFAULT_SPLITS, LocalAShareBackend, QlibSubprocessBackend, generate_demo_panel, get_backend
from advisor.quant.expressions import validate_expression
from advisor.quant.models import (
    AblationRun,
    BacktestReport,
    FactorAsset,
    FactorDiagnosis,
    FactorEvoRun,
    FactorItem,
)
from advisor.quant.signals import export_agent_signals
from advisor.rsi.ledger import ACTIVATING, LedgerError, content_hash
from advisor.rsi.models import GateResult

MAX_NODE_COUNT = 25
MAX_CONST_COUNT = 4
MAX_FACTOR_CORR = 0.85
MAX_DAILY_TURNOVER_PCT = 35.0
MAX_TRAIN_VALID_IC_GAP = 0.08


class EvoTransitionError(Exception):
    pass


class FactorProposalDraft(BaseModel):
    name: str = Field(min_length=2, max_length=60)
    expression: str = Field(min_length=3, max_length=250)
    thesis: str = Field(min_length=10, max_length=350)
    hypothesis: str = Field(min_length=6, max_length=200)
    change_reason: str = Field(min_length=10, max_length=200)


# 当未配置大模型或离线运行时的经济学候选因子库（按针对不同诊断问题的金融逻辑排序）
FALLBACK_CANDIDATES: list[dict[str, str]] = [
    {
        "issue": "high_vol_drawdown",
        "name": "20日低波防御因子 (Low Volatility Alpha)",
        "expression": "-Std($close / Ref($close, 1) - 1, 20)",
        "thesis": "A 股存在显著低波动异象（Betting Against Beta），低特质波动率标的在高分化震荡市中抗跌且持续跑赢高波题材股",
        "hypothesis": "当前基线因子在震荡期高波风险暴露过大，引入20日负波动率低波因子有望大幅压降回撤并提升 Valid RankIC 与夏普",
        "change_reason": "S4 进化：针对 Valid 高波回撤引入20日低波防御因子以改善风险调整后收益",
    },
    {
        "issue": "ic_decay",
        "name": "20日量价协同相关性 (Price-Volume Synergy)",
        "expression": "Corr($close, $volume, 20)",
        "thesis": "量价同向放大通常反映机构稳步吸筹、趋势健康；量价背离则往往对应高位派发或流动性衰竭陷阱",
        "hypothesis": "在单纯价格动量基础上融入20日量价滚动相关系数，可过滤无量空涨与高位放量滞涨噪声",
        "change_reason": "S4 进化：补充20日量价滚动相关因子强化对真假突破的横截面识别能力",
    },
    {
        "issue": "high_turnover",
        "name": "平滑均线偏离度 (Smoothed Trend Deviation)",
        "expression": "Mean($close, 10) / Mean($close, 60) - 1",
        "thesis": "双均线相对偏离过滤了单日噪声抖动，捕捉中期机构配置趋势，从而有效压低不必要的高频调仓换手与交易摩擦",
        "hypothesis": "短期量价比率波动大导致高换手磨损净值，引入中长平滑趋势偏离有望降低日均换手率",
        "change_reason": "S4 进化：引入10/60日均线平滑趋势因子以降低调仓换手与交易成本损耗",
    },
    {
        "issue": "low_signal",
        "name": "10日收益波动比 (Short-Term Stability)",
        "expression": "Rank(-Std($close / Ref($close, 1) - 1, 10))",
        "thesis": "对过去两周日内收益率波动进行横截面排序，筛选微观交易结构最平稳的标的增强组合稳定性",
        "hypothesis": "短周期横截面低波排序可作为中期因子的正交补充，提升多头组合收益稳定性",
        "change_reason": "S4 进化：引入10日截面稳定性排序因子优化短端交易拥挤度",
    },
]


def _now() -> datetime:
    return datetime.now(timezone.utc)


class FactorLedger:
    """只追加、可回滚的 S4 量化因子资产账本（独立 Mongo 集合，不触碰 RSI S1-S3 集合）。"""

    def __init__(self, db: Database):
        self.db = db
        db.quant_factor_assets.create_index("version", unique=True)
        db.quant_evo_runs.create_index("run_id", unique=True)
        db.quant_evo_events.create_index([("ts", ASCENDING)])
        db.quant_ablation_runs.create_index("run_id", unique=True)

    def latest_version(self) -> int | None:
        doc = self.db.quant_factor_assets.find_one({}, sort=[("version", DESCENDING)], projection={"version": 1})
        return doc["version"] if doc else None

    def get_asset(self, version: int) -> FactorAsset | None:
        doc = self.db.quant_factor_assets.find_one({"version": version}, projection={"_id": 0})
        return FactorAsset.model_validate(doc) if doc else None

    def list_assets(self) -> list[FactorAsset]:
        return [
            FactorAsset.model_validate(d)
            for d in self.db.quant_factor_assets.find({}, projection={"_id": 0}).sort("version", ASCENDING)
        ]

    def active_version(self) -> int | None:
        doc = self.db.quant_evo_events.find_one(
            {"action": {"$in": list(ACTIVATING)}},
            sort=[("ts", DESCENDING), ("seq", DESCENDING)],
        )
        return doc["active_version"] if doc else None

    def active_asset(self) -> FactorAsset | None:
        v = self.active_version()
        return self.get_asset(v) if v is not None else None

    def event(self, action: str, actor: str, **fields: Any) -> None:
        seq = self.db.quant_evo_events.count_documents({})
        self.db.quant_evo_events.insert_one({"action": action, "actor": actor, "ts": _now(), "seq": seq, **fields})

    def list_events(self, limit: int = 100) -> list[dict]:
        cur = self.db.quant_evo_events.find({}, projection={"_id": 0}).sort([("ts", DESCENDING), ("seq", DESCENDING)]).limit(limit)
        return list(cur)

    def append_asset(
        self,
        factors: list[FactorItem],
        change_reason: str,
        created_by: str,
        parent_version: int | None,
        run_id: str | None = None,
    ) -> FactorAsset:
        if len(change_reason.strip()) < 10:
            raise LedgerError("change_reason 不少于 10 个字")
        latest = self.latest_version()
        if latest is not None and parent_version is None:
            raise LedgerError("非首版因子资产必须声明 parent_version")
        payload = [f.model_dump(mode="json") for f in factors]
        asset = FactorAsset(
            version=(latest or 0) + 1,
            parent_version=parent_version,
            factors=factors,
            sha256=content_hash(payload),
            change_reason=change_reason,
            run_id=run_id,
            created_by=created_by,
            created_at=_now(),
        )
        try:
            self.db.quant_factor_assets.insert_one(asset.model_dump(mode="json"))
        except DuplicateKeyError as e:
            raise LedgerError(f"因子库 v{asset.version} 已存在") from e
        return asset

    def bootstrap(self, actor: str = "system") -> bool:
        if self.latest_version() is not None:
            return False
        asset = self.append_asset(
            BASELINE_FACTORS,
            "初始基线：经典20日价格动量与量能异常双因子组合",
            actor,
            None,
        )
        self.event("bootstrap", actor, active_version=asset.version, detail="因子库 v1 基线启用")
        return True

    def insert_run(self, run: FactorEvoRun) -> None:
        self.db.quant_evo_runs.insert_one(run.model_dump(mode="json"))

    def save_run(self, run: FactorEvoRun) -> None:
        run.updated_at = _now()
        self.db.quant_evo_runs.replace_one({"run_id": run.run_id}, run.model_dump(mode="json"))

    def get_run(self, run_id: str) -> FactorEvoRun | None:
        doc = self.db.quant_evo_runs.find_one({"run_id": run_id}, projection={"_id": 0})
        return FactorEvoRun.model_validate(doc) if doc else None

    def list_runs(self, limit: int = 50) -> list[FactorEvoRun]:
        cur = self.db.quant_evo_runs.find({}, projection={"_id": 0}).sort("created_at", DESCENDING).limit(limit)
        return [FactorEvoRun.model_validate(d) for d in cur]

    def tried_directions(self) -> set[str]:
        cur = self.db.quant_evo_runs.find(
            {"status": {"$in": ["rejected", "rolled_back", "released", "approved", "review"]}},
            projection={"direction": 1},
        )
        return {d["direction"] for d in cur if d.get("direction")}


def diagnose_valid(base_report: BacktestReport) -> FactorDiagnosis:
    """只读取 Valid 集表现进行纯代码故障诊断，绝对不读取 Test 集。"""
    v = base_report.splits["valid"]
    if v.daily_turnover_pct > 25.0:
        issue = "high_turnover"
        summary = f"Valid 集日均换手率偏高 ({v.daily_turnover_pct:.2f}%)，交易摩擦侵蚀超额收益，建议引入平滑趋势/低换手因子。"
    elif v.max_drawdown_pct > 15.0 or v.sharpe < 0.8:
        issue = "high_vol_drawdown"
        summary = f"Valid 集最大回撤 {v.max_drawdown_pct:.2f}% / 夏普 {v.sharpe:.3f}，高波风险暴露过大，需引入波动率惩罚或低波防御因子。"
    elif v.rank_ic < 0.03:
        issue = "ic_decay"
        summary = f"Valid 集截面 RankIC 仅 {v.rank_ic:.4f}（低于 0.03 目标），横截面排序区分度不足，需补充量价背离/复合结构因子。"
    else:
        issue = "low_signal"
        summary = f"Valid 集当前 RankIC={v.rank_ic:.4f}、夏普={v.sharpe:.3f}，尝试发掘低相关正交 Alpha 以继续提升夏普与卡玛比率。"
    return FactorDiagnosis(
        primary_issue=issue,
        summary=summary,
        valid_rank_ic=v.rank_ic,
        valid_sharpe=v.sharpe,
        valid_turnover_pct=v.daily_turnover_pct,
        valid_mdd_pct=v.max_drawdown_pct,
        regime_detail={
            "valid_ic": v.ic,
            "valid_icir": v.icir,
            "valid_annual_return_pct": v.annual_return_pct,
            "valid_excess_return_pct": v.excess_return_pct,
        },
    )


def _propose_candidate(
    deps,
    ledger: FactorLedger,
    diagnosis: FactorDiagnosis,
    active_factors: list[FactorItem],
) -> tuple[FactorItem, str, str]:
    existing_exprs = {f.expression.strip() for f in active_factors}
    tried = ledger.tried_directions()
    next_id = f"F-{len(active_factors) + 1:03d}"

    # 优先检查是否配置可用 LLM 且不是离线 Fake 触发外网，若大模型可用则由 LLM 提出猜想
    try:
        llm = getattr(deps, "llm", None)
        is_configured = bool(llm) and (
            not hasattr(llm, "settings") or bool(getattr(llm.settings, "deepseek_api_key", ""))
        )
        # 检查是否 FakeLLM（FakeLLM 没有 FactorProposalDraft 专项分支时会退回默认或抛异常，所以外层兜底）
        if is_configured and type(llm).__name__ != "FakeLLM":
            sys_prompt = (
                "你是资深量化 Alpha 研究员，正在运行 S4 AutoResearch 闭环。"
                "请根据 Valid 集诊断报告，提出 1 个严格因果的 Qlib 表达式因子用于改善组合。\n"
                "可用字段：$close, $open, $high, $low, $volume, $vwap。\n"
                "可用算子：Ref(x,d), Mean(x,d), Std(x,d), Max(x,d), Min(x,d), Delta(x,d), Sum(x,d), EMA(x,d), "
                "Corr(x,y,d), Abs(x), Log(x), Sign(x)，窗口 d 必须为正整数 [1,250]（不要使用单参数 Rank(x) 或 CSZScore(x)，系统会自动做截面标准化）。\n"
                "严禁使用负数窗口、严禁复杂常数堆砌，且必须给出清晰的经济学原理解释。"
            )
            recent_runs = ledger.list_runs(limit=5)
            history_lines: list[str] = []
            for r in recent_runs:
                cv = (r.eval_splits or {}).get("cand", {}).get("valid", {})
                bv = (r.eval_splits or {}).get("base", {}).get("valid", {})
                d_ic = float(cv.get("rank_ic", 0.0)) - float(bv.get("rank_ic", 0.0))
                d_sh = float(cv.get("sharpe", 0.0)) - float(bv.get("sharpe", 0.0))
                turn = float(cv.get("daily_turnover_pct", 0.0))
                history_lines.append(
                    f"- [{r.status}] {r.candidate_factor.name}: `{r.candidate_factor.expression}` | "
                    f"ΔValidRankIC={d_ic:+.4f}, ΔSharpe={d_sh:+.3f}, 日换手={turn:.1f}% | "
                    f"反馈={r.reject_reason or '通过全部六道门控'}"
                )
            history_block = "\n".join(history_lines) if history_lines else "（暂无历史试错记录）"

            user_prompt = (
                f"当前激活因子（后端采用严格 Train-only Ridge 拟合 5 日收益目标 + 5 日因果 EMA 平滑 + CSI300 Top30/Drop3）：\n"
                + "\n".join(f"- {f.id} {f.name}: {f.expression}" for f in active_factors)
                + f"\n\nValid 诊断：{diagnosis.primary_issue} - {diagnosis.summary}"
                + f"\n\n历史进化反思日志（请吸取被拒教训，针对性修正 IC 衰减/换手/回撤问题，勿重复旧表达式）：\n{history_block}"
                + f"\n已尝试过的方向：{sorted(tried)[:10]}"
            )
            h = deps.harness("quant-propose", "quick", date.today(), Budget(limits={"tokens": 60_000, "wall_clock_s": 120}),
                             node="quant_propose", principal="optimizer")
            feedback = ""
            for _attempt in range(3):
                prompt_with_fb = user_prompt + (f"\n\n上一次生成未通过校验，请修正：{feedback}" if feedback else "")
                draft: FactorProposalDraft = h.llm("reason", sys_prompt, prompt_with_fb, FactorProposalDraft, purpose="quant_s4_propose")
                expr = draft.expression.strip()
                ok, err_msg, _ = validate_expression(expr)
                d_key = f"S4:{expr}"
                if ok and expr not in existing_exprs and d_key not in tried:
                    return (
                        FactorItem(id=next_id, name=draft.name, expression=expr, thesis=draft.thesis, weight=1.0),
                        draft.hypothesis,
                        draft.change_reason,
                    )
                feedback = err_msg if not ok else f"表达式 `{expr}` 已存在或已尝试过，请换一个全新的因子思路"
    except Exception:
        pass

    # 离线/确定性候选池按诊断优先级匹配
    ordered = sorted(FALLBACK_CANDIDATES, key=lambda c: (0 if c["issue"] == diagnosis.primary_issue else 1))
    for c in ordered:
        expr = c["expression"].strip()
        d_key = f"S4:{expr}"
        if expr not in existing_exprs and d_key not in tried:
            return (
                FactorItem(id=next_id, name=c["name"], expression=expr, thesis=c["thesis"], weight=1.0),
                c["hypothesis"],
                c["change_reason"],
            )
    raise EvoTransitionError("所有内置候选因子方向均已测试或纳入当前因子库，请配置 DEEPSEEK_API_KEY 生成全新探索因子")


def run_quant_gates(
    candidate: FactorItem,
    base_splits: dict[str, Any],
    cand_splits: dict[str, Any],
    corr_max: float,
    split_windows: list[Any],
) -> list[GateResult]:
    """六道纯代码量化硬门控：防未来函数、防 Test 泄露、防复杂度过拟合、Valid 增益、换手控制、Train/Valid 一致。"""
    gates: list[GateResult] = []

    # 1. 语法与零未来函数门控
    ok_ast, msg_ast, ast_stats = validate_expression(candidate.expression)
    gates.append(GateResult(
        name="syntax_causal",
        label="因果语法",
        passed=ok_ast,
        detail=msg_ast if ok_ast else f"拦截：{msg_ast}",
    ))

    # 2. 数据切分防泄露门控（严禁进化阶段出现 test 集，且 train 严格早于 valid）
    split_names = set(base_splits.keys()) | set(cand_splits.keys())
    has_no_test = "test" not in split_names and all(w.name != "test" for w in split_windows)
    order_ok = len(split_windows) >= 2 and split_windows[0].end < split_windows[1].start
    leak_ok = has_no_test and order_ok
    gates.append(GateResult(
        name="split_leakage",
        label="防测试泄露",
        passed=leak_ok,
        detail="严格仅评估 Train/Valid（train.end < valid.start），Test 集完全锁定" if leak_ok else "检测到 Test 集泄露或时间窗口重叠！",
    ))

    # 3. 复杂度与去重防过拟合门控
    node_n = ast_stats.get("node_count", 99)
    const_n = ast_stats.get("const_count", 99)
    overfit_ok = (
        ok_ast
        and node_n <= MAX_NODE_COUNT
        and const_n <= MAX_CONST_COUNT
        and corr_max < MAX_FACTOR_CORR
        and len(candidate.thesis.strip()) >= 10
    )
    gates.append(GateResult(
        name="overfit_complexity",
        label="防过拟合",
        passed=overfit_ok,
        detail=f"AST 节点 {node_n}≤{MAX_NODE_COUNT}，常数 {const_n}≤{MAX_CONST_COUNT}，因子最大相关性 {corr_max:.3f}<{MAX_FACTOR_CORR}",
    ))

    bt, bv = base_splits["train"], base_splits["valid"]
    ct, cv = cand_splits["train"], cand_splits["valid"]

    # 4. Valid 集信号或夏普提升门控
    ric_gain = cv["rank_ic"] - bv["rank_ic"]
    sharpe_gain = cv["sharpe"] - bv["sharpe"]
    sig_ok = (ric_gain >= 0.002) or (sharpe_gain >= 0.05 and ric_gain >= -0.002)
    gates.append(GateResult(
        name="signal_improvement",
        label="Valid 增益",
        passed=sig_ok,
        detail=f"Valid RankIC {bv['rank_ic']:.4f}→{cv['rank_ic']:.4f} ({ric_gain:+.4f})，夏普 {bv['sharpe']:.3f}→{cv['sharpe']:.3f} ({sharpe_gain:+.3f})",
    ))

    # 5. 换手率与费后夏普门控
    turn_ok = cv["daily_turnover_pct"] <= MAX_DAILY_TURNOVER_PCT and cv["sharpe"] >= bv["sharpe"] - 0.10
    gates.append(GateResult(
        name="turnover_cost",
        label="换手成本",
        passed=turn_ok,
        detail=f"Valid 日均换手 {cv['daily_turnover_pct']:.2f}%≤{MAX_DAILY_TURNOVER_PCT:g}%，费后夏普 {cv['sharpe']:.3f}",
    ))

    # 6. Train/Valid 泛化一致性门控（防只背训练集）
    ic_gap = ct["rank_ic"] - cv["rank_ic"]
    mdd_ok = cv["max_drawdown_pct"] <= bv["max_drawdown_pct"] + 5.0
    cons_ok = ic_gap <= MAX_TRAIN_VALID_IC_GAP and mdd_ok
    gates.append(GateResult(
        name="train_valid_consistency",
        label="泛化一致",
        passed=cons_ok,
        detail=f"Train-Valid RankIC 衰减 {ic_gap:+.4f}≤{MAX_TRAIN_VALID_IC_GAP}，Valid 回撤 {cv['max_drawdown_pct']:.2f}% (基线 {bv['max_drawdown_pct']:.2f}%)",
    ))
    return gates


class QuantLab:
    """AlphaTrace × Qlib 统一服务门面：整合切入点 2 消融回测与切入点 4 S4 AutoResearch 进化闭环。"""

    def __init__(self, deps, open_alerts: Callable[[str], int] | None = None):
        self.deps = deps
        self.open_alerts = open_alerts
        self.ledger = FactorLedger(deps.repo.db)
        self.sim = LocalAShareBackend()

    def overview(self) -> dict[str, Any]:
        self.ledger.bootstrap()
        active = self.ledger.active_asset()
        assets = self.ledger.list_assets()
        runs = self.ledger.list_runs(limit=30)
        events = self.ledger.list_events(limit=50)
        ablations = list(
            self.deps.repo.db.quant_ablation_runs.find({}, projection={"_id": 0})
            .sort("created_at", DESCENDING)
            .limit(10)
        )
        from advisor.quant.engine import QlibSubprocessBackend
        engine_mode = "qlib_subprocess" if QlibSubprocessBackend.is_available() else "local_ashare"
        return {
            "engine": engine_mode,
            "splits": [sp.model_dump(mode="json") for sp in DEFAULT_SPLITS],
            "active_asset": active.model_dump(mode="json") if active else None,
            "lineage": [
                {
                    "version": a.version,
                    "parent_version": a.parent_version,
                    "sha256": a.sha256[:10],
                    "run_id": a.run_id,
                    "change_reason": a.change_reason,
                    "created_at": a.created_at,
                    "factor_count": len(a.factors),
                    "active": active is not None and active.version == a.version,
                }
                for a in assets
            ],
            "runs": [r.model_dump(mode="json") for r in runs],
            "events": events,
            "ablations": ablations,
        }

    def export_signals(self) -> list[dict[str, Any]]:
        signals = export_agent_signals(self.deps.repo, self.open_alerts)
        return [s.model_dump(mode="json") for s in signals]

    def run_ablation(
        self,
        log: Callable[[str], None] = lambda m: None,
        factor_set: str = "alpha158",
        model_type: str = "lightgbm",
        topk: int = 30,
        n_drop: int = 3,
        signal_ema_span: int = 5,
    ) -> AblationRun:
        self.ledger.bootstrap()
        active = self.ledger.active_asset()
        return run_ablation(
            self.deps,
            open_alerts_fn=self.open_alerts,
            active_factors=active.factors if active else None,
            include_test=True,
            factor_set=factor_set,
            model_type=model_type,
            topk=topk,
            n_drop=n_drop,
            signal_ema_span=signal_ema_span,
            log=log,
        )

    def get_ablation(self, run_id: str) -> dict[str, Any] | None:
        return self.deps.repo.db.quant_ablation_runs.find_one({"run_id": run_id}, projection={"_id": 0})

    def evolve_step(
        self,
        actor: str = "owner",
        log: Callable[[str], None] = lambda m: None,
        factor_set: str = "alpha158",
        model_type: str = "lightgbm",
        topk: int = 30,
        n_drop: int = 3,
        signal_ema_span: int = 5,
    ) -> FactorEvoRun:
        """执行一轮完整的 S4 AutoResearch：仅在 Train/Valid 上诊断、提议、回测与六道门控，绝不碰 Test。"""
        self.ledger.bootstrap()
        base = self.ledger.active_asset()
        assert base is not None
        train_valid = DEFAULT_SPLITS[:2]  # 物理隔离：绝不传入 Test 集
        backend = get_backend()
        use_qlib = isinstance(backend, QlibSubprocessBackend)

        if use_qlib:
            log(f"1/4 使用 Qlib ({factor_set} + {model_type}, Top{topk}/Drop{n_drop}/EMA{signal_ema_span}) 评估基线 v{base.version}…")
            base_rep = backend.run_backtest(
                base.factors, splits=train_valid, strategy_name=f"v{base.version} 基线",
                topk=topk, n_drop=n_drop, signal_ema_span=signal_ema_span,
                factor_set=factor_set, model_type=model_type,
            )
        else:
            panel, _ = generate_demo_panel()
            log(f"1/4 评估当前基线因子库 v{base.version} 在 Train/Valid 的表现…")
            base_score, _, _ = self.sim.compute_composite_score(panel, base.factors, valid_window=train_valid[1])
            base_rep = self.sim.run_backtest(panel, base_score, splits=train_valid, strategy_name=f"v{base.version} 基线")
        diag = diagnose_valid(base_rep)

        log(f"2/4 诊断结论 [{diag.primary_issue}] → 生成新 Alpha 因子与经济学假设…")
        cand_factor, hypothesis, change_reason = _propose_candidate(self.deps, self.ledger, diag, base.factors)
        cand_factors = [*base.factors, cand_factor]

        log(f"3/4 在 Train/Valid 上评测候选因子 {cand_factor.id} ({cand_factor.name})…")
        if use_qlib:
            cand_rep = backend.run_backtest(
                cand_factors, splits=train_valid, strategy_name="候选因子库",
                topk=topk, n_drop=n_drop, signal_ema_span=signal_ema_span,
                factor_set=factor_set, model_type=model_type,
            )
            corr_max = float(
                (cand_rep.factor_stats[0].get("max_corr_with_existing", 0.0)) if cand_rep.factor_stats else 0.0
            )
        else:
            cand_score, _, corr_max = self.sim.compute_composite_score(panel, cand_factors, valid_window=train_valid[1])
            cand_rep = self.sim.run_backtest(panel, cand_score, splits=train_valid, strategy_name="候选因子库")

        base_eval = {k: v.model_dump(mode="json") for k, v in base_rep.splits.items()}
        cand_eval = {k: v.model_dump(mode="json") for k, v in cand_rep.splits.items()}

        log("4/4 运行六道纯代码量化硬门控…")
        gates = run_quant_gates(cand_factor, base_eval, cand_eval, corr_max, train_valid)
        failed = [g for g in gates if not g.passed]
        status = "rejected" if failed else "review"
        reject_reason = "；".join(f"{g.label}：{g.detail}" for g in failed) if failed else None

        run = FactorEvoRun(
            run_id="qrun_" + uuid.uuid4().hex[:8],
            base_version=base.version,
            candidate_factor=cand_factor,
            factors_snapshot=cand_factors,
            diagnosis=diag,
            hypothesis=hypothesis,
            change_reason=change_reason,
            direction=f"S4:{cand_factor.expression.strip()}",
            status=status,
            eval_splits={"base": base_eval, "cand": cand_eval, "corr_max": corr_max},
            gates=gates,
            reject_reason=reject_reason,
            created_at=_now(),
            updated_at=_now(),
        )
        self.ledger.insert_run(run)
        self.ledger.event(
            "evolve",
            actor,
            run_id=run.run_id,
            to_status=status,
            detail=f"{cand_factor.id} {cand_factor.name} → {'通过六道门控待审批' if not failed else '未通过门控：' + (reject_reason or '')}",
        )
        return run

    def approve(self, run_id: str, actor: str = "owner", note: str = "") -> FactorEvoRun:
        run = self.ledger.get_run(run_id)
        if not run:
            raise EvoTransitionError(f"进化记录 {run_id} 不存在")
        if run.status != "review":
            raise EvoTransitionError(f"{run_id} 当前状态为 {run.status}，仅 review 可审批")
        run.approvals.append({"by": actor, "note": note, "at": _now().isoformat()})
        run.status = "approved"
        self.ledger.save_run(run)
        self.ledger.event("approve", actor, run_id=run_id, detail=f"批准候选 {run.candidate_factor.id}：{note or '通过'}")
        return run

    def reject(self, run_id: str, actor: str = "owner", reason: str = "") -> FactorEvoRun:
        run = self.ledger.get_run(run_id)
        if not run:
            raise EvoTransitionError(f"进化记录 {run_id} 不存在")
        if run.status not in ("draft", "review", "approved"):
            raise EvoTransitionError(f"{run_id} 当前状态为 {run.status}，不可拒绝")
        run.status = "rejected"
        run.reject_reason = reason or "人工拒绝"
        self.ledger.save_run(run)
        self.ledger.event("reject", actor, run_id=run_id, detail=f"人工拒绝：{run.reject_reason}")
        return run

    def release(self, run_id: str, actor: str = "owner") -> FactorEvoRun:
        run = self.ledger.get_run(run_id)
        if not run:
            raise EvoTransitionError(f"进化记录 {run_id} 不存在")
        if run.status != "approved":
            raise EvoTransitionError(f"{run_id} 当前状态为 {run.status}，须先人工批准")
        active_v = self.ledger.active_version()
        if active_v != run.base_version:
            raise EvoTransitionError(f"当前在用版本已从 v{run.base_version} 变为 v{active_v}，请基于最新版重新评测")
        asset = self.ledger.append_asset(
            run.factors_snapshot,
            run.change_reason,
            actor,
            run.base_version,
            run.run_id,
        )
        for prev in self.ledger.list_runs(limit=100):
            if prev.status == "released":
                prev.status = "archived"
                self.ledger.save_run(prev)
                self.ledger.event("archive", "system", run_id=prev.run_id, detail=f"被 {run.run_id} 发布的 v{asset.version} 取代")
        run.released_version = asset.version
        run.status = "released"
        self.ledger.save_run(run)
        self.ledger.event(
            "release",
            actor,
            run_id=run.run_id,
            active_version=asset.version,
            detail=f"发布因子库 v{asset.version}（新增 {run.candidate_factor.id}，sha256 {asset.sha256[:10]}）",
        )
        return run

    def rollback(self, actor: str = "owner", reason: str = "") -> dict[str, int]:
        current = self.ledger.active_asset()
        if not current or current.parent_version is None:
            raise EvoTransitionError("当前已是 v1 基线因子库，无法继续回滚")
        if len(reason.strip()) < 10:
            raise EvoTransitionError("回滚理由不少于 10 个字")
        self.ledger.event(
            "rollback",
            actor,
            active_version=current.parent_version,
            detail=f"因子库 v{current.version} → v{current.parent_version}：{reason}",
        )
        if current.run_id and (run := self.ledger.get_run(current.run_id)):
            run.status = "rolled_back"
            run.reject_reason = f"发布后回滚：{reason}"
            self.ledger.save_run(run)
        return {"from": current.version, "to": current.parent_version}

    def evaluate_locked_test(self, run_id: str, actor: str = "owner") -> FactorEvoRun:
        """在进化完全定型后，只读评估一次锁定的 2025–2026 严格样本外 Test 区间并记录结果。"""
        run = self.ledger.get_run(run_id)
        if not run:
            raise EvoTransitionError(f"进化记录 {run_id} 不存在")
        base = self.ledger.get_asset(run.base_version)
        assert base is not None
        test_only = [DEFAULT_SPLITS[2]]
        backend = get_backend()
        if isinstance(backend, QlibSubprocessBackend):
            b_test = backend.run_backtest(base.factors, splits=test_only, strategy_name=f"v{base.version}").splits["test"]
            c_test = backend.run_backtest(run.factors_snapshot, splits=test_only, strategy_name="进化版").splits["test"]
        else:
            panel, _ = generate_demo_panel()
            base_score, _, _ = self.sim.compute_composite_score(panel, base.factors, valid_window=DEFAULT_SPLITS[1])
            cand_score, _, _ = self.sim.compute_composite_score(panel, run.factors_snapshot, valid_window=DEFAULT_SPLITS[1])
            b_test = self.sim.run_backtest(panel, base_score, splits=test_only, strategy_name=f"v{base.version}").splits["test"]
            c_test = self.sim.run_backtest(panel, cand_score, splits=test_only, strategy_name="进化版").splits["test"]
        run.locked_test = {
            "evaluated_at": _now().isoformat(),
            "evaluated_by": actor,
            "base": b_test.model_dump(mode="json"),
            "cand": c_test.model_dump(mode="json"),
        }
        self.ledger.save_run(run)
        self.ledger.event(
            "locked_test",
            actor,
            run_id=run_id,
            detail=f"解锁 OOS Test 终端评估：RankIC {b_test.rank_ic:.4f}→{c_test.rank_ic:.4f}，夏普 {b_test.sharpe:.3f}→{c_test.sharpe:.3f}",
        )
        return run
