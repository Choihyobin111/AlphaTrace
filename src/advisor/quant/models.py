"""Qlib 融合量化契约：因子资产、风控信号、消融报告与 S4 AutoResearch 进化记录。"""
from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from advisor.rsi.models import GateResult

EvoStatus = Literal["draft", "review", "approved", "released", "archived", "rejected", "rolled_back"]
IssueKind = Literal["ic_decay", "high_turnover", "high_vol_drawdown", "low_signal"]


class SplitWindow(BaseModel):
    """严格时序切分窗口，用于隔离 Train / Valid 与锁定样本外 Test。"""
    name: Literal["train", "valid", "test"]
    start: date
    end: date


class FactorItem(BaseModel):
    """单个 Qlib 表达式 Alpha 因子及对应的经济学原理解释。"""
    id: str
    name: str = Field(min_length=2, max_length=60)
    expression: str = Field(min_length=3, max_length=300)
    thesis: str = Field(min_length=10, max_length=400)
    weight: float = 1.0
    rev: int = 1


class FactorAsset(BaseModel):
    """不可变因子库版本资产（与 RSI Ledger 同构，只追加不覆盖）。"""
    version: int
    parent_version: int | None = None
    factors: list[FactorItem] = Field(min_length=1)
    sha256: str
    change_reason: str = Field(min_length=10)
    run_id: str | None = None
    created_by: str
    created_at: datetime


class AgentRiskSignal(BaseModel):
    """AlphaTrace 按严格时点导出的股票风险掩码与红蓝对抗推理摘要。"""
    date: date
    ticker: str
    instrument: str
    dossier_version: int
    status: str
    verified_claims: int
    disputed_claims: int
    open_alerts: int
    high_severity_unresolved: int
    risk_veto: bool
    weight_multiplier: float
    rationale: str
    evidence_ids: list[str] = Field(default_factory=list)
    debate_excerpt: list[dict[str, Any]] = Field(default_factory=list)


class SplitMetrics(BaseModel):
    """单个切分窗口的算法指标（IC/RankIC/ICIR）与实盘约束指标（收益/夏普/回撤/换手）。"""
    split: str
    start: str
    end: str
    trading_days: int
    ic: float = 0.0
    rank_ic: float = 0.0
    icir: float = 0.0
    annual_return_pct: float = 0.0
    excess_return_pct: float = 0.0
    sharpe: float = 0.0
    max_drawdown_pct: float = 0.0
    calmar: float = 0.0
    daily_turnover_pct: float = 0.0
    annual_turnover: float = 0.0
    nav_curve: list[dict[str, Any]] = Field(default_factory=list)
    veto_count: int = 0


class BacktestReport(BaseModel):
    """单套策略在 Train / Valid / (Test) 上的完整回测评估报告。"""
    engine: Literal["qlib_subprocess", "local_ashare"]
    strategy_name: str
    splits: dict[str, SplitMetrics]
    factor_stats: list[dict[str, Any]] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class AblationRun(BaseModel):
    """消融实验运行记录：对比纯量化基线 vs AlphaTrace 红蓝对抗过滤 vs 进化因子，并生成单次运行专属策略差异报告。"""
    run_id: str
    engine: str
    created_at: datetime
    signal_count: int
    veto_count: int
    strategies: dict[str, BacktestReport]
    summary_table: list[dict[str, Any]] = Field(default_factory=list)
    economics_narrative: str = ""
    case_logs: list[dict[str, Any]] = Field(default_factory=list)
    splits_used: list[dict[str, Any]] = Field(default_factory=list)
    comparison_detail: dict[str, Any] = Field(default_factory=dict)
    report_path: str | None = None


class FactorDiagnosis(BaseModel):
    """Valid 集诊断结论，驱动 AutoResearch 下一轮有针对性的因子假设生成。"""
    primary_issue: IssueKind
    summary: str
    valid_rank_ic: float
    valid_sharpe: float
    valid_turnover_pct: float
    valid_mdd_pct: float
    regime_detail: dict[str, Any] = Field(default_factory=dict)


class FactorEvoRun(BaseModel):
    """S4 AutoResearch 单轮受控进化记录（严禁在进化与门控阶段接触 Test 集）。"""
    run_id: str
    base_version: int
    candidate_factor: FactorItem
    factors_snapshot: list[FactorItem]
    diagnosis: FactorDiagnosis
    hypothesis: str = Field(min_length=6)
    change_reason: str = Field(min_length=10)
    direction: str
    status: EvoStatus = "draft"
    eval_splits: dict[str, Any] = Field(default_factory=dict)
    gates: list[GateResult] = Field(default_factory=list)
    approvals: list[dict[str, Any]] = Field(default_factory=list)
    released_version: int | None = None
    reject_reason: str | None = None
    locked_test: dict[str, Any] | None = None
    splits_used: list[dict[str, Any]] = Field(default_factory=list)
    mining_trace: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime
