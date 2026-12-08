"""AlphaTrace × Qlib 融合量化实验室：切入点 2（信号接入回测与消融）+ 切入点 4（S4 AutoResearch 因子自进化）。"""
from advisor.quant.ablation import BASELINE_FACTORS, run_ablation
from advisor.quant.autoresearch import EvoTransitionError, FactorLedger, QuantLab
from advisor.quant.engine import DEFAULT_SPLITS, LocalAShareBackend, QlibSubprocessBackend, generate_demo_panel, get_backend, validate_splits
from advisor.quant.expressions import eval_expression, validate_expression
from advisor.quant.models import (
    AblationRun,
    AgentRiskSignal,
    BacktestReport,
    FactorAsset,
    FactorDiagnosis,
    FactorEvoRun,
    FactorItem,
    SplitMetrics,
    SplitWindow,
)
from advisor.quant.signals import build_demo_agent_signals, export_agent_signals, write_signals_csv

__all__ = [
    "BASELINE_FACTORS",
    "DEFAULT_SPLITS",
    "AblationRun",
    "AgentRiskSignal",
    "BacktestReport",
    "EvoTransitionError",
    "FactorAsset",
    "FactorDiagnosis",
    "FactorEvoRun",
    "FactorItem",
    "FactorLedger",
    "LocalAShareBackend",
    "QlibSubprocessBackend",
    "QuantLab",
    "SplitMetrics",
    "SplitWindow",
    "build_demo_agent_signals",
    "eval_expression",
    "export_agent_signals",
    "generate_demo_panel",
    "get_backend",
    "run_ablation",
    "validate_expression",
    "validate_splits",
    "write_signals_csv",
]
