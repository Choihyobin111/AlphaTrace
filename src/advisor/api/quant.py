"""AlphaTrace × Qlib 量化融合 API：信号导出、消融实验对比、S4 AutoResearch 因子自进化与锁定 OOS 终测。"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from advisor.api.common import OWNER, Jobs, Svc, conflict_on
from advisor.quant import EvoTransitionError, SplitWindow, validate_splits
from advisor.rsi.ledger import LedgerError

router = APIRouter(prefix="/api/quant")


class AblationIn(BaseModel):
    factor_set: str = Field(default="alpha158")
    model_type: str = Field(default="lightgbm")
    topk: int = Field(default=30, ge=5, le=100)
    n_drop: int = Field(default=3, ge=1, le=20)
    signal_ema_span: int = Field(default=5, ge=1, le=30)
    splits: list[SplitWindow] | None = None


class EvolveIn(BaseModel):
    rounds: int = Field(default=1, ge=1, le=5)
    factor_set: str = Field(default="alpha158")
    model_type: str = Field(default="lightgbm")
    topk: int = Field(default=30, ge=5, le=100)
    n_drop: int = Field(default=3, ge=1, le=20)
    signal_ema_span: int = Field(default=5, ge=1, le=30)
    splits: list[SplitWindow] | None = None


class ApproveIn(BaseModel):
    note: str = ""


class RejectIn(BaseModel):
    reason: str = ""


class RollbackIn(BaseModel):
    reason: str


@router.get("/overview")
def overview(svc: Svc):
    return svc.quant.overview()


@router.post("/signals/export")
def export_signals(svc: Svc):
    sigs = svc.quant.export_signals()
    return {"count": len(sigs), "veto_count": sum(1 for s in sigs if s["risk_veto"]), "signals": sigs}


@router.post("/ablation")
def start_ablation(svc: Svc, jobs: Jobs, body: AblationIn | None = None):
    cfg = body or AblationIn()
    try:
        checked_splits = validate_splits(cfg.splits)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return jobs.start(
        svc,
        "quant_ablation",
        lambda log: svc.quant.run_ablation(
            log=log,
            factor_set=cfg.factor_set,
            model_type=cfg.model_type,
            topk=cfg.topk,
            n_drop=cfg.n_drop,
            signal_ema_span=cfg.signal_ema_span,
            splits=checked_splits,
        ),
        key="quant:ablation",
    )


@router.get("/ablation/{run_id}")
def get_ablation(run_id: str, svc: Svc):
    doc = svc.quant.get_ablation(run_id)
    if not doc:
        raise HTTPException(404, "消融实验记录不存在")
    return doc


@router.post("/autoresearch/step")
def start_evolve(body: EvolveIn, svc: Svc, jobs: Jobs):
    try:
        checked_splits = validate_splits(body.splits)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    def _run(log):
        last = None
        for i in range(body.rounds):
            log(f"=== AutoResearch 因子自进化 第 {i + 1}/{body.rounds} 轮 ({body.factor_set} + {body.model_type}) ===")
            last = svc.quant.evolve_step(
                OWNER,
                log=log,
                factor_set=body.factor_set,
                model_type=body.model_type,
                topk=body.topk,
                n_drop=body.n_drop,
                signal_ema_span=body.signal_ema_span,
                splits=checked_splits,
            )
        return last

    return jobs.start(svc, "quant_evolve", _run, key="quant:evolve")


@router.post("/autoresearch/{run_id}/approve")
def approve(run_id: str, body: ApproveIn, svc: Svc):
    with conflict_on(EvoTransitionError):
        return svc.quant.approve(run_id, OWNER, body.note).model_dump(mode="json")


@router.post("/autoresearch/{run_id}/reject")
def reject(run_id: str, body: RejectIn, svc: Svc):
    with conflict_on(EvoTransitionError):
        return svc.quant.reject(run_id, OWNER, body.reason).model_dump(mode="json")


@router.post("/autoresearch/{run_id}/release")
def release(run_id: str, svc: Svc):
    with conflict_on(EvoTransitionError, LedgerError):
        return svc.quant.release(run_id, OWNER).model_dump(mode="json")


@router.post("/autoresearch/{run_id}/locked-test")
def locked_test(run_id: str, svc: Svc):
    with conflict_on(EvoTransitionError):
        return svc.quant.evaluate_locked_test(run_id, OWNER).model_dump(mode="json")


@router.post("/autoresearch/rollback")
def rollback(body: RollbackIn, svc: Svc):
    with conflict_on(EvoTransitionError, LedgerError):
        return svc.quant.rollback(OWNER, body.reason)
