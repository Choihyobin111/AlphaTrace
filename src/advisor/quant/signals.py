"""切入点 2 信号桥接：把 AlphaTrace 档案与红蓝对抗裁决按严格 PIT 时点导出为 Qlib 风控掩码与案例日志。"""
import csv
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from advisor.quant.models import AgentRiskSignal
from advisor.skills.data.ashare import exchange_prefix


def _parse_date(val: Any) -> date | None:
    if isinstance(val, date):
        return val
    if not val:
        return None
    try:
        return date.fromisoformat(str(val)[:10])
    except ValueError:
        return None


def _extract_debate_excerpt(delib: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not delib:
        return []
    rulings = {r.get("challenge_id"): r for r in delib.get("rulings", []) if isinstance(r, dict)}
    out: list[dict[str, Any]] = []
    for ch in delib.get("challenges", [])[:3]:
        if not isinstance(ch, dict):
            continue
        r = rulings.get(ch.get("id"), {})
        out.append({
            "challenge_id": ch.get("id", ""),
            "target_expert": ch.get("target_expert", ""),
            "kind": ch.get("kind", ""),
            "challenge": str(ch.get("text", ""))[:180],
            "verdict": r.get("verdict", "unresolved"),
            "severity": r.get("severity", "mid"),
            "chair_reason": str(r.get("reason", ""))[:180],
        })
    return out


def export_agent_signals(repo, open_alerts_fn: Callable[[str], int] | None = None) -> list[AgentRiskSignal]:
    """扫描 Mongo 非评测命名空间 dossiers，提取严格按 (ticker, as_of) 生效的风控信号。"""
    latest_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    cur = repo.db.dossiers.find({"key": {"$not": {"$regex": ":"}}}, projection={"_id": 0, "report_md": 0})
    for doc in cur:
        ticker = str(doc.get("ticker") or doc.get("key") or "")
        as_of_str = str(doc.get("as_of") or "")[:10]
        if not ticker or not as_of_str:
            continue
        k = (ticker, as_of_str)
        prev = latest_by_key.get(k)
        if prev is None or int(doc.get("version", 0)) > int(prev.get("version", 0)):
            latest_by_key[k] = doc

    signals: list[AgentRiskSignal] = []
    for (_, as_of_str), doc in sorted(latest_by_key.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        d = _parse_date(as_of_str)
        if d is None:
            continue
        ticker = str(doc.get("ticker") or doc.get("key"))
        claims = doc.get("claims", [])
        verified = sum(1 for c in claims if c.get("status") == "verified")
        disputed = sum(1 for c in claims if c.get("status") == "disputed")
        alerts = int(open_alerts_fn(ticker)) if open_alerts_fn else 0
        delib = doc.get("deliberation") or {}
        rulings = delib.get("rulings", []) if isinstance(delib, dict) else []
        high_unresolved = sum(
            1 for r in rulings if isinstance(r, dict) and r.get("verdict") == "unresolved" and r.get("severity") == "high"
        )
        if isinstance(delib, dict) and delib.get("needs_human_review") and high_unresolved == 0:
            high_unresolved = 1
        status = str(doc.get("status") or "partial")

        veto = False
        mult = 1.0
        reasons: list[str] = []
        if high_unresolved > 0:
            veto, mult = True, 0.0
            reasons.append(f"红蓝对抗存在 {high_unresolved} 项高危未决争议")
        if disputed >= 2:
            veto, mult = True, 0.0
            reasons.append(f"Verifier 抓出 {disputed} 项存疑数值/证据")
        if alerts >= 2:
            veto, mult = True, 0.0
            reasons.append(f"盯盘系统存在 {alerts} 条未消除负面告警")
        if status == "partial" and verified < 2 and not veto:
            veto, mult = True, 0.0
            reasons.append("档案仅部分成立且已核验事实不足 2 条")

        if not veto and (disputed == 1 or alerts == 1 or status == "partial"):
            mult = 0.5
            reasons.append(f"谨慎降权（存疑={disputed}, 告警={alerts}, 状态={status}）")
        if not reasons:
            reasons.append(f"核验通过（已核验 {verified} 条，无高危红灯）")

        signals.append(AgentRiskSignal(
            date=d,
            ticker=ticker,
            instrument=exchange_prefix(ticker) + ticker,
            dossier_version=int(doc.get("version", 1)),
            status=status,
            verified_claims=verified,
            disputed_claims=disputed,
            open_alerts=alerts,
            high_severity_unresolved=high_unresolved,
            risk_veto=veto,
            weight_multiplier=mult,
            rationale="；".join(reasons),
            evidence_ids=list(doc.get("evidence_ids", []))[:8],
            debate_excerpt=_extract_debate_excerpt(delib if isinstance(delib, dict) else None),
        ))
    return signals


def build_demo_agent_signals(panel: pd.DataFrame, trap_events: list[dict[str, Any]]) -> list[AgentRiskSignal]:
    """为内置演示数据集生成严格 PIT 触发的基本面陷阱排雷信号与正常通过信号。"""
    signals: list[AgentRiskSignal] = []
    seen: set[tuple[str, date]] = set()
    for ev in trap_events:
        inst = str(ev["instrument"])
        ticker = inst[2:]
        sig_day = ev["announce_date"]
        if (inst, sig_day) in seen:
            continue
        seen.add((inst, sig_day))
        signals.append(AgentRiskSignal(
            date=sig_day,
            ticker=ticker,
            instrument=inst,
            dossier_version=1,
            status="partial",
            verified_claims=2,
            disputed_claims=2,
            open_alerts=1,
            high_severity_unresolved=1,
            risk_veto=True,
            weight_multiplier=0.0,
            rationale=ev["rationale"],
            evidence_ids=["ev_filing_pit", "ev_ann_pit"],
            debate_excerpt=[{
                "challenge_id": f"ch_{ticker}_{sig_day.isoformat()}",
                "target_expert": "fundamental",
                "kind": "counter_evidence",
                "challenge": ev["challenge"],
                "verdict": "upheld",
                "severity": "high",
                "chair_reason": ev["chair_reason"],
            }],
        ))
    # 给非陷阱标的补充初始健康档案信号，证明风控掩码并非“一刀切禁买”
    dates = sorted({pd.Timestamp(d).date() for d in panel.index.get_level_values("date")})
    first_day = dates[30] if len(dates) > 30 else dates[0]
    trap_insts = {str(e["instrument"]) for e in trap_events}
    for inst in sorted(set(panel.index.get_level_values("instrument"))):
        if inst in trap_insts:
            continue
        signals.append(AgentRiskSignal(
            date=first_day + timedelta(days=1),
            ticker=inst[2:],
            instrument=inst,
            dossier_version=1,
            status="committed",
            verified_claims=4,
            disputed_claims=0,
            open_alerts=0,
            high_severity_unresolved=0,
            risk_veto=False,
            weight_multiplier=1.0,
            rationale="三大报表勾稽与现金流含金量核验通过，无高危红灯",
            evidence_ids=["ev_filing_ok"],
            debate_excerpt=[],
        ))
    signals.sort(key=lambda s: (s.date, s.instrument))
    return signals


def write_signals_csv(signals: list[AgentRiskSignal], path: Path) -> Path:
    """写出标准化信号 CSV 供独立 Qlib 子进程策略 AlphaTraceVetoStrategy 直接读取。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["date", "instrument", "ticker", "dossier_version", "status", "risk_veto",
              "weight_multiplier", "disputed_claims", "open_alerts", "rationale"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for s in signals:
            writer.writerow({
                "date": s.date.isoformat(),
                "instrument": s.instrument,
                "ticker": s.ticker,
                "dossier_version": s.dossier_version,
                "status": s.status,
                "risk_veto": "1" if s.risk_veto else "0",
                "weight_multiplier": s.weight_multiplier,
                "disputed_claims": s.disputed_claims,
                "open_alerts": s.open_alerts,
                "rationale": s.rationale,
            })
    return path
