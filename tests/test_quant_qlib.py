"""Qlib 融合实验室单元测试与端到端验证：AST 防未来函数、切入点 2 消融实验、切入点 4 S4 AutoResearch 与 API。"""
from datetime import date, datetime, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from advisor.api.app import create_app
from advisor.quant import (
    DEFAULT_SPLITS,
    FactorItem,
    FactorLedger,
    QuantLab,
    eval_expression,
    export_agent_signals,
    generate_demo_panel,
    run_ablation,
    validate_expression,
    write_signals_csv,
)
from advisor.quant.autoresearch import run_quant_gates
from advisor.services import Services


def _seed_dossier(repo, key: str, as_of_str: str, disputed: int = 0, high_unresolved: bool = False):
    claims = [
        {"id": "c1", "text": "营业收入稳定增长", "kind": "fact", "evidence_ids": ["ev1"], "status": "verified"},
        {"id": "c2", "text": "经营现金流净额匹配", "kind": "fact", "evidence_ids": ["ev1"], "status": "verified"},
    ]
    for i in range(disputed):
        claims.append({"id": f"d{i}", "text": f"存疑项 {i}", "kind": "fact", "evidence_ids": ["ev1"], "status": "disputed"})
    delib = None
    if high_unresolved:
        delib = {
            "challenges": [{"id": "ch1", "target_expert": "fundamental", "kind": "counter_evidence", "text": "存货减值不足"}],
            "rulings": [{"challenge_id": "ch1", "verdict": "unresolved", "severity": "high", "reason": "关键口径尚待核实"}],
            "needs_human_review": True,
        }
    repo.db.dossiers.insert_one({
        "key": key,
        "version": 1,
        "ticker": key,
        "name": f"公司{key}",
        "as_of": as_of_str,
        "status": "committed" if disputed == 0 and not high_unresolved else "partial",
        "claims": claims,
        "evidence_ids": ["ev1", "ev2"],
        "deliberation": delib,
        "created_at": datetime.now(timezone.utc),
    })


def test_expression_ast_safety_and_causality():
    ok, _, stats = validate_expression("(Ref($close, 1) / Ref($close, 20) - 1) / (Std($close, 20) + 0.01)")
    assert ok and stats["max_window"] == 20 and stats["node_count"] > 5

    ok_corr, _, _ = validate_expression("Corr($close, $volume, 20)")
    assert ok_corr

    # 严格拦截负滞后未来函数与任意代码注入
    for bad in [
        "Ref($close, -1) / $close - 1",
        "Mean($close, 0)",
        "__import__('os').system('ls')",
        "Rank($unknown_col)",
        "",
    ]:
        ok_bad, _, _ = validate_expression(bad)
        assert not ok_bad

    # 验证因果性：修改未来行情不影响过去任意时点的表达式求值结果
    panel, _ = generate_demo_panel(seed=7, n_stocks=6)
    s_full = eval_expression("Mean($close, 10) / Mean($close, 30) - 1", panel)
    cutoff = sorted(panel.index.get_level_values("date").unique())[200]
    panel_cut = panel[panel.index.get_level_values("date") <= cutoff]
    s_cut = eval_expression("Mean($close, 10) / Mean($close, 30) - 1", panel_cut)
    diff = (s_full.loc[s_cut.index] - s_cut).dropna().abs().max()
    assert diff < 1e-12


def test_signal_export_and_csv(repo, tmp_path: Path):
    _seed_dossier(repo, "600519", "2025-05-01", disputed=0, high_unresolved=False)
    _seed_dossier(repo, "002714", "2025-05-02", disputed=2, high_unresolved=True)
    # 评测命名空间应被自动隔离忽略
    _seed_dossier(repo, "eval:600519", "2025-05-03", disputed=3, high_unresolved=True)

    sigs = export_agent_signals(repo)
    assert len(sigs) == 2
    by_tk = {s.ticker: s for s in sigs}
    assert by_tk["600519"].risk_veto is False and by_tk["600519"].weight_multiplier == 1.0
    assert by_tk["002714"].risk_veto is True and by_tk["002714"].weight_multiplier == 0.0
    assert len(by_tk["002714"].debate_excerpt) == 1

    csv_path = write_signals_csv(sigs, tmp_path / "signals.csv")
    text = csv_path.read_text(encoding="utf-8")
    assert "SH600519" in text and "SZ002714" in text


def test_ablation_outputs_full_metrics_and_reduces_trap_risk(deps, service, tmp_path: Path):
    deps.repo  # ensure ready
    from advisor.settings import get_settings
    orig_reports = get_settings().reports_dir
    get_settings().reports_dir = tmp_path
    try:
        run = run_ablation(deps)
    finally:
        get_settings().reports_dir = orig_reports

    assert run.engine == "local_ashare"
    assert run.veto_count >= 4
    assert "baseline_quant" in run.strategies and "alphatrace_veto" in run.strategies
    for key in ("train", "valid", "test"):
        m_base = run.strategies["baseline_quant"].splits[key]
        m_veto = run.strategies["alphatrace_veto"].splits[key]
        assert m_base.trading_days > 100
        assert len(m_veto.nav_curve) >= 20
        assert m_veto.daily_turnover_pct >= 0
    assert run.report_path and Path(run.report_path).exists()
    assert len(run.case_logs) >= 1
    assert run.comparison_detail and len(run.comparison_detail["dimension_diffs"]) == 4
    assert len(run.comparison_detail["split_deltas"]) == 3
    assert len(run.splits_used) == 3


def test_s4_autoresearch_lifecycle_and_strict_gates(deps, service):
    lab = QuantLab(deps)
    assert lab.ledger.bootstrap() is True
    assert lab.ledger.bootstrap() is False
    assert lab.ledger.active_version() == 1

    # 进化运行绝不能接触 test 集
    evo = lab.evolve_step("owner")
    assert "test" not in evo.eval_splits["base"]
    assert "test" not in evo.eval_splits["cand"]
    assert evo.status == "review"
    assert all(g.passed for g in evo.gates)

    # 门控拦截测试：含未来函数或测试集泄露应被严格驳回
    bad_factor = FactorItem(
        id="F-BAD",
        name="未来泄露",
        expression="Ref($close, -1) / $close - 1",
        thesis="偷看明日收盘价以测试语法安全拦截",
    )
    bad_gates = run_quant_gates(
        bad_factor,
        evo.eval_splits["base"] | {"test": evo.eval_splits["base"]["valid"]},
        evo.eval_splits["cand"],
        corr_max=0.92,
        split_windows=DEFAULT_SPLITS[:2],
    )
    by_name = {g.name: g for g in bad_gates}
    assert by_name["syntax_causal"].passed is False
    assert by_name["split_leakage"].passed is False
    assert by_name["overfit_complexity"].passed is False

    # 人工批准 -> 发布 -> 解锁只读评估 OOS Test -> 回滚
    approved = lab.approve(evo.run_id, "owner", "Valid 集夏普提升且通过六道硬门控")
    assert approved.status == "approved"
    released = lab.release(evo.run_id, "owner")
    assert released.status == "released" and released.released_version == 2
    assert lab.ledger.active_version() == 2

    tested = lab.evaluate_locked_test(evo.run_id, "owner")
    assert tested.locked_test is not None
    assert "rank_ic" in tested.locked_test["cand"]

    rb = lab.rollback("owner", "回滚测试：验证因子库可一键退回至基线 v1 版本")
    assert rb == {"from": 2, "to": 1}
    assert lab.ledger.active_version() == 1


def test_quant_api_routes(deps, service):
    with TestClient(create_app(deps=deps, checkpointer=None)) as client:
        ov = client.get("/api/quant/overview")
        assert ov.status_code == 200
        assert ov.json()["active_asset"]["version"] == 1

        exp = client.post("/api/quant/signals/export")
        assert exp.status_code == 200 and "count" in exp.json()

        # 同步注入 Services 完成 S4 接口全流转
        svc: Services = client.app.state.services
        run = svc.quant.evolve_step("owner")
        assert run.status == "review"

        r_app = client.post(f"/api/quant/autoresearch/{run.run_id}/approve", json={"note": "API 批准"})
        assert r_app.status_code == 200 and r_app.json()["status"] == "approved"

        r_rel = client.post(f"/api/quant/autoresearch/{run.run_id}/release")
        assert r_rel.status_code == 200 and r_rel.json()["released_version"] == 2

        r_test = client.post(f"/api/quant/autoresearch/{run.run_id}/locked-test")
        assert r_test.status_code == 200 and r_test.json()["locked_test"] is not None

        # 回滚理由太短应返回 409
        r_bad_rb = client.post("/api/quant/autoresearch/rollback", json={"reason": "太短"})
        assert r_bad_rb.status_code == 409

        r_rb = client.post("/api/quant/autoresearch/rollback", json={"reason": "验证 API 回滚逻辑恢复到 v1 基线"})
        assert r_rb.status_code == 200 and r_rb.json() == {"from": 2, "to": 1}

        # 验证可变切分窗口校验与每次进化动态生成 mining_trace
        assert run.mining_trace and "step1_diagnosis" in run.mining_trace and "step6_gate_verdict" in run.mining_trace
        bad_splits = [
            {"name": "train", "start": "2022-01-01", "end": "2024-03-01"},
            {"name": "valid", "start": "2024-02-01", "end": "2024-12-31"},
            {"name": "test", "start": "2025-01-01", "end": "2026-06-30"},
        ]
        r_leak = client.post("/api/quant/ablation", json={"splits": bad_splits})
        assert r_leak.status_code == 400

        from advisor.quant import SplitWindow
        custom_splits = [
            SplitWindow(name="train", start=date(2022, 1, 1), end=date(2023, 6, 30)),
            SplitWindow(name="valid", start=date(2023, 7, 1), end=date(2024, 6, 30)),
            SplitWindow(name="test", start=date(2024, 7, 1), end=date(2025, 12, 31)),
        ]
        custom_evo = svc.quant.evolve_step("owner", splits=custom_splits)
        assert custom_evo.eval_splits["cand"]["valid"]["start"] == "2023-07-01"
        assert "test" not in custom_evo.eval_splits["cand"]
        custom_tested = svc.quant.evaluate_locked_test(custom_evo.run_id, "owner")
        assert custom_tested.locked_test["cand"]["start"] == "2024-07-01"
