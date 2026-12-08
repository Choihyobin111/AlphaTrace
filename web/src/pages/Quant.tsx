import { useCallback, useEffect, useState } from "react";
import { api, waitJob } from "../api";
import { GateDots, GateGrid, RunStatus } from "../components/Rsi";
import { PageHead, useAskContext } from "../components/Shell";
import { fmtTime } from "../format";
import type { AblationRun, FactorEvoRun, QuantOverview, RsiJob, SplitMetrics } from "../types";

const QUANT_GATE_ORDER: [string, string, string][] = [
  ["syntax_causal", "因果语法", "AST 审计 Qlib 表达式，严禁未来函数 Ref(x,-k)"],
  ["split_leakage", "防测试泄露", "进化与门控仅用 Train/Valid，Test 严格锁定"],
  ["overfit_complexity", "防过拟合", "限制 AST 节点数/常数个与已有因子最大相关性"],
  ["signal_improvement", "Valid 增益", "Valid 集 RankIC 或夏普显著提升"],
  ["turnover_cost", "换手成本", "控制日均换手率与费后净值表现"],
  ["train_valid_consistency", "泛化一致", "Train 与 Valid 衰减不得突破阈值"],
];

function NavCompareSvg({ strategies }: { strategies: AblationRun["strategies"] }) {
  const keys = (["baseline_quant", "alphatrace_veto", "evolved_quantamental"] as const).filter((k) => strategies[k]);
  if (!keys.length) return null;
  const pickCurve = (k: string): SplitMetrics["nav_curve"] => {
    const sp = strategies[k].splits.test ?? strategies[k].splits.valid;
    return sp?.nav_curve ?? [];
  };
  const curves = keys.map((k) => ({ key: k, name: strategies[k].strategy_name, pts: pickCurve(k) })).filter((c) => c.pts.length >= 2);
  if (!curves.length) return null;

  const allVals = curves.flatMap((c) => c.pts.map((p) => p.nav));
  const minY = Math.min(...allVals, 0.95);
  const maxY = Math.max(...allVals, 1.05);
  const spanY = Math.max(maxY - minY, 0.05);
  const W = 680;
  const H = 175;
  const colors: Record<string, string> = {
    baseline_quant: "#38bdf8",
    alphatrace_veto: "#10b981",
    evolved_quantamental: "#f59e0b",
  };

  const toPoly = (pts: SplitMetrics["nav_curve"]) =>
    pts
      .map((p, i) => {
        const x = 16 + (i / Math.max(pts.length - 1, 1)) * (W - 32);
        const y = H - 18 - ((p.nav - minY) / spanY) * (H - 36);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");

  const first = curves[0].pts[0]?.date ?? "";
  const last = curves[0].pts[curves[0].pts.length - 1]?.date ?? "";

  return (
    <div style={{ marginTop: 12 }}>
      <div className="title-row" style={{ marginBottom: 6 }}>
        <span className="small muted">样本外净值曲线对照（OOS Test 净值归一化，起点=1.00）</span>
        <span style={{ marginLeft: "auto", display: "flex", gap: 12 }} className="small">
          {curves.map((c) => (
            <span key={c.key} style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
              <i style={{ width: 10, height: 3, background: colors[c.key] ?? "#94a3b8", display: "inline-block" }} />
              {c.name}
            </span>
          ))}
        </span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="nav-chart">
        <line x1="16" y1={H - 18 - ((1.0 - minY) / spanY) * (H - 36)} x2={W - 16} y2={H - 18 - ((1.0 - minY) / spanY) * (H - 36)} className="base" />
        {curves.map((c) => (
          <polyline key={c.key} fill="none" stroke={colors[c.key] ?? "#10b981"} strokeWidth="2.2" points={toPoly(c.pts)} />
        ))}
        <text x="16" y={H - 3}>{first}</text>
        <text x={W - 92} y={H - 3}>{last}</text>
        <text x="16" y="12">Max {maxY.toFixed(2)}</text>
      </svg>
    </div>
  );
}

const FACTOR_SETS = [
  { id: "alpha158", label: "Qlib Alpha158（158 因子标准库）", desc: "涵盖 K 线形态、多周期动量、波动率与量价相关性，Qlib 官方工业级基线" },
  { id: "alpha158_lite", label: "Alpha158 精选核心（36 因子）", desc: "低共线代表性量价特征子集，兼顾预测精度与快速迭代" },
  { id: "custom_only", label: "仅自进化表达式因子库", desc: "纯由 AutoResearch 进化生成的因果表达式组成，便于观测单因子边际贡献" },
] as const;

const MODEL_TYPES = [
  { id: "lightgbm", label: "LightGBM（梯度提升树）", desc: "非线性截面排序回归，Train 末尾半年早停防过拟合（推荐）" },
  { id: "ridge", label: "Ridge（L2 正则岭回归）", desc: "高正则线性组合，方差极低、各因子权重完全可解释" },
  { id: "mlp", label: "MLP（多层感知机）", desc: "双隐层神经网络（64-32），捕捉高阶因子交互特征" },
] as const;

export default function Quant() {
  const [ov, setOv] = useState<QuantOverview | null>(null);
  const [busy, setBusy] = useState("");
  const [job, setJob] = useState<RsiJob | null>(null);
  const [error, setError] = useState("");
  const [sigBanner, setSigBanner] = useState("");
  const [selectedRun, setSelectedRun] = useState<FactorEvoRun | null>(null);
  const [rbReason, setRbReason] = useState("");
  const [showRb, setShowRb] = useState(false);
  const [factorSet, setFactorSet] = useState<string>("alpha158");
  const [modelType, setModelType] = useState<string>("lightgbm");

  const load = useCallback(() => {
    api.quant.overview().then((d) => {
      setOv(d);
      if (d.runs.length && !selectedRun) setSelectedRun(d.runs[0]);
      else if (selectedRun) {
        const updated = d.runs.find((r) => r.run_id === selectedRun.run_id);
        if (updated) setSelectedRun(updated);
      }
    }).catch((e) => setError((e as Error).message));
  }, [selectedRun]);

  useEffect(() => {
    api.quant.overview().then((d) => {
      setOv(d);
      if (d.runs.length) setSelectedRun(d.runs[0]);
    }).catch((e) => setError((e as Error).message));
  }, []);

  useAskContext({
    title: "Qlib 融合量化实验室",
    suggestions: [
      "AlphaTrace 的红蓝对抗信号如何在 Qlib TopkDropoutStrategy 中避免接飞刀？",
      "S4 AutoResearch 为什么在进化阶段严格禁止访问 Test 测试集？",
    ],
  }, []);

  const exportSignals = async () => {
    setBusy("signals"); setError("");
    try {
      const res = await api.quant.exportSignals();
      setSigBanner(`已按严格 PIT 时点导出 ${res.count} 条档案信号（触发 risk_veto 拦截：${res.veto_count} 条）`);
    } catch (e) { setError((e as Error).message); }
    setBusy("");
  };

  const runAblation = async () => {
    setBusy("ablation"); setError("");
    try {
      const { job_id } = await api.quant.ablation(factorSet, modelType);
      const j = await waitJob(job_id, setJob);
      if (j.status !== "done") setError(j.error ?? "消融实验失败");
      else load();
    } catch (e) { setError((e as Error).message); }
    setBusy("");
  };

  const runEvolve = async () => {
    setBusy("evolve"); setError("");
    try {
      const { job_id } = await api.quant.evolve(1, factorSet, modelType);
      const j = await waitJob(job_id, setJob);
      if (j.status !== "done") setError(j.error ?? "因子自进化失败");
      else load();
    } catch (e) { setError((e as Error).message); }
    setBusy("");
  };

  const doAction = async (fn: () => Promise<FactorEvoRun>) => {
    setBusy("action"); setError("");
    try {
      const updated = await fn();
      setSelectedRun(updated);
      load();
    } catch (e) { setError((e as Error).message); }
    setBusy("");
  };

  const doRollback = async () => {
    setBusy("rb"); setError("");
    try {
      await api.quant.rollback(rbReason);
      setShowRb(false); setRbReason("");
      load();
    } catch (e) { setError((e as Error).message); }
    setBusy("");
  };

  const latestAbl = ov?.ablations?.[0] ?? null;

  return (
    <>
      <PageHead
        title="Qlib 量化验证实验室"
        sub="多智能体 PIT 风控掩码回测消融 · AutoResearch 因子自进化闭环"
        right={
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            <button onClick={exportSignals} disabled={!!busy}>{busy === "signals" ? "导出中…" : "导出 PIT 信号"}</button>
            <button onClick={runAblation} disabled={!!busy}>{busy === "ablation" ? "回测中…" : "运行消融实验"}</button>
            <button className="btn-primary" onClick={runEvolve} disabled={!!busy}>
              {busy === "evolve" ? "因子进化中…" : "运行一轮因子自进化"}
            </button>
          </div>
        }
      />

      <div className="page">
        {error && <div className="error">{error}</div>}
        {sigBanner && <div className="banner ok">{sigBanner}</div>}
        {job && job.status === "running" && (
          <div className="card small">
            <strong>后台运行日志（{job.kind === "quant_ablation" ? "消融回测" : "因子自进化"}）</strong>
            <div className="muted" style={{ marginTop: 4 }}>{job.log.slice(-3).join(" ｜ ") || "启动中…"}</div>
          </div>
        )}

        {!ov ? <p className="muted">加载中…</p> : (
          <>
            {/* 顶部策略配置（因子库选择 + 模型选择 + 实盘约束 + 因子资产账本） */}
            <section className="card">
              <div className="title-row">
                <h3 style={{ margin: 0 }}>量化策略配置与因子资产账本</h3>
                <span className={`tag ${ov.engine === "qlib_subprocess" ? "green" : "blue"}`}>
                  {ov.engine === "qlib_subprocess" ? "Qlib 实盘回测引擎 (CSI300)" : "轻量级本地回测引擎"}
                </span>
                {ov.active_asset && <span className="tag purple">自进化因子库 v{ov.active_asset.version} · {ov.active_asset.sha256.slice(0, 8)}</span>}
                {ov.active_asset && ov.active_asset.parent_version != null && (
                  <button style={{ marginLeft: "auto" }} onClick={() => setShowRb((x) => !x)}>回滚因子库</button>
                )}
              </div>

              {showRb && (
                <div style={{ display: "flex", gap: 8, marginTop: 10 }}>
                  <input value={rbReason} onChange={(e) => setRbReason(e.target.value)} placeholder="请填写回滚理由（不少于 10 个字）" style={{ flex: 1 }} />
                  <button className="btn-primary" onClick={doRollback} disabled={!!busy}>确认回滚</button>
                </div>
              )}

              {/* 因子库 & 模型选择器 */}
              <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))", gap: 12, marginTop: 12 }}>
                <div style={{ padding: 12, borderRadius: 8, background: "var(--panel-2)", border: "1px solid var(--border)" }}>
                  <label className="small" style={{ fontWeight: 600, display: "block", marginBottom: 6 }}>基础因子库选择</label>
                  <select value={factorSet} onChange={(e) => setFactorSet(e.target.value)} disabled={!!busy} style={{ width: "100%" }}>
                    {FACTOR_SETS.map((f) => <option key={f.id} value={f.id}>{f.label}</option>)}
                  </select>
                  <div className="small muted" style={{ marginTop: 6 }}>
                    {FACTOR_SETS.find((f) => f.id === factorSet)?.desc}
                  </div>
                </div>
                <div style={{ padding: 12, borderRadius: 8, background: "var(--panel-2)", border: "1px solid var(--border)" }}>
                  <label className="small" style={{ fontWeight: 600, display: "block", marginBottom: 6 }}>截面打分模型选择</label>
                  <select value={modelType} onChange={(e) => setModelType(e.target.value)} disabled={!!busy} style={{ width: "100%" }}>
                    {MODEL_TYPES.map((m) => <option key={m.id} value={m.id}>{m.label}</option>)}
                  </select>
                  <div className="small muted" style={{ marginTop: 6 }}>
                    {MODEL_TYPES.find((m) => m.id === modelType)?.desc}
                  </div>
                </div>
              </div>

              <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginTop: 10 }}>
                <span className="tag">股票池：沪深 300 (CSI300)</span>
                <span className="tag">组合：Top30 / Drop3</span>
                <span className="tag">信号平滑：5 日因果 EMA</span>
                <span className="tag">费率：买 0.05% / 卖 0.15%</span>
                <span className="tag">涨跌停约束：±9.5%</span>
              </div>

              <div className="small muted" style={{ marginTop: 8 }}>
                <strong>打分与风控流水线：</strong>基础因子库 + 自进化增量因子 → 选定模型在 Train 窗口拟合未来 5 日截面收益 → 5 日因果 EMA 平滑 → 叠加 AlphaTrace 严格 PIT 红蓝风控掩码（高危标的置 -1e9 剔除）→ Qlib 交易所撮合回测。
              </div>
              <div className="small muted" style={{ marginTop: 4 }}>
                <strong>严格样本切分协议：</strong>{ov.splits.map((s) => `${s.name.toUpperCase()} (${s.start} ~ ${s.end})`).join("  ｜  ")}
              </div>

              {ov.active_asset && (
                <div className="card table" style={{ marginTop: 12, padding: 0 }}>
                  <table>
                    <thead>
                      <tr><th>因子 ID</th><th>名称</th><th>Qlib 因果表达式</th><th>经济学原理解释</th></tr>
                    </thead>
                    <tbody>
                      {ov.active_asset.factors.map((f) => (
                        <tr key={f.id}>
                          <td><code>{f.id}</code></td>
                          <td><strong>{f.name}</strong></td>
                          <td><code style={{ fontSize: 12 }}>{f.expression}</code></td>
                          <td className="small muted">{f.thesis}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </section>

            {/* 面板 1：多智能体风控消融实验与实盘交易指标对比 */}
            <section className="card">
              <div className="title-row">
                <h3 style={{ margin: 0 }}>多智能体风控消融与实盘交易指标对比</h3>
                {latestAbl && <span className="tag">{latestAbl.run_id} · 信号 {latestAbl.signal_count}（拦截 {latestAbl.veto_count}）</span>}
              </div>
              {!latestAbl ? (
                <p className="muted" style={{ marginTop: 10 }}>还没有消融回测记录，点击右上角「运行 Qlib 消融实验」生成 Train/Valid/Test 完整对比表。</p>
              ) : (
                <>
                  {latestAbl.economics_narrative && (
                    <div className="impact-note" style={{ marginTop: 10 }}>
                      <strong className="small">经济学与风控归因分析</strong>
                      <p className="small" style={{ margin: "4px 0 0" }}>{latestAbl.economics_narrative}</p>
                    </div>
                  )}

                  <NavCompareSvg strategies={latestAbl.strategies} />

                  <div className="card table" style={{ marginTop: 12, padding: 0 }}>
                    <table>
                      <thead>
                        <tr>
                          <th>策略组别</th><th>窗口</th><th>IC</th><th>RankIC</th><th>ICIR</th>
                          <th>年化收益</th><th>超额收益</th><th>夏普比率</th><th>最大回撤</th><th>卡玛</th><th>日换手</th><th>年化换手</th><th>拦截</th>
                        </tr>
                      </thead>
                      <tbody>
                        {latestAbl.summary_table.map((row, idx) => (
                          <tr key={idx}>
                            <td><strong>{row.strategy}</strong></td>
                            <td><span className="tag">{row.split}</span></td>
                            <td>{(row.ic ?? 0).toFixed(4)}</td>
                            <td>{row.rank_ic.toFixed(4)}</td>
                            <td>{row.icir.toFixed(3)}</td>
                            <td className={row.annual_return_pct >= 0 ? "up" : "down"}>{row.annual_return_pct >= 0 ? "+" : ""}{row.annual_return_pct.toFixed(2)}%</td>
                            <td>{row.excess_return_pct >= 0 ? "+" : ""}{row.excess_return_pct.toFixed(2)}%</td>
                            <td><strong>{row.sharpe.toFixed(3)}</strong></td>
                            <td>{row.max_drawdown_pct.toFixed(2)}%</td>
                            <td>{row.calmar.toFixed(3)}</td>
                            <td>{row.daily_turnover_pct.toFixed(2)}%</td>
                            <td>{(row.annual_turnover ?? row.daily_turnover_pct / 100 * 252).toFixed(1)}x</td>
                            <td>{row.veto_count}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>

                  {latestAbl.case_logs.length > 0 && (
                    <div style={{ marginTop: 14 }}>
                      <h4 style={{ margin: "0 0 8px" }}>红蓝对抗风控拦截案例日志（PIT 生效）</h4>
                      <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                        {latestAbl.case_logs.slice(0, 4).map((c, idx) => (
                          <details key={idx} className="pv">
                            <summary>
                              <span className="tag bad">VETO</span>
                              <strong>{c.instrument}</strong>
                              <span className="small muted">{c.date}</span>
                              <span className="pv-sum small">{c.rationale}</span>
                            </summary>
                            <div className="pv-body small">
                              {c.debate_excerpt.map((ex, j) => (
                                <div key={j} className="muted">
                                  [{ex.verdict} / {ex.severity}] 红方质询：{ex.challenge} → 主席裁决：{ex.chair_reason}
                                </div>
                              ))}
                            </div>
                          </details>
                        ))}
                      </div>
                    </div>
                  )}
                </>
              )}
            </section>

            {/* 面板 2：AutoResearch 因子自进化闭环 */}
            <section className="card">
              <div className="title-row">
                <h3 style={{ margin: 0 }}>AutoResearch 因子自进化闭环</h3>
                <span className="small muted">Valid 诊断 → 反思记忆生成因果因子 → 六道量化硬门控 → 审批发布 → 锁定 OOS 终测</span>
              </div>
              {!ov.runs.length ? (
                <p className="muted" style={{ marginTop: 10 }}>暂无进化记录，点击右上角「运行一轮因子自进化」开始受控因子挖掘。</p>
              ) : (
                <div style={{ display: "grid", gridTemplateColumns: "minmax(240px, 1fr) minmax(360px, 2fr)", gap: 14, marginTop: 12 }}>
                  <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                    {ov.runs.map((r) => (
                      <button
                        key={r.run_id}
                        onClick={() => setSelectedRun(r)}
                        style={{
                          textAlign: "left",
                          padding: 10,
                          border: selectedRun?.run_id === r.run_id ? "1px solid var(--action)" : "1px solid var(--border)",
                          background: selectedRun?.run_id === r.run_id ? "var(--tint)" : "var(--panel-2)",
                          borderRadius: 8,
                        }}
                      >
                        <div className="title-row">
                          <code className="small">{r.run_id}</code>
                          <RunStatus s={r.status} />
                          <span style={{ marginLeft: "auto" }}><GateDots gates={r.gates} /></span>
                        </div>
                        <div className="small" style={{ marginTop: 4, fontWeight: 600 }}>{r.candidate_factor.id} {r.candidate_factor.name}</div>
                        <div className="small muted">{fmtTime(r.created_at)}</div>
                      </button>
                    ))}
                  </div>

                  {selectedRun && (
                    <div className="card" style={{ margin: 0, background: "var(--panel-2)" }}>
                      <div className="title-row">
                        <h4 style={{ margin: 0 }}>{selectedRun.candidate_factor.id} · {selectedRun.candidate_factor.name}</h4>
                        <RunStatus s={selectedRun.status} />
                      </div>
                      <div style={{ marginTop: 8 }}>
                        <code style={{ fontSize: 12, display: "block", padding: 8, background: "var(--code)", borderRadius: 6 }}>
                          {selectedRun.candidate_factor.expression}
                        </code>
                      </div>
                      <p className="small" style={{ marginTop: 8 }}><strong>Valid 诊断 ({selectedRun.diagnosis.primary_issue})：</strong>{selectedRun.diagnosis.summary}</p>
                      <p className="small"><strong>经济学原理：</strong>{selectedRun.candidate_factor.thesis}</p>

                      {selectedRun.eval_splits.base?.valid && selectedRun.eval_splits.cand?.valid && (
                        <div className="small muted" style={{ margin: "8px 0" }}>
                          Valid 对比：RankIC {selectedRun.eval_splits.base.valid.rank_ic.toFixed(4)} → <strong>{selectedRun.eval_splits.cand.valid.rank_ic.toFixed(4)}</strong> ｜
                          夏普 {selectedRun.eval_splits.base.valid.sharpe.toFixed(3)} → <strong>{selectedRun.eval_splits.cand.valid.sharpe.toFixed(3)}</strong> ｜
                          日换手 {selectedRun.eval_splits.cand.valid.daily_turnover_pct.toFixed(2)}%
                        </div>
                      )}

                      <GateGrid gates={selectedRun.gates} order={QUANT_GATE_ORDER} />

                      <div style={{ display: "flex", gap: 8, marginTop: 12, flexWrap: "wrap" }}>
                        {selectedRun.status === "review" && (
                          <>
                            <button className="btn-primary" onClick={() => doAction(() => api.quant.approve(selectedRun.run_id, "通过六道门控与经济学审阅"))} disabled={!!busy}>批准候选</button>
                            <button onClick={() => doAction(() => api.quant.reject(selectedRun.run_id, "人工审核暂不采用"))} disabled={!!busy}>拒绝</button>
                          </>
                        )}
                        {selectedRun.status === "approved" && (
                          <button className="btn-primary" onClick={() => doAction(() => api.quant.release(selectedRun.run_id))} disabled={!!busy}>发布为新激活因子库</button>
                        )}
                        {!selectedRun.locked_test && (selectedRun.status === "released" || selectedRun.status === "approved" || selectedRun.status === "review") && (
                          <button onClick={() => doAction(() => api.quant.lockedTest(selectedRun.run_id))} disabled={!!busy}>解锁评估 OOS Test</button>
                        )}
                      </div>

                      {selectedRun.locked_test && (
                        <div className="banner ok" style={{ marginTop: 10 }}>
                          <strong>2025–2026 严格 OOS Test 终端验证（只读一次）：</strong>
                          RankIC {selectedRun.locked_test.base.rank_ic.toFixed(4)} → {selectedRun.locked_test.cand.rank_ic.toFixed(4)} ·
                          年化 {selectedRun.locked_test.base.annual_return_pct >= 0 ? "+" : ""}{selectedRun.locked_test.base.annual_return_pct.toFixed(2)}% → {selectedRun.locked_test.cand.annual_return_pct >= 0 ? "+" : ""}{selectedRun.locked_test.cand.annual_return_pct.toFixed(2)}% ·
                          夏普 {selectedRun.locked_test.base.sharpe.toFixed(3)} → {selectedRun.locked_test.cand.sharpe.toFixed(3)} ·
                          回撤 {selectedRun.locked_test.base.max_drawdown_pct.toFixed(2)}% → {selectedRun.locked_test.cand.max_drawdown_pct.toFixed(2)}%
                        </div>
                      )}
                    </div>
                  )}
                </div>
              )}
            </section>
          </>
        )}
      </div>
    </>
  );
}
