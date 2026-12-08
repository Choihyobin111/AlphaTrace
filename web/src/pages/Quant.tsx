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

const FACTOR_SETS = [
  { id: "alpha158", label: "Qlib Alpha158（158 因子标准库）", desc: "涵盖 K 线形态、多周期动量、波动率与量价相关性，Qlib 官方工业级基线" },
  { id: "alpha360", label: "Qlib Alpha360（360 原始时序库）", desc: "过去 60 日归一化 OHLCV+VWAP 全量时序特征，适合树模型与神经网络端到端学习" },
  { id: "alpha158_lite", label: "Alpha158 精选核心（36 因子）", desc: "低共线代表性量价特征子集，兼顾预测精度与快速迭代" },
  { id: "classic_cn", label: "A 股经典量价风格库（16 因子）", desc: "短期反转、中期动量、特质低波、量价背离与均线趋势，强金融解释性且运行极快" },
  { id: "custom_only", label: "仅自进化表达式因子库", desc: "纯由 AutoResearch 进化生成的因果表达式组成，便于观测单因子边际贡献" },
] as const;

const MODEL_TYPES = [
  { id: "lightgbm", label: "LightGBM（梯度提升树 GBDT）", desc: "非线性截面排序回归，Train 末尾半年早停防过拟合（推荐）" },
  { id: "hgbr", label: "HistGBM（直方图梯度提升）", desc: "scikit-learn 原生高速 GBDT，内置 L2 正则与早停，可与 LightGBM 横向对照" },
  { id: "rf", label: "RandomForest（随机森林）", desc: "Bagging 集成树模型，对金融高噪截面特征抗过拟合能力强" },
  { id: "ridge", label: "Ridge（L2 正则岭回归）", desc: "强 L2 正则线性组合，方差极低、各因子权重完全可解释" },
  { id: "elasticnet", label: "ElasticNet（L1+L2 弹性网）", desc: "兼具稀疏特征筛选与防多重共线性，适合 Alpha158/360 高维因子库" },
  { id: "mlp", label: "MLP（双隐层神经网络 64-32）", desc: "前馈深度神经网络 + 早停，捕捉高阶非线性因子交互" },
] as const;

const STRAT_COLORS: Record<string, string> = {
  baseline_quant: "#38bdf8",
  alphatrace_veto: "#10b981",
  evolved_quantamental: "#f59e0b",
};

function fmtSigned(v: number, digits = 2, suffix = "") {
  return `${v >= 0 ? "+" : ""}${v.toFixed(digits)}${suffix}`;
}

/** 图表 1：支持 Train / Valid / Test 切换 + 沪深 300 基准虚线的净值曲线对照 */
function NavCompareSvg({ strategies, split }: { strategies: AblationRun["strategies"]; split: "train" | "valid" | "test" }) {
  const keys = (["baseline_quant", "alphatrace_veto", "evolved_quantamental"] as const).filter((k) => strategies[k]?.splits?.[split]?.nav_curve?.length);
  if (!keys.length) return null;
  const curves = keys.map((k) => ({
    key: k,
    name: strategies[k].strategy_name,
    pts: strategies[k].splits[split].nav_curve,
  }));
  const benchPts = curves[0].pts.filter((p) => typeof p.bench === "number");

  const allVals = [
    ...curves.flatMap((c) => c.pts.map((p) => p.nav)),
    ...benchPts.map((p) => p.bench),
  ];
  const minY = Math.min(...allVals, 0.95);
  const maxY = Math.max(...allVals, 1.05);
  const spanY = Math.max(maxY - minY, 0.05);
  const W = 700;
  const H = 195;

  const toPoly = (vals: number[]) =>
    vals
      .map((v, i) => {
        const x = 36 + (i / Math.max(vals.length - 1, 1)) * (W - 52);
        const y = H - 22 - ((v - minY) / spanY) * (H - 40);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");

  const yOf = (v: number) => H - 22 - ((v - minY) / spanY) * (H - 40);
  const first = curves[0].pts[0]?.date ?? "";
  const last = curves[0].pts[curves[0].pts.length - 1]?.date ?? "";

  return (
    <div style={{ marginTop: 10 }}>
      <div className="title-row" style={{ marginBottom: 6, flexWrap: "wrap", gap: 8 }}>
        <span className="small muted">净值曲线对照（{split.toUpperCase()} 窗口，起点=1.00）</span>
        <span style={{ marginLeft: "auto", display: "flex", gap: 12, flexWrap: "wrap" }} className="small">
          {benchPts.length >= 2 && (
            <span style={{ display: "inline-flex", alignItems: "center", gap: 5, color: "#94a3b8" }}>
              <i style={{ width: 12, height: 0, borderTop: "2px dashed #94a3b8", display: "inline-block" }} />
              沪深300基准 (SH000300)
            </span>
          )}
          {curves.map((c) => (
            <span key={c.key} style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
              <i style={{ width: 10, height: 3, background: STRAT_COLORS[c.key] ?? "#94a3b8", display: "inline-block" }} />
              {c.name}
            </span>
          ))}
        </span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="nav-chart">
        {[minY, 1.0, maxY].map((tick, idx) => (
          <g key={idx}>
            <line x1="36" y1={yOf(tick)} x2={W - 16} y2={yOf(tick)} className={tick === 1.0 ? "base" : ""} stroke="rgba(148,163,184,0.18)" strokeDasharray={tick === 1.0 ? "" : "3,3"} />
            <text x="2" y={yOf(tick) + 3} fontSize="10" fill="#94a3b8">{tick.toFixed(2)}</text>
          </g>
        ))}
        {benchPts.length >= 2 && (
          <polyline fill="none" stroke="#94a3b8" strokeWidth="1.6" strokeDasharray="4,3" points={toPoly(benchPts.map((p) => p.bench))} />
        )}
        {curves.map((c) => (
          <polyline key={c.key} fill="none" stroke={STRAT_COLORS[c.key] ?? "#10b981"} strokeWidth="2.3" points={toPoly(c.pts.map((p) => p.nav))} />
        ))}
        <text x="36" y={H - 4} fontSize="10" fill="#94a3b8">{first}</text>
        <text x={W - 76} y={H - 4} fontSize="10" fill="#94a3b8">{last}</text>
      </svg>
    </div>
  );
}

/** 图表 2：四联核心指标分组柱状图（RankIC / 年化收益 / 夏普比率 / 最大回撤） */
function MetricsBarGrid({ strategies, split }: { strategies: AblationRun["strategies"]; split: "train" | "valid" | "test" }) {
  const keys = (["baseline_quant", "alphatrace_veto", "evolved_quantamental"] as const).filter((k) => strategies[k]?.splits?.[split]);
  if (!keys.length) return null;

  const panels: { title: string; get: (m: SplitMetrics) => number; fmt: (v: number) => string; lowerBetter?: boolean }[] = [
    { title: "RankIC（排序预测力）", get: (m) => m.rank_ic, fmt: (v) => v.toFixed(4) },
    { title: "年化收益率 (%)", get: (m) => m.annual_return_pct, fmt: (v) => fmtSigned(v, 2, "%") },
    { title: "夏普比率 (Sharpe)", get: (m) => m.sharpe, fmt: (v) => v.toFixed(3) },
    { title: "最大回撤 (%) · 越低越好", get: (m) => m.max_drawdown_pct, fmt: (v) => `${v.toFixed(2)}%`, lowerBetter: true },
  ];

  return (
    <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: 10, marginTop: 12 }}>
      {panels.map((p) => {
        const items = keys.map((k) => ({
          key: k,
          label: k === "baseline_quant" ? "纯基线" : k === "alphatrace_veto" ? "+红蓝风控" : "+S4进化融合",
          val: p.get(strategies[k].splits[split]),
        }));
        const maxAbs = Math.max(...items.map((x) => Math.abs(x.val)), 0.001);
        return (
          <div key={p.title} style={{ padding: 10, borderRadius: 8, background: "var(--panel-2)", border: "1px solid var(--border)" }}>
            <div className="small" style={{ fontWeight: 600, marginBottom: 8 }}>{p.title}</div>
            <div style={{ display: "flex", flexDirection: "column", gap: 7 }}>
              {items.map((it) => {
                const pct = Math.min(100, Math.max(4, (Math.abs(it.val) / maxAbs) * 100));
                const color = STRAT_COLORS[it.key] ?? "#38bdf8";
                return (
                  <div key={it.key}>
                    <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11, marginBottom: 2 }}>
                      <span className="muted">{it.label}</span>
                      <strong>{p.fmt(it.val)}</strong>
                    </div>
                    <div style={{ height: 7, background: "rgba(148,163,184,0.16)", borderRadius: 4, overflow: "hidden" }}>
                      <div style={{ width: `${pct}%`, height: "100%", background: color, borderRadius: 4 }} />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        );
      })}
    </div>
  );
}

/** 图表 3：模型 Top 特征重要性横向条形图（高亮显示 S4 自进化新增因子） */
function FeatureImportanceCard({ strategies }: { strategies: AblationRun["strategies"] }) {
  const rep = strategies.evolved_quantamental ?? strategies.alphatrace_veto ?? strategies.baseline_quant;
  const stat = (rep?.factor_stats?.[0] ?? {}) as Record<string, unknown>;
  const topMap = (stat.top_feature_importance ?? {}) as Record<string, number>;
  const s4Map = (stat.s4_feature_importance ?? {}) as Record<string, number>;
  const entries = Object.entries(topMap);
  const s4Entries = Object.entries(s4Map);
  if (!entries.length && !s4Entries.length) return null;

  const merged = [...entries];
  for (const [k, v] of s4Entries) {
    if (!merged.some(([mk]) => mk === k)) merged.push([k, v]);
  }
  const maxVal = Math.max(...merged.map(([, v]) => Number(v) || 0), 1);

  return (
    <div style={{ marginTop: 12, padding: 12, borderRadius: 8, background: "var(--panel-2)", border: "1px solid var(--border)" }}>
      <div className="title-row" style={{ marginBottom: 8 }}>
        <strong className="small">模型 Top 特征重要性分布（{String(stat.model_type ?? "lightgbm").toUpperCase()}）</strong>
        <span className="small muted">
          总特征 {String(stat.total_features ?? "-")} 个（基础库 {String(stat.alpha158_count ?? "-")} + 自进化 {String(stat.s4_extra_count ?? 0)}）
          {Number(stat.best_iteration) > 0 ? ` · 早停迭代 ${stat.best_iteration} 轮` : ""}
        </span>
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: 8 }}>
        {merged.map(([name, val]) => {
          const isS4 = name.startsWith("S4_");
          const pct = Math.min(100, Math.max(4, (Number(val) / maxVal) * 100));
          return (
            <div key={name}>
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11, marginBottom: 2 }}>
                <span>
                  <code>{name}</code>
                  {isS4 && <span className="tag purple" style={{ marginLeft: 4, fontSize: 10 }}>S4新增</span>}
                </span>
                <strong>{val}</strong>
              </div>
              <div style={{ height: 6, background: "rgba(148,163,184,0.16)", borderRadius: 3, overflow: "hidden" }}>
                <div style={{ width: `${pct}%`, height: "100%", background: isS4 ? "#f59e0b" : "#38bdf8", borderRadius: 3 }} />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

/** 图表 4：S4 AutoResearch 多轮进化轨迹图（Valid RankIC 与 夏普比率） */
function EvoTrajectorySvg({ runs }: { runs: FactorEvoRun[] }) {
  const ordered = [...runs].reverse().filter((r) => r.eval_splits?.cand?.valid && r.eval_splits?.base?.valid);
  if (ordered.length < 2) return null;

  const baseIc = ordered[0].eval_splits.base!.valid!.rank_ic;
  const baseSh = ordered[0].eval_splits.base!.valid!.sharpe;
  const ics = ordered.map((r) => r.eval_splits.cand!.valid!.rank_ic);
  const shs = ordered.map((r) => r.eval_splits.cand!.valid!.sharpe);

  const renderChart = (title: string, vals: number[], baseVal: number, digits: number) => {
    const minV = Math.min(...vals, baseVal) - 0.005;
    const maxV = Math.max(...vals, baseVal) + 0.005;
    const span = Math.max(maxV - minV, 0.01);
    const W = 330;
    const H = 120;
    const xAt = (i: number) => 38 + (i / Math.max(vals.length - 1, 1)) * (W - 58);
    const yAt = (v: number) => H - 20 - ((v - minV) / span) * (H - 36);
    const pts = vals.map((v, i) => `${xAt(i).toFixed(1)},${yAt(v).toFixed(1)}`).join(" ");
    return (
      <div style={{ padding: 10, borderRadius: 8, background: "var(--panel-2)", border: "1px solid var(--border)" }}>
        <div className="small" style={{ fontWeight: 600, marginBottom: 4 }}>{title}（虚线=基线 {baseVal.toFixed(digits)}）</div>
        <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: 120, display: "block" }}>
          <line x1="38" y1={yAt(baseVal)} x2={W - 14} y2={yAt(baseVal)} stroke="#94a3b8" strokeDasharray="4,3" strokeWidth="1.2" />
          <polyline fill="none" stroke="#38bdf8" strokeWidth="2" points={pts} />
          {ordered.map((r, i) => {
            const passed = r.status !== "rejected";
            const x = xAt(i);
            const y = yAt(vals[i]);
            return (
              <g key={r.run_id}>
                <circle cx={x} cy={y} r="4.5" fill={passed ? "#10b981" : "#ef4444"} />
                <text x={x} y={y - 7} fontSize="9" textAnchor="middle" fill="#cbd5e1">{vals[i].toFixed(digits)}</text>
                <text x={x} y={H - 5} fontSize="9" textAnchor="middle" fill="#94a3b8">R{i + 1}</text>
              </g>
            );
          })}
        </svg>
      </div>
    );
  };

  return (
    <div style={{ marginTop: 12 }}>
      <div className="title-row" style={{ marginBottom: 6 }}>
        <span className="small muted">AutoResearch 进化轨迹（绿点=过六道门控，红点=门控拦截）</span>
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(280px, 1fr))", gap: 10 }}>
        {renderChart("Valid RankIC 迭代轨迹", ics, baseIc, 4)}
        {renderChart("Valid 夏普比率迭代轨迹", shs, baseSh, 3)}
      </div>
    </div>
  );
}

/** 图表 5：风险-收益散点图（X轴=最大回撤% 越左越好，Y轴=年化收益% 越上越好） */
function RiskReturnScatterSvg({ strategies, split }: { strategies: AblationRun["strategies"]; split: "train" | "valid" | "test" }) {
  const keys = (["baseline_quant", "alphatrace_veto", "evolved_quantamental"] as const).filter((k) => strategies[k]?.splits?.[split]);
  if (!keys.length) return null;

  const pts = keys.map((k) => {
    const m = strategies[k].splits[split];
    return {
      key: k,
      label: k === "baseline_quant" ? "纯基线" : k === "alphatrace_veto" ? "+红蓝风控" : "+S4进化",
      x: m.max_drawdown_pct,
      y: m.annual_return_pct,
      sharpe: m.sharpe,
    };
  });

  const minX = Math.max(0, Math.min(...pts.map((p) => p.x)) - 4);
  const maxX = Math.max(...pts.map((p) => p.x)) + 4;
  const minY = Math.min(...pts.map((p) => p.y), 0) - 4;
  const maxY = Math.max(...pts.map((p) => p.y), 5) + 4;
  const W = 340;
  const H = 165;
  const xAt = (v: number) => 42 + ((v - minX) / Math.max(maxX - minX, 1)) * (W - 64);
  const yAt = (v: number) => H - 24 - ((v - minY) / Math.max(maxY - minY, 1)) * (H - 42);

  return (
    <div style={{ marginTop: 12, padding: 12, borderRadius: 8, background: "var(--panel-2)", border: "1px solid var(--border)" }}>
      <div className="title-row" style={{ marginBottom: 4 }}>
        <strong className="small">风险-收益帕累托分布（{split.toUpperCase()} 窗口 · 越靠左上角越优）</strong>
        <span className="small muted">X轴：最大回撤% ｜ Y轴：年化收益%</span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", maxHeight: 175, display: "block" }}>
        <line x1="42" y1={yAt(0)} x2={W - 18} y2={yAt(0)} stroke="rgba(148,163,184,0.3)" strokeDasharray="3,3" />
        <line x1="42" y1="14" x2="42" y2={H - 24} stroke="rgba(148,163,184,0.35)" />
        <line x1="42" y1={H - 24} x2={W - 18} y2={H - 24} stroke="rgba(148,163,184,0.35)" />
        <text x="6" y="18" fontSize="9" fill="#94a3b8">{maxY.toFixed(0)}%</text>
        <text x="6" y={H - 24} fontSize="9" fill="#94a3b8">{minY.toFixed(0)}%</text>
        <text x="42" y={H - 8} fontSize="9" fill="#94a3b8">回撤 {minX.toFixed(0)}%</text>
        <text x={W - 68} y={H - 8} fontSize="9" fill="#94a3b8">回撤 {maxX.toFixed(0)}%</text>
        {pts.map((p) => {
          const cx = xAt(p.x);
          const cy = yAt(p.y);
          const r = Math.min(11, Math.max(5.5, 6 + p.sharpe * 2.5));
          return (
            <g key={p.key}>
              <circle cx={cx} cy={cy} r={r} fill={STRAT_COLORS[p.key] ?? "#38bdf8"} fillOpacity="0.82" stroke="#fff" strokeWidth="1" />
              <text x={cx} y={cy - r - 4} fontSize="9.5" textAnchor="middle" fill="#e2e8f0">
                {p.label} (SR {p.sharpe.toFixed(2)})
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export default function Quant() {
  const [ov, setOv] = useState<QuantOverview | null>(null);
  const [busy, setBusy] = useState("");
  const [job, setJob] = useState<RsiJob | null>(null);
  const [error, setError] = useState("");
  const [sigBanner, setSigBanner] = useState("");
  const [selectedRun, setSelectedRun] = useState<FactorEvoRun | null>(null);
  const [selectedAblId, setSelectedAblId] = useState<string>("");
  const [chartSplit, setChartSplit] = useState<"train" | "valid" | "test">("test");
  const [rbReason, setRbReason] = useState("");
  const [showRb, setShowRb] = useState(false);
  const [factorSet, setFactorSet] = useState<string>("alpha158");
  const [modelType, setModelType] = useState<string>("lightgbm");
  const [topk, setTopk] = useState<number>(30);
  const [nDrop, setNDrop] = useState<number>(3);
  const [emaSpan, setEmaSpan] = useState<number>(5);

  const load = useCallback(() => {
    api.quant.overview().then((d) => {
      setOv(d);
      if (d.ablations.length) setSelectedAblId((prev) => (d.ablations.some((a) => a.run_id === prev) ? prev : d.ablations[0].run_id));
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
      if (d.ablations.length) setSelectedAblId(d.ablations[0].run_id);
      if (d.runs.length) setSelectedRun(d.runs[0]);
    }).catch((e) => setError((e as Error).message));
  }, []);

  useAskContext({
    title: "Qlib 量化验证实验室",
    suggestions: [
      "AlphaTrace 的红蓝对抗信号如何在 Qlib TopkDropoutStrategy 中避免基本面陷阱？",
      "AutoResearch 为什么在进化阶段严格禁止访问 Test 测试集？",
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
      const { job_id } = await api.quant.ablation({ factor_set: factorSet, model_type: modelType, topk, n_drop: nDrop, signal_ema_span: emaSpan });
      const j = await waitJob(job_id, setJob);
      if (j.status !== "done") setError(j.error ?? "消融实验失败");
      else load();
    } catch (e) { setError((e as Error).message); }
    setBusy("");
  };

  const runEvolve = async () => {
    setBusy("evolve"); setError("");
    try {
      const { job_id } = await api.quant.evolve(1, { factor_set: factorSet, model_type: modelType, topk, n_drop: nDrop, signal_ema_span: emaSpan });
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

  const latestAbl = ov?.ablations.find((a) => a.run_id === selectedAblId) ?? ov?.ablations?.[0] ?? null;

  // 提取当前消融实验的样本外 KPI 对比（红蓝风控 vs 纯基线）
  const baseSplit = latestAbl?.strategies?.baseline_quant?.splits?.[chartSplit];
  const vetoSplit = latestAbl?.strategies?.alphatrace_veto?.splits?.[chartSplit];
  const evoSplit = latestAbl?.strategies?.evolved_quantamental?.splits?.[chartSplit];
  const ablStat = ((latestAbl?.strategies?.evolved_quantamental ?? latestAbl?.strategies?.baseline_quant)?.factor_stats?.[0] ?? {}) as Record<string, unknown>;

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

              {/* 因子库、模型与组合执行参数选择器 */}
              <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: 12, marginTop: 12 }}>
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
                <div style={{ padding: 12, borderRadius: 8, background: "var(--panel-2)", border: "1px solid var(--border)" }}>
                  <label className="small" style={{ fontWeight: 600, display: "block", marginBottom: 6 }}>组合执行与降换手参数</label>
                  <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 6 }}>
                    <div>
                      <span className="small muted">持股 TopK</span>
                      <select value={topk} onChange={(e) => setTopk(Number(e.target.value))} disabled={!!busy} style={{ width: "100%", marginTop: 2 }}>
                        {[10, 20, 30, 50].map((v) => <option key={v} value={v}>{v} 只</option>)}
                      </select>
                    </div>
                    <div>
                      <span className="small muted">日换出 Drop</span>
                      <select value={nDrop} onChange={(e) => setNDrop(Number(e.target.value))} disabled={!!busy} style={{ width: "100%", marginTop: 2 }}>
                        {[1, 2, 3, 5].map((v) => <option key={v} value={v}>{v} 只</option>)}
                      </select>
                    </div>
                    <div>
                      <span className="small muted">EMA 平滑</span>
                      <select value={emaSpan} onChange={(e) => setEmaSpan(Number(e.target.value))} disabled={!!busy} style={{ width: "100%", marginTop: 2 }}>
                        <option value={1}>不平滑</option>
                        <option value={3}>3 日</option>
                        <option value={5}>5 日</option>
                        <option value={10}>10 日</option>
                      </select>
                    </div>
                  </div>
                  <div className="small muted" style={{ marginTop: 6 }}>
                    初始资金 ¥1,000,000 · 买入 0.05% / 卖出 0.15%（含印花税）· 最低佣金 ¥5 · 涨跌停 ±9.5%
                  </div>
                </div>
              </div>

              {/* 打分规则与风控合成 4 步公式流 */}
              <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(190px, 1fr))", gap: 8, marginTop: 12 }}>
                {[
                  { step: "① 特征矩阵构建", eq: "X_t = [基础因子库, S4进化因子]", desc: "每日截面 Z-score 标准化并截断 [-3, +3]" },
                  { step: "② 截面模型打分", eq: "ŷ_t = Model_Train(X_t)", desc: "仅在 Train 拟合未来 5 日标准收益（末端留 5 日防泄露）" },
                  { step: "③ 因果平滑降噪", eq: `S_t = EMA_${emaSpan}(ŷ_t)`, desc: "单股严格因果指数平滑，有效压降换手摩擦" },
                  { step: "④ PIT 风控与撮合", eq: "S'_t = -1e9 (若 risk_veto)", desc: `其余乘 weight_multiplier → Top${topk}/Drop${nDrop} 撮合` },
                ].map((s) => (
                  <div key={s.step} style={{ padding: 10, borderRadius: 8, background: "var(--panel-2)", border: "1px solid var(--border)" }}>
                    <div className="small" style={{ fontWeight: 600 }}>{s.step}</div>
                    <code style={{ fontSize: 11, display: "block", marginTop: 4, color: "var(--action)" }}>{s.eq}</code>
                    <div className="small muted" style={{ marginTop: 4 }}>{s.desc}</div>
                  </div>
                ))}
              </div>

              <div className="small muted" style={{ marginTop: 8 }}>
                <strong>数据集与严格切分协议：</strong>A 股沪深 300 动态成分股（无幸存者偏差，基准 SH000300） ｜ {ov.splits.map((s) => `${s.name.toUpperCase()} (${s.start} ~ ${s.end})`).join("  ｜  ")}
              </div>

              {ov.active_asset && (
                <div className="card table" style={{ marginTop: 12, padding: 0 }}>
                  <table>
                    <thead>
                      <tr><th>因子 ID</th><th>来源</th><th>名称</th><th>Qlib 因果表达式</th><th>经济学原理解释</th></tr>
                    </thead>
                    <tbody>
                      {ov.active_asset.factors.map((f) => {
                        const isEvolved = f.id !== "F-001" && f.id !== "F-002";
                        return (
                          <tr key={f.id}>
                            <td><code>{f.id}</code></td>
                            <td><span className={`tag ${isEvolved ? "purple" : ""}`}>{isEvolved ? "S4自进化新增" : "基础种子"}</span></td>
                            <td><strong>{f.name}</strong></td>
                            <td><code style={{ fontSize: 12 }}>{f.expression}</code></td>
                            <td className="small muted">{f.thesis}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}
            </section>

            {/* 面板 1：多智能体风控消融实验与实盘交易指标对比 */}
            <section className="card">
              <div className="title-row" style={{ flexWrap: "wrap", gap: 8 }}>
                <h3 style={{ margin: 0 }}>多智能体风控消融与实盘交易指标对比</h3>
                {ov.ablations.length > 1 && (
                  <select
                    value={selectedAblId}
                    onChange={(e) => setSelectedAblId(e.target.value)}
                    style={{ marginLeft: "auto", fontSize: 12 }}
                  >
                    {ov.ablations.map((a) => (
                      <option key={a.run_id} value={a.run_id}>
                        {a.run_id} · {a.engine} · {fmtTime(a.created_at)}
                      </option>
                    ))}
                  </select>
                )}
                {latestAbl && (
                  <div style={{ display: "flex", gap: 4 }}>
                    {(["train", "valid", "test"] as const).map((sp) => (
                      <button
                        key={sp}
                        className={chartSplit === sp ? "btn-primary" : ""}
                        style={{ padding: "3px 10px", fontSize: 12 }}
                        onClick={() => setChartSplit(sp)}
                      >
                        {sp.toUpperCase()}
                      </button>
                    ))}
                  </div>
                )}
              </div>

              {!latestAbl ? (
                <p className="muted" style={{ marginTop: 10 }}>还没有消融回测记录，点击右上角「运行消融实验」生成 Train/Valid/Test 完整对比表。</p>
              ) : (
                <>
                  {/* 本次实验元数据与配置摘要 */}
                  <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginTop: 10 }}>
                    <span className="tag">实验 ID：{latestAbl.run_id}</span>
                    <span className="tag green">数据集：沪深 300 (CSI300)</span>
                    <span className="tag blue">
                      因子库：{String(ablStat.factor_set ?? "alpha158").toUpperCase()}
                      {ablStat.total_features ? `（${ablStat.alpha158_count ?? 0}基础 + ${ablStat.s4_extra_count ?? 0}自进化）` : ""}
                    </span>
                    <span className="tag purple">模型：{String(ablStat.model_type ?? "lightgbm").toUpperCase()}</span>
                    <span className="tag">
                      组合参数：Top{String(ablStat.topk ?? 30)} / Drop{String(ablStat.n_drop ?? 3)} / EMA{String(ablStat.signal_ema_span ?? 5)}
                    </span>
                    <span className="tag">PIT 信号：{latestAbl.signal_count} 条（触发拦截 {latestAbl.veto_count} 条）</span>
                  </div>

                  {/* 4 张核心 KPI 提升对比卡 */}
                  {baseSplit && (vetoSplit || evoSplit) && (() => {
                    const cmp = vetoSplit ?? evoSplit!;
                    const cmpName = vetoSplit ? "+红蓝风控" : "+S4进化";
                    const dIc = cmp.rank_ic - baseSplit.rank_ic;
                    const dAnn = cmp.annual_return_pct - baseSplit.annual_return_pct;
                    const dSh = cmp.sharpe - baseSplit.sharpe;
                    const dMdd = cmp.max_drawdown_pct - baseSplit.max_drawdown_pct;
                    const kpis = [
                      { label: `${chartSplit.toUpperCase()} RankIC`, val: cmp.rank_ic.toFixed(4), delta: `${fmtSigned(dIc, 4)} vs 基线`, good: dIc >= 0 },
                      { label: `${chartSplit.toUpperCase()} 年化收益`, val: fmtSigned(cmp.annual_return_pct, 2, "%"), delta: `${fmtSigned(dAnn, 2, "%")} (${cmpName})`, good: dAnn >= 0 },
                      { label: `${chartSplit.toUpperCase()} 夏普比率`, val: cmp.sharpe.toFixed(3), delta: `${fmtSigned(dSh, 3)} vs 基线`, good: dSh >= 0 },
                      { label: `${chartSplit.toUpperCase()} 最大回撤 / 日换手`, val: `${cmp.max_drawdown_pct.toFixed(2)}% / ${cmp.daily_turnover_pct.toFixed(1)}%`, delta: `回撤 ${fmtSigned(dMdd, 2, "%")}`, good: dMdd <= 0 },
                    ];
                    return (
                      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))", gap: 10, marginTop: 12 }}>
                        {kpis.map((k) => (
                          <div key={k.label} style={{ padding: 12, borderRadius: 8, background: "var(--panel-2)", border: "1px solid var(--border)" }}>
                            <div className="small muted">{k.label}</div>
                            <div style={{ fontSize: 20, fontWeight: 700, marginTop: 4 }}>{k.val}</div>
                            <div className={`small ${k.good ? "up" : "down"}`} style={{ marginTop: 2 }}>{k.delta}</div>
                          </div>
                        ))}
                      </div>
                    );
                  })()}

                  {latestAbl.economics_narrative && (
                    <div className="impact-note" style={{ marginTop: 10 }}>
                      <strong className="small">经济学与风控归因分析</strong>
                      <p className="small" style={{ margin: "4px 0 0" }}>{latestAbl.economics_narrative}</p>
                    </div>
                  )}

                  {/* 图表 1：净值曲线对照（含沪深 300 基准） */}
                  <NavCompareSvg strategies={latestAbl.strategies} split={chartSplit} />

                  {/* 图表 2：四联核心指标分组柱状图 */}
                  <MetricsBarGrid strategies={latestAbl.strategies} split={chartSplit} />

                  {/* 图表 5 + 图表 3 并排：风险-收益帕累托散点图 & 模型 Top 特征重要性 */}
                  <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(300px, 1fr))", gap: 12 }}>
                    <RiskReturnScatterSvg strategies={latestAbl.strategies} split={chartSplit} />
                    <FeatureImportanceCard strategies={latestAbl.strategies} />
                  </div>

                  {/* 全窗口完整实盘指标表 */}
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

              {/* 图表 4：多轮进化轨迹 */}
              {ov.runs.length >= 2 && <EvoTrajectorySvg runs={ov.runs} />}

              {/* 自进化挖出的因子与效果提升总览表 */}
              {ov.runs.length > 0 && (
                <div className="card table" style={{ marginTop: 12, padding: 0 }}>
                  <table>
                    <thead>
                      <tr>
                        <th>轮次 / ID</th><th>状态</th><th>挖掘出的因子名称与表达式</th><th>门控</th>
                        <th>Valid RankIC 提升</th><th>Valid 夏普提升</th><th>Valid 日换手</th><th>锁定 Test 结果</th>
                      </tr>
                    </thead>
                    <tbody>
                      {ov.runs.map((r) => {
                        const bv = r.eval_splits?.base?.valid;
                        const cv = r.eval_splits?.cand?.valid;
                        const dIc = bv && cv ? cv.rank_ic - bv.rank_ic : null;
                        const dSh = bv && cv ? cv.sharpe - bv.sharpe : null;
                        const passN = r.gates.filter((g) => g.passed).length;
                        return (
                          <tr
                            key={r.run_id}
                            style={{ cursor: "pointer", background: selectedRun?.run_id === r.run_id ? "var(--tint)" : undefined }}
                            onClick={() => setSelectedRun(r)}
                          >
                            <td><code>{r.run_id}</code></td>
                            <td><RunStatus s={r.status} /></td>
                            <td>
                              <strong>{r.candidate_factor.id} {r.candidate_factor.name}</strong>
                              <div><code style={{ fontSize: 11 }}>{r.candidate_factor.expression}</code></div>
                            </td>
                            <td><span className={`tag ${passN === r.gates.length ? "green" : "bad"}`}>{passN}/{r.gates.length}</span></td>
                            <td className={dIc !== null && dIc >= 0 ? "up" : "down"}>
                              {bv && cv ? `${bv.rank_ic.toFixed(4)} → ${cv.rank_ic.toFixed(4)} (${fmtSigned(dIc!, 4)})` : "-"}
                            </td>
                            <td className={dSh !== null && dSh >= 0 ? "up" : "down"}>
                              {bv && cv ? `${bv.sharpe.toFixed(3)} → ${cv.sharpe.toFixed(3)} (${fmtSigned(dSh!, 3)})` : "-"}
                            </td>
                            <td>{cv ? `${cv.daily_turnover_pct.toFixed(2)}%` : "-"}</td>
                            <td className="small">
                              {r.locked_test
                                ? `IC ${r.locked_test.cand.rank_ic.toFixed(4)} / SR ${r.locked_test.cand.sharpe.toFixed(3)}`
                                : <span className="muted">未解锁</span>}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}

              {!ov.runs.length ? (
                <p className="muted" style={{ marginTop: 10 }}>暂无进化记录，点击右上角「运行一轮因子自进化」开始受控因子挖掘。</p>
              ) : (
                <div style={{ display: "grid", gridTemplateColumns: "minmax(240px, 1fr) minmax(360px, 2fr)", gap: 14, marginTop: 12 }}>
                  <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                    {ov.runs.map((r) => {
                      const dIc = r.eval_splits?.cand?.valid && r.eval_splits?.base?.valid
                        ? r.eval_splits.cand.valid.rank_ic - r.eval_splits.base.valid.rank_ic
                        : null;
                      return (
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
                          <div className="small muted" style={{ display: "flex", justifyContent: "space-between", marginTop: 2 }}>
                            <span>{fmtTime(r.created_at)}</span>
                            {dIc !== null && <span className={dIc >= 0 ? "up" : "down"}>ΔRankIC {fmtSigned(dIc, 4)}</span>}
                          </div>
                        </button>
                      );
                    })}
                  </div>

                  {selectedRun && (
                    <div className="card" style={{ margin: 0, background: "var(--panel-2)" }}>
                      <div className="title-row">
                        <h4 style={{ margin: 0 }}>{selectedRun.candidate_factor.id} · {selectedRun.candidate_factor.name}</h4>
                        <RunStatus s={selectedRun.status} />
                        <span className="tag" style={{ marginLeft: "auto" }}>基于因子库 v{selectedRun.base_version}</span>
                      </div>
                      <div style={{ marginTop: 8 }}>
                        <code style={{ fontSize: 12, display: "block", padding: 8, background: "var(--code)", borderRadius: 6 }}>
                          {selectedRun.candidate_factor.expression}
                        </code>
                      </div>
                      <p className="small" style={{ marginTop: 8 }}><strong>Valid 诊断 ({selectedRun.diagnosis.primary_issue})：</strong>{selectedRun.diagnosis.summary}</p>
                      <p className="small"><strong>经济学原理：</strong>{selectedRun.candidate_factor.thesis}</p>

                      {/* 基线 vs 候选全指标及提升 Δ 对比表 */}
                      {selectedRun.eval_splits.base?.valid && selectedRun.eval_splits.cand?.valid && (() => {
                        const bv = selectedRun.eval_splits.base.valid!;
                        const cv = selectedRun.eval_splits.cand.valid!;
                        const rows = [
                          { name: "Valid RankIC", b: bv.rank_ic.toFixed(4), c: cv.rank_ic.toFixed(4), d: fmtSigned(cv.rank_ic - bv.rank_ic, 4), good: cv.rank_ic >= bv.rank_ic },
                          { name: "Valid 年化收益", b: fmtSigned(bv.annual_return_pct, 2, "%"), c: fmtSigned(cv.annual_return_pct, 2, "%"), d: fmtSigned(cv.annual_return_pct - bv.annual_return_pct, 2, "%"), good: cv.annual_return_pct >= bv.annual_return_pct },
                          { name: "Valid 夏普比率", b: bv.sharpe.toFixed(3), c: cv.sharpe.toFixed(3), d: fmtSigned(cv.sharpe - bv.sharpe, 3), good: cv.sharpe >= bv.sharpe },
                          { name: "Valid 最大回撤", b: `${bv.max_drawdown_pct.toFixed(2)}%`, c: `${cv.max_drawdown_pct.toFixed(2)}%`, d: fmtSigned(cv.max_drawdown_pct - bv.max_drawdown_pct, 2, "%"), good: cv.max_drawdown_pct <= bv.max_drawdown_pct },
                          { name: "Valid 日换手率", b: `${bv.daily_turnover_pct.toFixed(2)}%`, c: `${cv.daily_turnover_pct.toFixed(2)}%`, d: fmtSigned(cv.daily_turnover_pct - bv.daily_turnover_pct, 2, "%"), good: cv.daily_turnover_pct <= bv.daily_turnover_pct },
                        ];
                        return (
                          <div className="card table" style={{ margin: "10px 0", padding: 0 }}>
                            <table>
                              <thead>
                                <tr><th>Valid 评估指标</th><th>基线 v{selectedRun.base_version}</th><th>加入 {selectedRun.candidate_factor.id} 后</th><th>边际提升 Δ</th></tr>
                              </thead>
                              <tbody>
                                {rows.map((r) => (
                                  <tr key={r.name}>
                                    <td>{r.name}</td>
                                    <td className="muted">{r.b}</td>
                                    <td><strong>{r.c}</strong></td>
                                    <td className={r.good ? "up" : "down"}><strong>{r.d}</strong></td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        );
                      })()}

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
                          RankIC {selectedRun.locked_test.base.rank_ic.toFixed(4)} → {selectedRun.locked_test.cand.rank_ic.toFixed(4)}（{fmtSigned(selectedRun.locked_test.cand.rank_ic - selectedRun.locked_test.base.rank_ic, 4)}）·
                          年化 {fmtSigned(selectedRun.locked_test.base.annual_return_pct, 2, "%")} → {fmtSigned(selectedRun.locked_test.cand.annual_return_pct, 2, "%")} ·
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
