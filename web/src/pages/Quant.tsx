import { useCallback, useEffect, useState } from "react";
import { api, waitJob } from "../api";
import { GateDots, GateGrid, RunStatus } from "../components/Rsi";
import { PageHead, useAskContext } from "../components/Shell";
import { fmtTime } from "../format";
import type { AblationRun, ComparisonDetail, FactorEvoRun, MiningTrace, QuantOverview, RsiJob, SplitMetrics, SplitWindowSpec } from "../types";

const DEFAULT_SPLIT_SPECS: SplitWindowSpec[] = [
  { name: "train", start: "2021-01-01", end: "2023-12-31" },
  { name: "valid", start: "2024-01-01", end: "2024-12-31" },
  { name: "test", start: "2025-01-01", end: "2026-10-31" },
];

function checkSplitsError(splits: SplitWindowSpec[]): string {
  const tr = splits.find((s) => s.name === "train");
  const va = splits.find((s) => s.name === "valid");
  const te = splits.find((s) => s.name === "test");
  if (!tr || !va || !te) return "必须完整配置 Train / Valid / Test 三个区间";
  for (const s of [tr, va, te]) {
    if (!s.start || !s.end) return `${s.name.toUpperCase()} 起止日期不能为空`;
    if (s.start >= s.end) return `${s.name.toUpperCase()} 起始日期 (${s.start}) 必须早于结束日期 (${s.end})`;
  }
  const daysBetween = (a: string, b: string) => (Date.parse(b) - Date.parse(a)) / 86400000;
  if (daysBetween(tr.start, tr.end) < 30) return "训练集 (TRAIN) 跨度至少需要 30 天（含末尾 5 交易日防泄露缓冲）";
  if (daysBetween(va.start, va.end) < 10) return "验证集 (VALID) 跨度至少需要 10 天";
  if (daysBetween(te.start, te.end) < 10) return "测试集 (TEST) 跨度至少需要 10 天";
  if (tr.end >= va.start) return `防数据泄露拦截：训练集结束日期 (${tr.end}) 必须严格早于验证集起始日期 (${va.start})`;
  if (va.end >= te.start) return `防数据泄露拦截：验证集结束日期 (${va.end}) 必须严格早于测试集起始日期 (${te.start})`;
  return "";
}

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
  { id: "lightgbm", label: "LightGBM（梯度提升树 GBDT）", desc: "非线性截面排序回归，Train 末尾 20% 早停防过拟合（推荐）" },
  { id: "kronos", label: "Kronos-mini（金融 K 线预训练基座大模型）", desc: "清华大学 NeurIPS 2025 金融 K 线基座大模型（NeoQuasar/Kronos-mini），零样本自回归预测未来 5 日 K 线并与截面特征融合" },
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

/** 每次回测动态生成：本系统生成的量化策略 vs 不用本系统纯基线策略的逐维对比卡片（兼容历史运行自动回退构建） */
function StrategyComparisonCard({ abl, activeFactors }: { abl: AblationRun; activeFactors: QuantOverview["active_asset"] }) {
  const base = abl.strategies.baseline_quant;
  const sys = abl.strategies.evolved_quantamental ?? abl.strategies.alphatrace_veto;
  if (!base || !sys) return null;

  const detail: ComparisonDetail = (() => {
    if (abl.comparison_detail && abl.comparison_detail.dimension_diffs?.length) return abl.comparison_detail;
    const bStat = (base.factor_stats?.[0] ?? {}) as Record<string, unknown>;
    const sStat = (sys.factor_stats?.[0] ?? {}) as Record<string, unknown>;
    const fs = String(sStat.factor_set ?? "alpha158");
    const md = String(sStat.model_type ?? "lightgbm").toUpperCase();
    const tk = Number(sStat.topk ?? 30);
    const nd = Number(sStat.n_drop ?? 3);
    const ema = Number(sStat.signal_ema_span ?? 5);
    const baseN = Number(bStat.total_features ?? 2);
    const s4N = Number(sStat.s4_extra_count ?? 0);
    const totN = Number(sStat.total_features ?? baseN + s4N);
    const splitDeltas = (["train", "valid", "test"] as const)
      .filter((k) => base.splits[k] && sys.splits[k])
      .map((k) => {
        const bm = base.splits[k];
        const sm = sys.splits[k];
        return {
          split: k, start: bm.start, end: bm.end, trading_days: bm.trading_days,
          base_rank_ic: bm.rank_ic, sys_rank_ic: sm.rank_ic, d_rank_ic: sm.rank_ic - bm.rank_ic,
          base_ann: bm.annual_return_pct, sys_ann: sm.annual_return_pct, d_ann: sm.annual_return_pct - bm.annual_return_pct,
          base_sharpe: bm.sharpe, sys_sharpe: sm.sharpe, d_sharpe: sm.sharpe - bm.sharpe,
          base_mdd: bm.max_drawdown_pct, sys_mdd: sm.max_drawdown_pct, d_mdd: sm.max_drawdown_pct - bm.max_drawdown_pct,
          base_turn: bm.daily_turnover_pct, sys_turn: sm.daily_turnover_pct, d_turn: sm.daily_turnover_pct - bm.daily_turnover_pct,
          veto_count: sm.veto_count,
        };
      });
    const pri = splitDeltas.find((d) => d.split === "test") ?? splitDeltas.find((d) => d.split === "valid") ?? splitDeltas[0];
    const pName = (pri?.split ?? "oos").toUpperCase();
    const evoList = (activeFactors?.factors ?? [])
      .filter((f) => f.id !== "F-001" && f.id !== "F-002")
      .map((f) => ({ id: f.id, name: f.name, expression: f.expression, thesis: f.thesis, importance: null }));
    return {
      without_system_strategy: base.strategy_name,
      with_system_strategy: sys.strategy_name,
      has_evolved_factors: s4N > 0 || evoList.length > 0,
      headline: pri
        ? `本轮回测（${fs.toUpperCase()} + ${md}，Top${tk}/Drop${nd}/EMA${ema}）在 ${pName} 区间（${pri.start}~${pri.end}）上：相比不用本系统的纯基线（${base.strategy_name}），本系统生成策略（${sys.strategy_name}）RankIC ${pri.base_rank_ic.toFixed(4)}→${pri.sys_rank_ic.toFixed(4)}（${fmtSigned(pri.d_rank_ic, 4)}），年化收益 ${fmtSigned(pri.base_ann, 2, "%")}→${fmtSigned(pri.sys_ann, 2, "%")}（${fmtSigned(pri.d_ann, 2, "%")}），夏普 ${pri.base_sharpe.toFixed(3)}→${pri.sys_sharpe.toFixed(3)}（${fmtSigned(pri.d_sharpe, 3)}），最大回撤 ${pri.base_mdd.toFixed(2)}%→${pri.sys_mdd.toFixed(2)}%（${fmtSigned(pri.d_mdd, 2, "%")}）。`
        : abl.economics_narrative,
      config_snapshot: {
        engine: abl.engine, factor_set: fs, factor_set_label: fs.toUpperCase(), model_type: md, model_label: md,
        topk: tk, n_drop: nd, signal_ema_span: ema, base_feature_count: baseN, s4_extra_count: s4N, total_features: totN,
        signal_count: abl.signal_count, veto_signal_count: abl.veto_count, downgrade_signal_count: Math.max(0, abl.signal_count - abl.veto_count),
        splits: splitDeltas.map((d) => ({ name: d.split as "train" | "valid" | "test", start: d.start, end: d.end })),
      },
      dimension_diffs: [
        {
          dimension: "① 特征空间与因子来源",
          without_system: `仅依赖静态基础因子库 ${fs.toUpperCase()}（${baseN} 维传统量价指标），无自动诊断与补强机制`,
          with_system: s4N > 0 ? `在基础库上合入 ${s4N} 个通过 RSI 六道门控的自进化因果因子，特征空间扩展至 ${totN} 维` : `绑定不可变因子资产账本（当前 ${totN} 维特征，自进化新版本发布后自动热插拔合入）`,
          run_effect: pri ? `${pName} RankIC：${pri.base_rank_ic.toFixed(4)} → ${pri.sys_rank_ic.toFixed(4)} (${fmtSigned(pri.d_rank_ic, 4)})` : "-",
        },
        {
          dimension: "② 截面打分与基本面排雷",
          without_system: `纯 ${md} 统计量价打分，对财务存疑、减值风险等“放量诱多陷阱”完全盲视`,
          with_system: `注入 ${abl.signal_count} 条严格 PIT 投研信号（as_of ≤ trade_date）：${abl.veto_count} 只高危标的置 -1e9 一票否决禁买，其余分歧标的按权重乘数降权`,
          run_effect: pri ? `${pName} 最大回撤：${pri.base_mdd.toFixed(2)}% → ${pri.sys_mdd.toFixed(2)}% (${fmtSigned(pri.d_mdd, 2, "%")})` : "-",
        },
        {
          dimension: "③ 组合执行与防未来函数",
          without_system: `固定 Top${tk}/Drop${nd} 机械轮换，无事件风险强平机制`,
          with_system: `严格 Train-only 拟合（末端留 5 交易日缓冲）+ ${ema} 日因果 EMA 平滑压降换手 + 红灯持仓次日强制调出`,
          run_effect: pri ? `${pName} 夏普：${pri.base_sharpe.toFixed(3)} → ${pri.sys_sharpe.toFixed(3)} (${fmtSigned(pri.d_sharpe, 3)})` : "-",
        },
        {
          dimension: "④ 策略治理与证据链溯源",
          without_system: "黑箱打分输出，无单笔剔除归因与因子版本回滚保护",
          with_system: "每次禁买均可穿透至红蓝对抗质询与主席裁决原文，因子库具备 SHA-256 账本与一键回滚",
          run_effect: `沉淀 ${abl.case_logs.length} 条可审计 PIT 排雷案例日志`,
        },
      ],
      split_deltas: splitDeltas,
      active_evolved_factors: evoList,
      altered_instruments: abl.case_logs.map((c) => ({
        date: c.date, instrument: c.instrument, ticker: c.ticker,
        action: c.risk_veto ? "一票否决禁买 (-1e9)" : `谨慎降权 (×${c.weight_multiplier.toFixed(2)})`,
        risk_veto: c.risk_veto, weight_multiplier: c.weight_multiplier, rationale: c.rationale,
      })),
    };
  })();

  return (
    <div style={{ marginTop: 12, padding: 14, borderRadius: 10, background: "var(--panel-2)", border: "1px solid var(--action)" }}>
      <div className="title-row" style={{ flexWrap: "wrap", gap: 8 }}>
        <strong style={{ fontSize: 14 }}>本轮回测专属解析：本系统生成策略 vs 不用系统纯基线策略对比（{abl.run_id}）</strong>
        <span className="tag blue">不用系统：{detail.without_system_strategy}</span>
        <span className="tag green">本系统生成：{detail.with_system_strategy}</span>
        <span className="small muted" style={{ marginLeft: "auto" }}>每次运行回测实时动态生成</span>
      </div>
      <p className="small" style={{ margin: "8px 0 10px", lineHeight: 1.6 }}>{detail.headline}</p>

      <div className="card table" style={{ margin: 0, padding: 0 }}>
        <table>
          <thead>
            <tr>
              <th style={{ width: "16%" }}>核心机制维度</th>
              <th style={{ width: "28%" }}>不用本系统（传统纯量化基线）</th>
              <th style={{ width: "34%" }}>本系统生成（Quantamental 多智能体融合策略）</th>
              <th style={{ width: "22%" }}>本轮实测效果对比</th>
            </tr>
          </thead>
          <tbody>
            {detail.dimension_diffs.map((d) => (
              <tr key={d.dimension}>
                <td><strong>{d.dimension}</strong></td>
                <td className="small muted">{d.without_system}</td>
                <td className="small">{d.with_system}</td>
                <td className="small"><strong style={{ color: "var(--action)" }}>{d.run_effect}</strong></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {detail.split_deltas.length > 0 && (
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: 8, marginTop: 10 }}>
          {detail.split_deltas.map((sd) => (
            <div key={sd.split} style={{ padding: 10, borderRadius: 8, background: "var(--panel)", border: "1px solid var(--border)" }}>
              <div className="title-row" style={{ marginBottom: 4 }}>
                <span className="tag">{sd.split.toUpperCase()}</span>
                <span className="small muted">{sd.start} ~ {sd.end} ({sd.trading_days}交易日)</span>
              </div>
              <div className="small" style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 4, marginTop: 4 }}>
                <span>ΔRankIC：<strong className={sd.d_rank_ic >= 0 ? "up" : "down"}>{fmtSigned(sd.d_rank_ic, 4)}</strong></span>
                <span>Δ夏普：<strong className={sd.d_sharpe >= 0 ? "up" : "down"}>{fmtSigned(sd.d_sharpe, 3)}</strong></span>
                <span>Δ年化：<strong className={sd.d_ann >= 0 ? "up" : "down"}>{fmtSigned(sd.d_ann, 2, "%")}</strong></span>
                <span>Δ回撤：<strong className={sd.d_mdd <= 0 ? "up" : "down"}>{fmtSigned(sd.d_mdd, 2, "%")}</strong></span>
              </div>
            </div>
          ))}
        </div>
      )}

      {(detail.active_evolved_factors.length > 0 || detail.altered_instruments.length > 0) && (
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(280px, 1fr))", gap: 10, marginTop: 10 }}>
          {detail.active_evolved_factors.length > 0 && (
            <div style={{ padding: 10, borderRadius: 8, background: "var(--panel)", border: "1px solid var(--border)" }}>
              <div className="small" style={{ fontWeight: 600, marginBottom: 6 }}>本轮并入的 RSI 自进化增量因子（基线策略无此项）</div>
              {detail.active_evolved_factors.map((ef) => (
                <div key={ef.id} className="small" style={{ marginBottom: 4 }}>
                  <span className="tag purple">{ef.id}</span> <strong>{ef.name}</strong>：<code>{ef.expression}</code>
                  {ef.importance != null && <span className="muted">（模型重要性 {ef.importance}）</span>}
                </div>
              ))}
            </div>
          )}
          {detail.altered_instruments.length > 0 && (
            <div style={{ padding: 10, borderRadius: 8, background: "var(--panel)", border: "1px solid var(--border)" }}>
              <div className="small" style={{ fontWeight: 600, marginBottom: 6 }}>本轮被系统 PIT 投研信号定向改写打分/仓位的标的</div>
              <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                {detail.altered_instruments.slice(0, 8).map((it, idx) => (
                  <span key={idx} className={`tag ${it.risk_veto ? "bad" : "blue"}`} title={`${it.date}：${it.rationale}`}>
                    {it.instrument} ({it.date}) · {it.action}
                  </span>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

/** 每次因子自进化动态生成：RSI / AutoResearch 6 步挖因子逻辑纪实卡片（兼容历史运行自动回退构建） */
function MiningTraceCard({ run }: { run: FactorEvoRun }) {
  const trace: MiningTrace = (() => {
    if (run.mining_trace && run.mining_trace.step1_diagnosis) return run.mining_trace;
    const bv = run.eval_splits?.base?.valid;
    const cv = run.eval_splits?.cand?.valid;
    const bt = run.eval_splits?.base?.train;
    const ct = run.eval_splits?.cand?.train;
    const corr = Number(run.eval_splits?.corr_max ?? 0);
    const passN = run.gates.filter((g) => g.passed).length;
    const dRic = bv && cv ? cv.rank_ic - bv.rank_ic : 0;
    const dSh = bv && cv ? cv.sharpe - bv.sharpe : 0;
    return {
      headline: `基于因子库 v${run.base_version} 诊断出 [${run.diagnosis.primary_issue}]，挖掘候选因子 ${run.candidate_factor.id}「${run.candidate_factor.name}」(${run.candidate_factor.expression})，Valid RankIC 变化 ${fmtSigned(dRic, 4)}、夏普变化 ${fmtSigned(dSh, 3)}，六道硬门控通过 ${passN}/${run.gates.length} 项。`,
      config_snapshot: {
        engine: "qlib_subprocess", base_version: run.base_version, factor_set: "alpha158", model_type: "lightgbm",
        topk: 30, n_drop: 3, signal_ema_span: 5,
        train_window: `${bt?.start ?? "2021-01-01"} ~ ${bt?.end ?? "2023-12-31"}`,
        valid_window: `${bv?.start ?? "2024-01-01"} ~ ${bv?.end ?? "2024-12-31"}`,
        locked_test_window: "进化全程物理锁定未读取",
      },
      step1_diagnosis: {
        title: "① Valid 集短板诊断（零 Test 接触）",
        primary_issue: run.diagnosis.primary_issue,
        issue_label: run.diagnosis.primary_issue,
        summary: run.diagnosis.summary,
        rule_logic: "纯代码规则仅扫描 Valid 指标（绝不触碰 Test）：换手>25% → high_turnover ｜ 回撤>15%或夏普<0.8 → high_vol_drawdown ｜ RankIC<0.03 → ic_decay",
        base_valid_metrics: {
          rank_ic: run.diagnosis.valid_rank_ic, sharpe: run.diagnosis.valid_sharpe,
          max_drawdown_pct: run.diagnosis.valid_mdd_pct, daily_turnover_pct: run.diagnosis.valid_turnover_pct,
        },
      },
      step2_reflexion_memory: {
        title: "② Reflexion 历史试错记忆召回与方向去重",
        recalled_count: 0, excluded_directions_count: Math.max(0, run.factors_snapshot.length - 1),
        active_factors: run.factors_snapshot.slice(0, -1).map((f) => ({ id: f.id, name: f.name, expression: f.expression })),
        recalled_lessons: [],
      },
      step3_hypothesis_generation: {
        title: "③ 经济学假设推演与表达式自纠错生成",
        generator: "rsi_proposer", generator_label: "RSI 经济学假设推演器",
        attempt_count: 1,
        attempts: [{ attempt: 1, name: run.candidate_factor.name, expression: run.candidate_factor.expression, accepted: true, feedback: "AST 因果语法与去重校验通过" }],
        candidate_id: run.candidate_factor.id, candidate_name: run.candidate_factor.name,
        expression: run.candidate_factor.expression, thesis: run.candidate_factor.thesis,
        hypothesis: run.hypothesis, change_reason: run.change_reason,
      },
      step4_ast_audit: {
        title: "④ AST 抽象语法树静态因果与复杂度审计",
        passed: run.gates.find((g) => g.name === "syntax_causal")?.passed ?? true,
        message: run.gates.find((g) => g.name === "overfit_complexity")?.detail ?? "AST 节点与回看窗口通过静态校验",
        node_count: 0, max_node_limit: 25, const_count: 0, max_const_limit: 4, max_window: 20,
        fields_used: [], ops_used: [],
        anti_future_rule: "仅允许正整数回看窗口 d∈[1,250] 与标准量价字段，零容忍拦截 Ref(x, -k) 未来函数",
      },
      step5_backtest_eval: {
        title: "⑤ Train-only 拟合与 Valid 实盘约束回测归因",
        engine: "qlib_subprocess", corr_max: corr, max_corr_limit: 0.85,
        train_rank_ic_base: bt?.rank_ic ?? 0, train_rank_ic_cand: ct?.rank_ic ?? 0,
        train_valid_ic_gap: (ct?.rank_ic ?? 0) - (cv?.rank_ic ?? 0), max_ic_gap_limit: 0.08,
        valid_deltas: {
          d_rank_ic: dRic, d_sharpe: dSh,
          d_ann: (cv?.annual_return_pct ?? 0) - (bv?.annual_return_pct ?? 0),
          d_mdd: (cv?.max_drawdown_pct ?? 0) - (bv?.max_drawdown_pct ?? 0),
          d_turn: (cv?.daily_turnover_pct ?? 0) - (bv?.daily_turnover_pct ?? 0),
        },
      },
      step6_gate_verdict: {
        title: "⑥ 六道纯代码量化硬门控裁决与账本流转",
        passed_count: passN, total_gates: run.gates.length, all_passed: passN === run.gates.length,
        status: run.status, reject_reason: run.reject_reason,
        next_action: passN === run.gates.length
          ? "通过全部六道硬门控，可经人工审批发布为新 SHA-256 因子库版本并解锁 OOS Test 终测。"
          : `被硬门控自动拦截（${run.reject_reason ?? ""}），失败教训已写入 Reflexion 记忆库供下一轮规避。`,
        gates: run.gates,
      },
    };
  })();

  const s1 = trace.step1_diagnosis;
  const s2 = trace.step2_reflexion_memory;
  const s3 = trace.step3_hypothesis_generation;
  const s4 = trace.step4_ast_audit;
  const s5 = trace.step5_backtest_eval;
  const s6 = trace.step6_gate_verdict;

  return (
    <div style={{ marginTop: 12, padding: 12, borderRadius: 8, background: "var(--panel)", border: "1px solid var(--action)" }}>
      <div className="title-row" style={{ flexWrap: "wrap", gap: 6 }}>
        <strong className="small" style={{ fontSize: 13 }}>本轮因子自进化专属纪实：RSI / AutoResearch 六步挖因子逻辑追踪（{run.run_id}）</strong>
        <span className="tag purple">{s3.generator_label}</span>
        <span className="small muted" style={{ marginLeft: "auto" }}>
          Train: {trace.config_snapshot.train_window} ｜ Valid: {trace.config_snapshot.valid_window} ｜ Test: {trace.config_snapshot.locked_test_window}
        </span>
      </div>
      <p className="small" style={{ margin: "6px 0 10px", lineHeight: 1.55 }}>{trace.headline}</p>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))", gap: 8 }}>
        <div style={{ padding: 10, borderRadius: 8, background: "var(--panel-2)", border: "1px solid var(--border)" }}>
          <div className="small" style={{ fontWeight: 600 }}>{s1.title}</div>
          <div className="small" style={{ marginTop: 4 }}><span className="tag blue">{s1.issue_label}</span></div>
          <div className="small" style={{ marginTop: 4 }}>{s1.summary}</div>
          <div className="small muted" style={{ marginTop: 4, fontSize: 11 }}>{s1.rule_logic}</div>
        </div>

        <div style={{ padding: 10, borderRadius: 8, background: "var(--panel-2)", border: "1px solid var(--border)" }}>
          <div className="small" style={{ fontWeight: 600 }}>{s2.title}</div>
          <div className="small" style={{ marginTop: 4 }}>
            已激活种子/进化因子 <strong>{s2.active_factors.length}</strong> 个 · 召回近期试错记忆 <strong>{s2.recalled_count}</strong> 条 · 排除已试方向 <strong>{s2.excluded_directions_count}</strong> 个
          </div>
          {s2.recalled_lessons.length > 0 ? (
            <div style={{ marginTop: 4, display: "flex", flexDirection: "column", gap: 3 }}>
              {s2.recalled_lessons.slice(0, 3).map((l) => (
                <div key={l.run_id} className="small muted" style={{ fontSize: 11 }}>
                  • [{l.status}] <code>{l.factor_name}</code> (ΔIC {fmtSigned(l.d_valid_rank_ic, 4)}) → {l.lesson}
                </div>
              ))}
            </div>
          ) : (
            <div className="small muted" style={{ marginTop: 4, fontSize: 11 }}>
              当前在用表达式：{s2.active_factors.map((f) => f.id).join(", ")}（严格禁止重复提名同一方向）
            </div>
          )}
        </div>

        <div style={{ padding: 10, borderRadius: 8, background: "var(--panel-2)", border: "1px solid var(--border)" }}>
          <div className="small" style={{ fontWeight: 600 }}>{s3.title}</div>
          <div className="small" style={{ marginTop: 4 }}><strong>可检验假设：</strong>{s3.hypothesis}</div>
          <div className="small muted" style={{ marginTop: 4, fontSize: 11 }}><strong>金融学机制：</strong>{s3.thesis}</div>
          {s3.attempts.map((a) => (
            <div key={a.attempt} className="small" style={{ marginTop: 4, fontSize: 11 }}>
              <span className={`tag ${a.accepted ? "green" : "bad"}`}>尝试 #{a.attempt}</span> <code>{a.expression}</code> — {a.feedback}
            </div>
          ))}
        </div>

        <div style={{ padding: 10, borderRadius: 8, background: "var(--panel-2)", border: "1px solid var(--border)" }}>
          <div className="small" style={{ fontWeight: 600 }}>{s4.title}</div>
          <div className="small" style={{ marginTop: 4 }}>
            <span className={`tag ${s4.passed ? "green" : "bad"}`}>{s4.passed ? "零未来函数通过" : "语法拦截"}</span>
            {s4.node_count > 0 && <span style={{ marginLeft: 6 }}>AST节点 <strong>{s4.node_count}</strong>/{s4.max_node_limit} · 常数 <strong>{s4.const_count}</strong>/{s4.max_const_limit} · 最大窗口 <strong>{s4.max_window}d</strong></span>}
          </div>
          {s4.fields_used.length > 0 && (
            <div className="small" style={{ marginTop: 4, fontSize: 11 }}>
              字段：<code>{s4.fields_used.join(", ")}</code> ｜ 算子：<code>{s4.ops_used.join(", ")}</code>
            </div>
          )}
          <div className="small muted" style={{ marginTop: 4, fontSize: 11 }}>{s4.anti_future_rule}</div>
        </div>

        <div style={{ padding: 10, borderRadius: 8, background: "var(--panel-2)", border: "1px solid var(--border)" }}>
          <div className="small" style={{ fontWeight: 600 }}>{s5.title}</div>
          <div className="small" style={{ marginTop: 4 }}>
            与既有因子库最大相关性 <strong>{s5.corr_max.toFixed(3)}</strong>（阈值 &lt;{s5.max_corr_limit}）· Train-Valid IC 衰减 <strong>{fmtSigned(s5.train_valid_ic_gap, 4)}</strong>（上限 {s5.max_ic_gap_limit}）
          </div>
          <div className="small" style={{ marginTop: 4, fontSize: 11 }}>
            Valid 增益：ΔRankIC <strong className={(s5.valid_deltas.d_rank_ic ?? 0) >= 0 ? "up" : "down"}>{fmtSigned(s5.valid_deltas.d_rank_ic ?? 0, 4)}</strong> ·
            Δ夏普 <strong className={(s5.valid_deltas.d_sharpe ?? 0) >= 0 ? "up" : "down"}>{fmtSigned(s5.valid_deltas.d_sharpe ?? 0, 3)}</strong> ·
            Δ回撤 <strong className={(s5.valid_deltas.d_mdd ?? 0) <= 0 ? "up" : "down"}>{fmtSigned(s5.valid_deltas.d_mdd ?? 0, 2, "%")}</strong>
          </div>
        </div>

        <div style={{ padding: 10, borderRadius: 8, background: "var(--panel-2)", border: "1px solid var(--border)" }}>
          <div className="small" style={{ fontWeight: 600 }}>{s6.title}</div>
          <div className="small" style={{ marginTop: 4 }}>
            <span className={`tag ${s6.all_passed ? "green" : "bad"}`}>门控通过 {s6.passed_count}/{s6.total_gates}</span>
            <span style={{ marginLeft: 6 }}>流转状态：<strong>{s6.status}</strong></span>
          </div>
          <div className="small muted" style={{ marginTop: 4, fontSize: 11 }}>{s6.next_action}</div>
        </div>
      </div>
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
  const [splits, setSplits] = useState<SplitWindowSpec[]>(DEFAULT_SPLIT_SPECS.map((s) => ({ ...s })));

  const updateSplitDate = (name: "train" | "valid" | "test", field: "start" | "end", value: string) => {
    setSplits((prev) => prev.map((s) => (s.name === name ? { ...s, [field]: value } : s)));
  };
  const resetDefaultSplits = () => setSplits(DEFAULT_SPLIT_SPECS.map((s) => ({ ...s })));
  const splitErr = checkSplitsError(splits);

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
    if (splitErr) { setError(splitErr); return; }
    setBusy("ablation"); setError("");
    try {
      const { job_id } = await api.quant.ablation({ factor_set: factorSet, model_type: modelType, topk, n_drop: nDrop, signal_ema_span: emaSpan, splits });
      const j = await waitJob(job_id, setJob);
      if (j.status !== "done") setError(j.error ?? "消融实验失败");
      else load();
    } catch (e) { setError((e as Error).message); }
    setBusy("");
  };

  const runEvolve = async () => {
    if (splitErr) { setError(splitErr); return; }
    setBusy("evolve"); setError("");
    try {
      const { job_id } = await api.quant.evolve(1, { factor_set: factorSet, model_type: modelType, topk, n_drop: nDrop, signal_ema_span: emaSpan, splits });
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

              {/* 可变 Train / Valid / Test 时序切分配置（严格防跨期数据泄露） */}
              <div style={{ marginTop: 12, padding: 12, borderRadius: 8, background: "var(--panel-2)", border: splitErr ? "1px solid #ef4444" : "1px solid var(--border)" }}>
                <div className="title-row" style={{ flexWrap: "wrap", gap: 8, marginBottom: 8 }}>
                  <strong className="small">可变数据集切分区间（A 股沪深 300 动态成分股 · 基准 SH000300）</strong>
                  <span className={`tag ${splitErr ? "bad" : "green"}`}>
                    {splitErr ? splitErr : "严格时序隔离：Train < Valid < Test（进化阶段物理锁定 Test）"}
                  </span>
                  <button
                    type="button"
                    style={{ marginLeft: "auto", padding: "2px 10px", fontSize: 12 }}
                    onClick={resetDefaultSplits}
                    disabled={!!busy}
                  >
                    恢复默认区间
                  </button>
                </div>
                <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(230px, 1fr))", gap: 10 }}>
                  {([
                    { name: "train", title: "训练集 TRAIN（模型拟合 + 5日缓冲）", tag: "blue" },
                    { name: "valid", title: "验证集 VALID（诊断与六道门控）", tag: "purple" },
                    { name: "test", title: "测试集 TEST（锁定样本外终测）", tag: "green" },
                  ] as const).map((meta) => {
                    const sp = splits.find((s) => s.name === meta.name)!;
                    return (
                      <div key={meta.name} style={{ padding: 8, borderRadius: 6, background: "var(--panel)", border: "1px solid var(--border)" }}>
                        <div className="small" style={{ fontWeight: 600, marginBottom: 6 }}>
                          <span className={`tag ${meta.tag}`} style={{ marginRight: 6 }}>{meta.name.toUpperCase()}</span>
                          {meta.title}
                        </div>
                        <div style={{ display: "grid", gridTemplateColumns: "1fr auto 1fr", alignItems: "center", gap: 6 }}>
                          <input
                            type="date"
                            value={sp.start}
                            onChange={(e) => updateSplitDate(meta.name, "start", e.target.value)}
                            disabled={!!busy}
                            style={{ width: "100%", fontSize: 12 }}
                          />
                          <span className="small muted">~</span>
                          <input
                            type="date"
                            value={sp.end}
                            onChange={(e) => updateSplitDate(meta.name, "end", e.target.value)}
                            disabled={!!busy}
                            style={{ width: "100%", fontSize: 12 }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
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

                  {/* 每次回测专属解析：本系统生成策略 vs 不用系统纯基线策略对比 */}
                  <StrategyComparisonCard abl={latestAbl} activeFactors={ov.active_asset} />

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

                      {/* 每次自进化专属纪实：RSI / AutoResearch 6 步挖因子逻辑追踪 */}
                      <MiningTraceCard run={selectedRun} />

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
                          <strong>严格 OOS Test 终端验证（{selectedRun.locked_test.cand.start} ~ {selectedRun.locked_test.cand.end} · 只读一次）：</strong>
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
