import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api";
import { PageHead } from "../components/Shell";
import { ROUTE_LABEL } from "../format";
import type { Meta } from "../types";

const LAYERS = [
  {
    tag: "第一层 · 基本面排雷（防守）",
    title: "多智能体红蓝对抗投研（Agent Teams）",
    desc: "由基本面、行业、估值、风险专家并行取证（AKShare 财报/行情、巨潮公告、联网检索），经反证官红蓝交叉质询、主席按证据裁决及 Decimal 确定性数值复算，输出带精确时点的结构化 PIT 风控指令（risk_veto / weight_multiplier）。",
    to: "/dossiers",
    go: "查看决策档案 →",
  },
  {
    tag: "第二层 · 量化选优（进攻）",
    title: "Qlib 实盘量化回测与消融引擎",
    desc: "基于沪深 300 动态成分股（无幸存者偏差，基准 SH000300），支持 Qlib 官方 Alpha158（158 因子）与自进化增量因子，配合 LightGBM / Ridge / MLP 截面打分、因果 EMA 平滑与 TopK/Drop 撮合（含 ±9.5% 涨跌停与双边费率）。",
    to: "/quant",
    go: "进入 Qlib 实验室 →",
  },
  {
    tag: "第三层 · 持续演进（进化）",
    title: "双闭环受控自进化（RSI + AutoResearch）",
    desc: "系统自进化（S1–S3）迭代外层经验库、路由参数与检索模板；因子自进化（S4）基于 Valid 痛点诊断与 Reflexion 反思记忆自动生成因果 Alpha 因子，经 AST 防未来函数审计与六道硬门控，审批发布后才解锁样本外 Test。",
    to: "/rsi",
    go: "进入自进化中心 →",
  },
];

const PIPELINE_STEPS = [
  { t: "多源取证与证据分级", d: "结构化财报/行情/巨潮公告定为 A 级事实源；权威网页全文快照定为 B 级线索；普通搜索结果定为 C 级，仅触发补证不直接入结论。" },
  { t: "多专家首轮隔离分析", d: "复杂或争议标的按需编排多位专家并行分析，首轮相互隔离避免群体从众偏差。" },
  { t: "红蓝质询与数值复算", d: "反证官逐条挑战假设与替代解释；Verifier 对关键财务比率与增速做 Decimal 同口径复算，站不住的主张被驳回。" },
  { t: "PIT 风控信号接入 Qlib", d: "严格按 as_of ≤ trade_date 导出风控掩码，在 Qlib 每日 TopK 选股中剔除高危争议标的，形成基本面量化（Quantamental）闭环。" },
  { t: "双闭环受控自进化", d: "沉淀投研坏案例迭代 S1–S3 资产，同时基于 Valid 集诊断迭代 S4 量化因子，全程六道门控、版本不可变且支持一键回滚。" },
];

const ROUTE_DESC: Record<string, { when: string; how: string }> = {
  quick: { when: "概念查询或单一事实核实", how: "快速响应，低预算检索，适合轻量问答" },
  standard: { when: "单只标的业绩复核与常规估值研究", how: "执行完整取证、数值复算与质量门控；若发现多处存疑或分歧自动升级为争议深研" },
  deep: { when: "存在重大基本面争议或高影响标的", how: "启用多专家并行取证 + 反证官红蓝对抗质询 + 主席按证据综合裁决" },
};

export default function System() {
  const [meta, setMeta] = useState<Meta | null>(null);
  useEffect(() => { api.meta().then(setMeta); }, []);
  if (!meta) return <div className="page muted">加载中…</div>;
  const ec = meta.expert_cfg;

  return (
    <>
      <PageHead
        title="系统架构与方法论"
        sub="AlphaTrace · 多智能体红蓝对抗 × Qlib 基本面量化 × 双闭环受控自进化框架"
        right={
          <div style={{ display: "flex", gap: 8 }}>
            <Link to="/quant" className="button primary">Qlib 量化实验室</Link>
            <Link to="/rsi" className="button">自进化中心</Link>
          </div>
        }
      />

      <div className="page">
        <section className="card">
          <h3 style={{ marginTop: 0 }}>三层基本面量化（Quantamental）总体架构</h3>
          <p className="muted small" style={{ marginTop: 4 }}>
            AlphaTrace 将传统量化选股的“横截面宽度与纪律”与多智能体深度投研的“基本面排雷深度”相结合，
            并通过受控双闭环实现系统能力与 Alpha 因子库的持续迭代。本系统仅用于量化研究与模拟验证，不执行实盘交易，不构成投资建议。
          </p>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))", gap: 12, marginTop: 12 }}>
            {LAYERS.map((l) => (
              <div key={l.title} style={{ padding: 14, borderRadius: 8, background: "var(--panel-2)", border: "1px solid var(--border)", display: "flex", flexDirection: "column", gap: 8 }}>
                <span className="tag blue" style={{ alignSelf: "flex-start" }}>{l.tag}</span>
                <strong style={{ fontSize: 15 }}>{l.title}</strong>
                <p className="small muted" style={{ margin: 0, flex: 1 }}>{l.desc}</p>
                <Link to={l.to} className="small" style={{ fontWeight: 600 }}>{l.go}</Link>
              </div>
            ))}
          </div>
        </section>

        <section className="card">
          <h3 style={{ marginTop: 0 }}>端到端研究与量化验证流程</h3>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(210px, 1fr))", gap: 10, marginTop: 10 }}>
            {PIPELINE_STEPS.map((s, i) => (
              <div key={s.t} style={{ padding: 12, borderRadius: 8, background: "var(--panel-2)", border: "1px solid var(--border)" }}>
                <div className="title-row"><span className="tag">步骤 0{i + 1}</span><strong className="small">{s.t}</strong></div>
                <p className="small muted" style={{ margin: "6px 0 0" }}>{s.d}</p>
              </div>
            ))}
          </div>
        </section>

        <section className="card">
          <h3 style={{ marginTop: 0 }}>双轴智能路由与预算控制</h3>
          <p className="muted small">系统依据问题复杂度与争议度自动匹配研究路径，并在预算上限内执行；标准研究若触发 {meta.routing.escalate_on?.min_disputed} 条以上存疑主张或 {meta.routing.escalate_on?.min_dissents} 条以上分歧，自动无损升级为争议深研。</p>
          <div className="card table" style={{ marginTop: 10, padding: 0 }}>
            <table>
              <thead><tr><th>路由模式</th><th>适用场景</th><th>执行机制</th><th>单次预算上限</th></tr></thead>
              <tbody>
                {Object.entries(meta.routes).filter(([k]) => k in ROUTE_DESC).map(([k, r]) => (
                  <tr key={k}>
                    <td><span className={`route-pill rt-${k}`}>{ROUTE_LABEL[k] ?? k}</span></td>
                    <td>{ROUTE_DESC[k].when}</td>
                    <td className="small">{ROUTE_DESC[k].how}</td>
                    <td className="small">搜索 {r.budget.search_calls ?? 0} 次 · 抓取 {r.budget.fetch_calls ?? 0} 篇 · 时限 {Math.round((r.budget.wall_clock_s ?? 0) / 60)} 分钟</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section className="card">
          <h3 style={{ marginTop: 0 }}>多专家红蓝对抗团队（Agent Teams）</h3>
          <p className="muted small">
            争议深研模式下按证据缺口编排最多 {ec.max_team} 位专业研究员并强制配备 1 位反证官；每位专家独立取证（搜索上限 {ec.search_per_expert} 次、抓取上限 {ec.fetch_per_expert} 篇）后进入 {ec.debate_rounds} 轮交叉质询与主席裁决。
          </p>
          <div className="card table" style={{ marginTop: 10, padding: 0 }}>
            <table>
              <thead><tr><th>角色</th><th>核心职责</th><th>硬性约束</th></tr></thead>
              <tbody>
                {meta.experts.map((e) => (
                  <tr key={e.key}><td><strong>{e.name}</strong></td><td>{e.mandate}</td><td className="small">{e.constraint}</td></tr>
                ))}
                <tr><td><strong>综合主席</strong></td><td>汇总全队证据与质询记录，裁决最终结论并显式保留未决分歧</td><td className="small">按证据等级裁决而非多数投票；被质询成立的主张严禁进入最终结论</td></tr>
              </tbody>
            </table>
          </div>
        </section>

        <section className="card">
          <h3 style={{ marginTop: 0 }}>防未来函数、零泄露与安全硬边界</h3>
          <div className="small">
            <ul style={{ margin: "6px 0 0", paddingLeft: 20, display: "flex", flexDirection: "column", gap: 6 }}>
              <li><strong>严格 PIT 时点隔离</strong>：财报、公告与多智能体风控掩码均按 <code>as_of ≤ trade_date</code> 生效，结合沪深 300 动态成分股避免幸存者偏差。</li>
              <li><strong>Train / Valid / Test 物理隔离</strong>：模型训练与早停严格限定在 Train（2021–2023，末端留 5 交易日缓冲防 5 日标签跨界），S4 因子进化严禁触碰 2025–2026 Test 测试集。</li>
              <li><strong>AST 语法树物理防未来函数</strong>：所有 LLM 生成的 Qlib 因子表达式均经过静态 AST 审计，物理拦截 <code>Ref(x, -k)</code> 等未来算子及超复杂过拟合公式。</li>
              <li><strong>六道门控与人工审批账本</strong>：无论是系统自进化（S1–S3）还是因子自进化（S4），均采用只追加不可变版本账本，须过六道门控并经人工审批方能发布，支持随时一键回滚。</li>
              <li><strong>权限与策略配置锁死</strong>：数据源白名单、预算限额、风控门控阈值由配置文件与纯代码执行，大模型无权越权修改。</li>
            </ul>
          </div>
        </section>
      </div>
    </>
  );
}
