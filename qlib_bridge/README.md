# AlphaTrace × Qlib 融合说明与课程复现指南

## 1. 学术诚实与开源声明（课程要求第 1 页）

本项目在开源多智能体投研基座 **`zhengyan-agent`（已重构升级为 AlphaTrace）** 之上进行深度扩展与课程专项二次开发。小组独立完成的核心增量模块如下：
1. **切入点 2（多智能体风控掩码 → Qlib 约束回测与消融）**：实现 [signals.py](../src/advisor/quant/signals.py) 导出严格 PIT（`as_of <= trade_date`）红蓝对抗风控掩码与案例辩论摘要，实现 [ablation.py](../src/advisor/quant/ablation.py) 对比 `纯量化基线` vs `AlphaTrace 红蓝风控` vs `S4 进化因子融合` 的 Train / Valid / Test 全周期指标。
2. **切入点 4（S4 AutoResearch 受控因子自进化引擎）**：构建 [expressions.py](../src/advisor/quant/expressions.py)（AST 因果安全解析器，物理禁止 `Ref(x, -k)` 未来函数）与 [autoresearch.py](../src/advisor/quant/autoresearch.py)（Valid 集诊断 → 因子猜想生成 → Train/Valid 回测 → 6 道量化硬门控 → 人工审批发布/一键回滚 → 锁定 OOS Test 终端验证）。
3. **进程解耦桥接层**：通过 [engine.py](../src/advisor/quant/engine.py) 与 `qlib_bridge/run_qlib.py` 将 `pyqlib` 隔离在独立虚拟环境中，同时内置零依赖因果 A 股模拟器确保助教离线无网络即可 100% 复现主结果。

---

## 2. 助教一键复现指令（开箱即用模式）

无需下载大型 Qlib 数据包，主环境直接启动即可运行完整消融与 S4 AutoResearch：

```bash
# 1. 运行完整自动化测试（含 Qlib 表达式安全检查、消融对比、S4 进化六道门控与 API 冒烟）
.venv/bin/python -m pytest -q

# 2. 导出 AlphaTrace 档案严格 PIT 风控信号
.venv/bin/python -m advisor.cli quant export-signals

# 3. 执行切入点 2 消融实验（输出 RankIC / 年化收益 / 夏普 / 回撤 / 换手率 & reports/qlib_ablation_*.md）
.venv/bin/python -m advisor.cli quant ablation

# 4. 执行一轮切入点 4（S4 AutoResearch，仅在 Train/Valid 上进化，严格锁定 Test）
.venv/bin/python -m advisor.cli quant evolve
```

---

## 3. 接入真实 `pyqlib` + 中国 A 股数据目录（可选进阶）

由于 `pyqlib` 与较新的 `pandas>=3 / numpy>=2` 存在兼容性冲突，请在独立目录创建 Python 3.10 虚拟环境：

```bash
uv venv ~/.venvs/qlib-env --python 3.10
~/.venvs/qlib-env/bin/pip install -r qlib_bridge/requirements-qlib.txt

# 下载 Qlib 官方 A 股日频包至 ~/.qlib/qlib_data/cn_data 后，在 .env 中设置：
# QLIB_PYTHON=/Users/<you>/.venvs/qlib-env/bin/python
# QLIB_DATA_DIR=/Users/<you>/.qlib/qlib_data/cn_data
```

设置完成后，`QuantLab` 与 `run_ablation` 会自动切换为 `qlib_subprocess` 引擎执行真实 `pyqlib` 回测。
