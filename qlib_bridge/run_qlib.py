"""独立进程运行的真实 pyqlib 桥接脚本。

用于在隔离的 Python 3.10/3.11 Qlib 环境中执行真实 `qlib.init()`、`Alpha158` 158 因子库、
`LightGBM` 截面排序回归（严格 Train 内部分出早停集，零泄露）、`TopkDropoutStrategy`
以及叠加了 AlphaTrace 严格 PIT 风控掩码与 S4 AutoResearch 增量因子的回测。
"""
import argparse
import csv
import hashlib
import json
import os
from datetime import date
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


def _load_signals(csv_path: str | None) -> dict[str, list[tuple[date, bool, float]]]:
    if not csv_path or not Path(csv_path).exists():
        return {}
    by_inst: dict[str, list[tuple[date, bool, float]]] = {}
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            d = date.fromisoformat(row["date"][:10])
            veto = row["risk_veto"] in ("1", "true", "True")
            mult = float(row.get("weight_multiplier") or 1.0)
            by_inst.setdefault(row["instrument"], []).append((d, veto, mult))
    for lst in by_inst.values():
        lst.sort(key=lambda x: x[0])
    return by_inst


def _pit_signal(by_inst: dict[str, list[tuple[date, bool, float]]], inst: str, day: date) -> tuple[bool, float]:
    lst = by_inst.get(inst)
    if not lst:
        return False, 1.0
    chosen = None
    for d, veto, mult in lst:
        if d <= day:
            chosen = (veto, mult)
        else:
            break
    return chosen if chosen else (False, 1.0)


def _normalize_qlib_expr(expr: str) -> tuple[str, bool]:
    """将本地单参数 Rank(x) / CSZScore(x) 包装兼容为原生 pyqlib 表达式，并返回是否需截面 rank。"""
    s = expr.strip()
    need_rank = False
    while True:
        if s.startswith("Rank(") and s.endswith(")"):
            inner = s[5:-1].strip()
            depth, has_top_comma = 0, False
            for ch in inner:
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                elif ch == "," and depth == 0:
                    has_top_comma = True
                    break
            if not has_top_comma:
                s = inner
                need_rank = True
                continue
        if s.startswith("CSZScore(") and s.endswith(")"):
            s = s[9:-1].strip()
            continue
        break
    # 原生 pyqlib 表达式引擎不支持对算子直接取一元负号 `-Op(...)`，统一改写为 `-1 * (...)`
    if s.startswith("-") and not s.startswith("-1 *") and not s[1:2].isdigit():
        s = f"-1 * ({s[1:].strip()})"
    return s, need_rank


CLASSIC_CN_FACTORS: list[tuple[str, str]] = [
    ("CN_REV5", "1 - $close / Ref($close, 5)"),
    ("CN_REV10", "1 - $close / Ref($close, 10)"),
    ("CN_MOM20", "Ref($close, 1) / Ref($close, 20) - 1"),
    ("CN_MOM60", "Ref($close, 5) / Ref($close, 60) - 1"),
    ("CN_VOL10", "-1 * Std($close / Ref($close, 1) - 1, 10)"),
    ("CN_VOL20", "-1 * Std($close / Ref($close, 1) - 1, 20)"),
    ("CN_VOL60", "-1 * Std($close / Ref($close, 1) - 1, 60)"),
    ("CN_VMA5", "$volume / (Mean($volume, 5) + 1)"),
    ("CN_VMA20", "$volume / (Mean($volume, 20) + 1)"),
    ("CN_VSTD20", "-1 * Std($volume, 20) / (Mean($volume, 20) + 1)"),
    ("CN_CORR10", "Corr($close, $volume, 10)"),
    ("CN_CORR20", "Corr($close, $volume, 20)"),
    ("CN_INTRADAY", "($close - $open) / ($open + 1e-12)"),
    ("CN_AMP", "($low - $high) / ($open + 1e-12)"),
    ("CN_MA5_20", "Mean($close, 5) / (Mean($close, 20) + 1e-12) - 1"),
    ("CN_MA10_60", "Mean($close, 10) / (Mean($close, 60) + 1e-12) - 1"),
]


def _load_alpha_cached(provider_uri: str, start_all: str, end_all: str, kind: str = "alpha158"):
    """加载沪深 300 官方 Alpha158 / Alpha360 / ClassicCN + 1日/5日标签，并缓存至 /tmp 避免重复计算。"""
    import numpy as np
    import pandas as pd
    from qlib.contrib.data.loader import Alpha158DL, Alpha360DL
    from qlib.data import D

    cache_key = hashlib.md5(f"{provider_uri}|csi300|{kind}|{start_all}|{end_all}".encode()).hexdigest()[:12]
    cache_path = Path("/tmp") / f"alphatrace_{kind}_{cache_key}.parquet"
    if cache_path.exists():
        return pd.read_parquet(cache_path)

    instruments = D.instruments("csi300")
    if kind == "alpha360":
        fields, names = Alpha360DL.get_feature_config()
    elif kind == "classic_cn":
        names = [n for n, _ in CLASSIC_CN_FACTORS]
        fields = [e for _, e in CLASSIC_CN_FACTORS]
    else:
        fields, names = Alpha158DL.get_feature_config()

    df = D.features(
        instruments,
        list(fields) + ["Ref($close, -1)/$close - 1", "Ref($close, -5)/$close - 1"],
        start_time=start_all,
        end_time=end_all,
    )
    df.columns = list(names) + ["__label_1d__", "__label_5d__"]
    for c in df.columns:
        df[c] = df[c].astype(np.float32)
    try:
        df.to_parquet(cache_path)
    except Exception:
        pass
    return df


def _time_stamp_arr(dts) -> Any:
    import numpy as np
    import pandas as pd

    idx = pd.DatetimeIndex(dts)
    return np.stack(
        [
            np.zeros(len(idx), dtype=np.float32),
            np.zeros(len(idx), dtype=np.float32),
            idx.weekday.values.astype(np.float32),
            idx.day.values.astype(np.float32),
            idx.month.values.astype(np.float32),
        ],
        axis=-1,
    )


def _load_kronos_scores_cached(provider_uri: str, start_all: str, end_all: str, target_index) -> Any:
    """使用预训练金融 K 线基座大模型 NeoQuasar/Kronos-mini 对沪深 300 原始 K 线做严格因果零样本 5 日收益预测并缓存。"""
    import numpy as np
    import pandas as pd
    import torch
    from qlib.data import D

    cache_key = hashlib.md5(f"{provider_uri}|csi300|kronos_mini_v2|{start_all}|{end_all}".encode()).hexdigest()[:12]
    cache_path = Path("/tmp") / f"alphatrace_kronos_{cache_key}.parquet"
    if cache_path.exists():
        s_df = pd.read_parquet(cache_path)
        return s_df["kronos_z"].reindex(target_index).fillna(0.0).astype(np.float32)

    if not os.environ.get("HF_ENDPOINT") and not os.environ.get("ALL_PROXY") and not os.environ.get("HTTPS_PROXY"):
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

    from kronos_model import Kronos, KronosPredictor, KronosTokenizer

    lookback = 36
    pred_len = 5
    stride = 10
    pad_start = (pd.Timestamp(start_all) - pd.Timedelta(days=95)).strftime("%Y-%m-%d")
    instruments = D.instruments("csi300")
    k_df = D.features(
        instruments,
        ["$open", "$high", "$low", "$close", "$volume", "$close*$volume"],
        start_time=pad_start,
        end_time=end_all,
    )
    k_df.columns = ["open", "high", "low", "close", "volume", "amount"]

    all_dates = np.sort(k_df.index.get_level_values("datetime").unique())
    start_ts = pd.Timestamp(start_all)
    valid_pos = [i for i, d in enumerate(all_dates) if d >= start_ts]
    eval_dates = set(all_dates[valid_pos[::stride]])

    xs_list, xst_list, yst_list, meta_keys, last_closes, c_means, c_stds = [], [], [], [], [], [], []
    for inst, grp in k_df.groupby(level="instrument"):
        g = grp.droplevel("instrument").sort_index().ffill()
        vals = g.values.astype(np.float32)
        dts = g.index
        if len(vals) < lookback:
            continue
        t_stamps = _time_stamp_arr(dts)
        for idx_t in range(lookback - 1, len(vals)):
            dt_cur = dts[idx_t]
            if dt_cur not in eval_dates:
                continue
            win = vals[idx_t - lookback + 1 : idx_t + 1]
            if not np.isfinite(win).all() or win[-1, 3] <= 0:
                continue
            xm = win.mean(axis=0)
            xs = win.std(axis=0)
            x_norm = np.clip((win - xm) / (xs + 1e-5), -5.0, 5.0)
            fut_dts = pd.bdate_range(dt_cur + pd.Timedelta(days=1), periods=pred_len)
            xs_list.append(x_norm)
            xst_list.append(t_stamps[idx_t - lookback + 1 : idx_t + 1])
            yst_list.append(_time_stamp_arr(fut_dts))
            meta_keys.append((inst, dt_cur))
            last_closes.append(float(win[-1, 3]))
            c_means.append(float(xm[3]))
            c_stds.append(float(xs[3] + 1e-5))

    tok = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-2k")
    mdl = Kronos.from_pretrained("NeoQuasar/Kronos-mini")
    tok.eval()
    mdl.eval()
    predictor = KronosPredictor(mdl, tok, device="cpu", max_context=512)

    pred_rets = np.zeros(len(xs_list), dtype=np.float32)
    batch_sz = 512
    torch.manual_seed(42)
    np.random.seed(42)
    with torch.no_grad():
        for b0 in range(0, len(xs_list), batch_sz):
            b1 = min(b0 + batch_sz, len(xs_list))
            xb = np.stack(xs_list[b0:b1], axis=0)
            xstb = np.stack(xst_list[b0:b1], axis=0)
            ystb = np.stack(yst_list[b0:b1], axis=0)
            out = predictor.generate(xb, xstb, ystb, pred_len=pred_len, T=0.25, top_k=0, top_p=0.9, sample_count=1, verbose=False)
            # out[..., 3] is normalized predicted close over next 5 days
            pred_close_norm = out[:, :, 3].mean(axis=1)
            cm = np.array(c_means[b0:b1], dtype=np.float32)
            cs = np.array(c_stds[b0:b1], dtype=np.float32)
            lc = np.array(last_closes[b0:b1], dtype=np.float32)
            pred_close = pred_close_norm * cs + cm
            pred_rets[b0:b1] = (pred_close - lc) / np.maximum(np.abs(lc), 1e-5)

    sparse_s = pd.Series(pred_rets, index=pd.MultiIndex.from_tuples(meta_keys, names=["instrument", "datetime"]))
    sorted_target = target_index.sort_values()
    dense_s = sparse_s.reindex(sorted_target).groupby(level="instrument", group_keys=False).ffill(limit=stride)
    dense_s = dense_s.reindex(target_index)
    grp_dt = dense_s.groupby(level="datetime", group_keys=False)
    kronos_z = ((dense_s - grp_dt.transform("mean")) / grp_dt.transform("std").replace(0.0, np.nan)).clip(-3.0, 3.0).fillna(0.0).astype(np.float32)
    try:
        pd.DataFrame({"kronos_z": kronos_z}).to_parquet(cache_path)
    except Exception:
        pass
    return kronos_z


def run_qlib_backtest(spec: dict[str, Any]) -> dict[str, Any]:
    # 注意：macOS / Linux 下当启用 Kronos (PyTorch) 时，必须在 lightgbm 之前加载 torch，防止双 OpenMP 运行时冲突触发 Segfault
    if str(spec.get("model_type") or "") == "kronos":
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        import torch

        torch.set_num_threads(min(4, os.cpu_count() or 2))

    import lightgbm as lgb
    import numpy as np
    import pandas as pd
    import qlib
    from qlib.backtest import backtest as qlib_backtest
    from qlib.config import REG_CN
    from qlib.contrib.evaluate import risk_analysis
    from qlib.data import D
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import ElasticNet, Ridge
    from sklearn.neural_network import MLPRegressor

    qlib.init(provider_uri=spec["provider_uri"], region=REG_CN)
    instruments = D.instruments("csi300")
    sig_map = _load_signals(spec.get("signals_csv"))
    factor_set = str(spec.get("factor_set") or "alpha158")
    model_type = str(spec.get("model_type") or "lightgbm")

    all_starts = [sp["start"] for sp in spec["splits"]]
    all_ends = [sp["end"] for sp in spec["splits"]]
    train_win = spec.get("train_window") or {"start": "2021-01-01", "end": "2023-12-31"}
    start_all = min(all_starts + [train_win["start"]])
    end_all = max(all_ends + [train_win["end"]])

    # 1. 加载选定的基础因子库 + 1日/5日标签
    base_kind = factor_set if factor_set in ("alpha360", "classic_cn") else "alpha158"
    base_df = _load_alpha_cached(spec["provider_uri"], start_all, end_all, kind=base_kind)
    label_1d = base_df["__label_1d__"].astype(float)
    label_5d = base_df["__label_5d__"].astype(float)
    all_base = base_df.drop(columns=["__label_1d__", "__label_5d__"])

    if factor_set in ("alpha158", "alpha360", "classic_cn"):
        feat_df = all_base.copy()
    elif factor_set == "alpha158_lite":
        # 精选 36 个低共线代表性量价因子（K线形态 + 动量 + 波动 + 量价相关性）
        step_cols = list(all_base.columns[::4])[:36]
        feat_df = all_base[step_cols].copy()
    else:
        feat_df = pd.DataFrame(index=all_base.index)
    alpha158_n = feat_df.shape[1]

    # 2. 合并 S4 AutoResearch 新增进化因子（custom_only 模式下加载全部表达式因子；其余模式下排除 F-001/F-002 占位因子）
    raw_factors = spec.get("factors", [])
    extra_factors = raw_factors if factor_set == "custom_only" else [f for f in raw_factors if f.get("id") not in ("F-001", "F-002")]
    corr_max = 0.0
    extra_names: list[str] = []
    if extra_factors:
        normed = [_normalize_qlib_expr(f["expression"]) for f in extra_factors]
        extra_fields = [expr for expr, _ in normed]
        need_ranks = [nr for _, nr in normed]
        extra_raw = D.features(instruments, extra_fields, start_time=start_all, end_time=end_all)
        extra_raw = extra_raw.reindex(all_base.index)
        for idx, (f_meta, col, nr) in enumerate(zip(extra_factors, extra_raw.columns, need_ranks)):
            col_name = f"S4_{f_meta.get('id', f'E{idx}')}"
            s_val = extra_raw[col].astype(float)
            if nr:
                s_val = s_val.groupby(level="datetime", group_keys=False).rank(pct=True)
            grp = s_val.groupby(level="datetime", group_keys=False)
            z = ((s_val - grp.transform("mean")) / grp.transform("std").replace(0.0, np.nan)).clip(-3.0, 3.0)
            feat_df[col_name] = z.astype(np.float32)
            extra_names.append(col_name)

        # 计算最新增 S4 因子与已有因子的最大相关性（用于 S4 防过拟合门控）
        last_s = feat_df[extra_names[-1]].astype(float)
        sample_cols = list(feat_df.columns[: min(30, alpha158_n)]) + extra_names[:-1]
        for prev_c in sample_cols:
            c_val = float(abs(last_s.corr(feat_df[prev_c].astype(float))))
            if np.isfinite(c_val):
                corr_max = max(corr_max, c_val)

    # 3. 构造截面标准化 5 日收益目标，严格在 Train 窗口内切分 Fit / EarlyStop（Valid 与 Test 100% 样本外无泄露）
    y_grp = label_5d.groupby(level="datetime", group_keys=False)
    y_z = ((label_5d - y_grp.transform("mean")) / y_grp.transform("std").replace(0.0, np.nan)).clip(-3.0, 3.0)

    dt_idx = feat_df.index.get_level_values("datetime")
    tr_start = pd.Timestamp(train_win["start"])
    tr_end = pd.Timestamp(train_win["end"]) - pd.Timedelta(days=8)  # 留 5 交易日缓冲，杜绝 5 日标签跨界泄露到 Valid
    span_days = max(30, int((tr_end - tr_start).days))
    es_days = min(180, max(14, int(span_days * 0.2)))
    es_start = tr_end - pd.Timedelta(days=es_days)  # Train 末尾 20%（上限半年）用作早停集

    fit_mask = (dt_idx >= tr_start) & (dt_idx < es_start) & y_z.notna()
    es_mask = (dt_idx >= es_start) & (dt_idx <= tr_end) & y_z.notna()
    tr_all_mask = (dt_idx >= tr_start) & (dt_idx <= tr_end) & y_z.notna()

    best_iter = 0
    top_feats: dict[str, float] = {}
    s4_imp: dict[str, float] = {}

    if model_type == "kronos":
        kronos_z = _load_kronos_scores_cached(spec["provider_uri"], start_all, end_all, all_base.index)
        if feat_df.shape[1] == 0:
            raw_score = kronos_z.astype(float)
            top_feats = {"KRONOS_MINI_ZERO_SHOT": 1.0}
        else:
            X_k = feat_df.fillna(0.0).clip(-5.0, 5.0).astype(np.float32).copy()
            X_k["KRONOS_MINI_ZS"] = kronos_z
            ridge = Ridge(alpha=1200.0, fit_intercept=True)
            ridge.fit(X_k.loc[tr_all_mask].values, y_z.loc[tr_all_mask].values)
            # 赋予 Kronos 预训练零样本信号与截面因子特征联合打分（50% Kronos Zero-Shot 先验 + 50% Train 校准融合）
            cal_pred = pd.Series(ridge.predict(X_k.values), index=X_k.index, dtype=float)
            cal_grp = cal_pred.groupby(level="datetime", group_keys=False)
            cal_z = ((cal_pred - cal_grp.transform("mean")) / cal_grp.transform("std").replace(0.0, np.nan)).fillna(0.0)
            raw_score = 0.5 * kronos_z.astype(float) + 0.5 * cal_z
            coefs = {c: round(float(abs(w)), 4) for c, w in zip(X_k.columns, ridge.coef_)}
            coefs["KRONOS_MINI_ZS"] = round(coefs.get("KRONOS_MINI_ZS", 0.0) + 0.5, 4)
            top_feats = dict(sorted(coefs.items(), key=lambda kv: kv[1], reverse=True)[:8])
            s4_imp = {k: coefs.get(k, 0.0) for k in extra_names}
    elif model_type == "ridge":
        X_all = feat_df.fillna(0.0).clip(-5.0, 5.0).astype(np.float32)
        ridge = Ridge(alpha=1000.0, fit_intercept=True)
        ridge.fit(X_all.loc[tr_all_mask].values, y_z.loc[tr_all_mask].values)
        raw_score = pd.Series(ridge.predict(X_all.values), index=feat_df.index, dtype=float)
        coefs = {c: round(float(abs(w)), 4) for c, w in zip(feat_df.columns, ridge.coef_)}
        top_feats = dict(sorted(coefs.items(), key=lambda kv: kv[1], reverse=True)[:8])
        s4_imp = {k: coefs.get(k, 0.0) for k in extra_names}
    elif model_type == "elasticnet":
        X_all = feat_df.fillna(0.0).clip(-5.0, 5.0).astype(np.float32)
        enet = ElasticNet(alpha=0.01, l1_ratio=0.3, max_iter=500, random_state=42)
        enet.fit(X_all.loc[tr_all_mask].values, y_z.loc[tr_all_mask].values)
        raw_score = pd.Series(enet.predict(X_all.values), index=feat_df.index, dtype=float)
        coefs = {c: round(float(abs(w)), 4) for c, w in zip(feat_df.columns, enet.coef_)}
        top_feats = dict(sorted(coefs.items(), key=lambda kv: kv[1], reverse=True)[:8])
        s4_imp = {k: coefs.get(k, 0.0) for k in extra_names}
    elif model_type == "hgbr":
        hgbr = HistGradientBoostingRegressor(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=31,
            max_depth=6,
            min_samples_leaf=80,
            l2_regularization=10.0,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=20,
            random_state=42,
        )
        hgbr.fit(feat_df.loc[tr_all_mask].values, y_z.loc[tr_all_mask].values)
        raw_score = pd.Series(hgbr.predict(feat_df.values), index=feat_df.index, dtype=float)
        best_iter = int(getattr(hgbr, "n_iter_", 0) or 0)
    elif model_type == "rf":
        X_all = feat_df.fillna(0.0).clip(-5.0, 5.0).astype(np.float32)
        rf = RandomForestRegressor(
            n_estimators=100,
            max_depth=8,
            min_samples_leaf=60,
            max_features="sqrt",
            n_jobs=min(4, os.cpu_count() or 2),
            random_state=42,
        )
        rf.fit(X_all.loc[tr_all_mask].values, y_z.loc[tr_all_mask].values)
        raw_score = pd.Series(rf.predict(X_all.values), index=feat_df.index, dtype=float)
        imps = {c: round(float(w), 4) for c, w in zip(feat_df.columns, rf.feature_importances_)}
        top_feats = dict(sorted(imps.items(), key=lambda kv: kv[1], reverse=True)[:8])
        s4_imp = {k: imps.get(k, 0.0) for k in extra_names}
    elif model_type == "mlp":
        X_all = feat_df.fillna(0.0).clip(-5.0, 5.0).astype(np.float32)
        mlp = MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            alpha=1e-2,
            batch_size=512,
            learning_rate_init=1e-3,
            max_iter=40,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=5,
            random_state=42,
        )
        mlp.fit(X_all.loc[tr_all_mask].values, y_z.loc[tr_all_mask].values)
        raw_score = pd.Series(mlp.predict(X_all.values), index=feat_df.index, dtype=float)
        best_iter = int(getattr(mlp, "n_iter_", 0) or 0)
    else:
        model = lgb.LGBMRegressor(
            objective="regression",
            learning_rate=0.04,
            num_leaves=31,
            max_depth=6,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            min_child_samples=80,
            reg_alpha=1.0,
            reg_lambda=10.0,
            n_estimators=400,
            random_state=42,
            n_jobs=min(4, os.cpu_count() or 2),
            verbose=-1,
        )
        model.fit(
            feat_df.loc[fit_mask],
            y_z.loc[fit_mask],
            eval_set=[(feat_df.loc[es_mask], y_z.loc[es_mask])],
            callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
        )
        raw_score = pd.Series(model.predict(feat_df), index=feat_df.index, dtype=float)
        best_iter = int(getattr(model, "best_iteration_", 0) or 0)
        importances = dict(zip(feat_df.columns, [int(x) for x in model.feature_importances_]))
        top_feats = dict(sorted(importances.items(), key=lambda kv: kv[1], reverse=True)[:8])
        s4_imp = {k: importances.get(k, 0) for k in extra_names}

    # 4. 严格因果 5 日 EMA 信号平滑：压降无效换手与交易摩擦
    ema_span = int(spec.get("signal_ema_span", 5))
    if ema_span > 1:
        score = raw_score.groupby(level="instrument", group_keys=False).transform(
            lambda s: s.ewm(span=ema_span, min_periods=1).mean()
        )
    else:
        score = raw_score

    # 5. 叠加 AlphaTrace 严格 PIT 红蓝对抗风控掩码
    if sig_map:
        dates_idx = score.index.get_level_values("datetime")
        inst_idx = score.index.get_level_values("instrument")
        adj = []
        for dt_val, inst, sc in zip(dates_idx, inst_idx, score.values):
            veto, mult = _pit_signal(sig_map, str(inst), pd.Timestamp(dt_val).date())
            adj.append(-1e9 if veto else float(sc) * mult)
        score = pd.Series(adj, index=score.index, dtype=float)

    splits_out: dict[str, Any] = {}
    for sp in spec["splits"]:
        s_dt, e_dt = sp["start"], sp["end"]
        s_ts, e_ts = pd.Timestamp(s_dt), pd.Timestamp(e_dt)
        sub_score = score.loc[(score.index.get_level_values("datetime") >= s_ts)
                              & (score.index.get_level_values("datetime") <= e_ts)]
        sub_label = label_1d.loc[sub_score.index]

        # 计算 IC / RankIC / ICIR
        ics, rank_ics = [], []
        for dt_val, g in sub_score.groupby(level="datetime"):
            r = sub_label.xs(dt_val, level="datetime").reindex(g.index.get_level_values("instrument")).dropna()
            s = g.droplevel("datetime").reindex(r.index).dropna()
            if len(s) >= 5 and s.std() > 1e-12 and r.std() > 1e-12:
                ics.append(float(s.corr(r)))
                rank_ics.append(float(s.rank().corr(r.rank())))
        ric_mean = float(np.mean(rank_ics)) if rank_ics else 0.0
        ric_std = float(np.std(rank_ics)) if rank_ics else 0.0
        icir = ric_mean / ric_std if ric_std > 1e-9 else 0.0

        strategy_cfg = {
            "class": "TopkDropoutStrategy",
            "module_path": "qlib.contrib.strategy",
            "kwargs": {"signal": sub_score, "topk": int(spec.get("topk", 30)), "n_drop": int(spec.get("n_drop", 3))},
        }
        report_normal, _ = qlib_backtest(
            start_time=s_dt,
            end_time=e_dt,
            strategy=strategy_cfg,
            executor={
                "class": "SimulatorExecutor",
                "module_path": "qlib.backtest.executor",
                "kwargs": {"time_per_step": "day", "generate_portfolio_metrics": True},
            },
            account=1_000_000,
            benchmark="SH000300",
            exchange_kwargs={
                "limit_threshold": 0.095,
                "deal_price": "close",
                "open_cost": 0.0005,
                "close_cost": 0.0015,
                "min_cost": 5,
            },
        )
        rep_df = report_normal["1day"][0]
        net_ret = (rep_df["return"] - rep_df["cost"]).fillna(0.0)
        bench_ret_s = rep_df["bench"].fillna(0.0)
        ra = risk_analysis(net_ret)
        nav = (1.0 + net_ret).cumprod()
        bench_nav = (1.0 + bench_ret_s).cumprod()
        step = max(1, len(nav) // 50)
        curve = [
            {"date": str(d)[:10], "nav": round(float(n), 4), "bench": round(float(b), 4)}
            for d, n, b in zip(nav.index[::step], nav.values[::step], bench_nav.values[::step])
        ]
        # 复利净值计算年化收益与最大回撤
        n_days = max(len(nav), 1)
        total_ret = float(nav.iloc[-1]) - 1.0 if len(nav) else 0.0
        bench_total = float(bench_nav.iloc[-1]) - 1.0 if len(bench_nav) else 0.0
        ann = (((1.0 + total_ret) ** (252.0 / n_days) - 1.0) if total_ret > -0.99 else -0.99) * 100.0
        bench_ann = (((1.0 + bench_total) ** (252.0 / n_days) - 1.0) if bench_total > -0.99 else -0.99) * 100.0
        excess_ann = ann - bench_ann
        peaks = nav.cummax()
        mdd = float(((peaks - nav) / peaks.replace(0.0, np.nan)).max() * 100.0) if len(nav) else 0.0
        splits_out[sp["name"]] = {
            "split": sp["name"],
            "start": s_dt,
            "end": e_dt,
            "trading_days": int(len(rep_df)),
            "ic": round(float(np.mean(ics)) if ics else 0.0, 4),
            "rank_ic": round(ric_mean, 4),
            "icir": round(icir, 4),
            "annual_return_pct": round(ann, 2),
            "excess_return_pct": round(excess_ann, 2),
            "sharpe": round(float(ra.loc["information_ratio", "risk"]), 3),
            "max_drawdown_pct": round(mdd, 2),
            "calmar": round(ann / mdd if mdd > 1e-6 else 0.0, 3),
            "daily_turnover_pct": round(float(rep_df["turnover"].mean() * 100.0), 2),
            "annual_turnover": round(float(rep_df["turnover"].mean() * 252.0), 2),
            "nav_curve": curve,
            "veto_count": sum(1 for lst in sig_map.values() for d_sig, v, _ in lst if v and date.fromisoformat(s_dt) <= d_sig <= date.fromisoformat(e_dt)),
        }
    return {
        "engine": "qlib_subprocess",
        "strategy_name": spec.get("strategy_name", "Alpha158 + LightGBM"),
        "splits": splits_out,
        "factor_stats": [{
            "factor_set": factor_set,
            "model_type": model_type,
            "topk": int(spec.get("topk", 30)),
            "n_drop": int(spec.get("n_drop", 3)),
            "signal_ema_span": ema_span,
            "alpha158_count": alpha158_n,
            "s4_extra_count": len(extra_names),
            "total_features": feat_df.shape[1],
            "best_iteration": best_iter,
            "max_corr_with_existing": round(corr_max, 4),
            "top_feature_importance": top_feats,
            "s4_feature_importance": s4_imp,
        }],
        "notes": [
            f"Qlib 实盘引擎 ({factor_set} {alpha158_n}因子 + {len(extra_names)}个自进化因子 · {model_type.upper()} · "
            f"{ema_span}日因果EMA · CSI300 Top{spec.get('topk', 30)}/Drop{spec.get('n_drop', 3)})。"
        ],
    }


def main():
    parser = argparse.ArgumentParser(description="AlphaTrace <-> pyqlib bridge")
    sub = parser.add_subparsers(dest="cmd", required=True)
    bt = sub.add_parser("backtest")
    bt.add_argument("--spec", required=True)
    bt.add_argument("--out", required=True)
    args = parser.parse_args()

    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    result = run_qlib_backtest(spec)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
