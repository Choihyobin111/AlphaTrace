"""安全 Qlib 表达式 AST 解析与严格因果求值器（禁止负滞后前视、禁止 bfll、禁止 arbitrary eval）。"""
import ast
import re
from typing import Any

import numpy as np
import pandas as pd

ALLOWED_FIELDS = {
    "$close": "__f_close",
    "$open": "__f_open",
    "$high": "__f_high",
    "$low": "__f_low",
    "$volume": "__f_volume",
    "$vwap": "__f_vwap",
    "$factor": "__f_factor",
}
_FIELD_PATTERN = re.compile(r"\$(close|open|high|low|volume|vwap|factor)\b")

UNARY_FUNCS = {"Rank", "Abs", "Log", "Sign", "CSZScore"}
WINDOW_FUNCS = {"Ref", "Mean", "Std", "Max", "Min", "Delta", "Sum", "EMA"}
PAIR_WINDOW_FUNCS = {"Corr"}
ALL_FUNCS = UNARY_FUNCS | WINDOW_FUNCS | PAIR_WINDOW_FUNCS


def _rewrite_fields(expr: str) -> str:
    return _FIELD_PATTERN.sub(lambda m: f"__f_{m.group(1)}", expr.strip())


def validate_expression(expr: str) -> tuple[bool, str, dict[str, Any]]:
    """用 AST 静态审计 Qlib 表达式是否合法且严格因果，返回 (ok, detail, stats)。"""
    stats: dict[str, Any] = {"node_count": 0, "const_count": 0, "max_window": 0, "fields_used": []}
    raw = (expr or "").strip()
    if not raw:
        return False, "表达式不能为空", stats
    if re.search(r"\$[a-zA-Z_]+", raw):
        unknown = [m.group(0) for m in re.finditer(r"\$[a-zA-Z_]+", raw) if m.group(0) not in ALLOWED_FIELDS]
        if unknown:
            return False, f"包含不支持的行情字段：{', '.join(unknown)}", stats

    rewritten = _rewrite_fields(raw)
    try:
        tree = ast.parse(rewritten, mode="eval")
    except SyntaxError as e:
        return False, f"表达式语法错误：{e.msg}", stats

    valid_names = set(ALLOWED_FIELDS.values())
    fields_used: set[str] = set()

    def _walk(node: ast.AST) -> tuple[bool, str]:
        stats["node_count"] += 1
        if isinstance(node, ast.Expression):
            return _walk(node.body)
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float)) or isinstance(node.value, bool):
                return False, f"仅允许数值常量，不支持 {type(node.value).__name__}"
            stats["const_count"] += 1
            return True, ""
        if isinstance(node, ast.Name):
            if node.id not in valid_names:
                return False, f"未白名单授权的变量名：{node.id}"
            fields_used.add("$" + node.id.removeprefix("__f_"))
            return True, ""
        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, (ast.UAdd, ast.USub)):
                return False, f"不支持的一元运算符：{type(node.op).__name__}"
            return _walk(node.operand)
        if isinstance(node, ast.BinOp):
            if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
                return False, f"仅支持 + - * / 四则运算，不支持 {type(node.op).__name__}"
            ok1, msg1 = _walk(node.left)
            if not ok1:
                return False, msg1
            return _walk(node.right)
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in ALL_FUNCS:
                fn_name = getattr(node.func, "id", type(node.func).__name__)
                return False, f"未白名单授权的算子：{fn_name}"
            if node.keywords:
                return False, f"算子 {node.func.id} 不支持关键字参数"
            fn = node.func.id
            if fn in UNARY_FUNCS:
                if len(node.args) != 1:
                    return False, f"{fn} 需要 1 个参数，实际传入 {len(node.args)} 个"
                return _walk(node.args[0])
            if fn in WINDOW_FUNCS:
                if len(node.args) != 2:
                    return False, f"{fn} 需要 2 个参数，实际传入 {len(node.args)} 个"
                ok, msg = _walk(node.args[0])
                if not ok:
                    return False, msg
                return _check_window(fn, node.args[1], min_w=1)
            if len(node.args) != 3:
                return False, f"{fn} 需要 3 个参数，实际传入 {len(node.args)} 个"
            ok1, msg1 = _walk(node.args[0])
            if not ok1:
                return False, msg1
            ok2, msg2 = _walk(node.args[1])
            if not ok2:
                return False, msg2
            return _check_window(fn, node.args[2], min_w=2)
        return False, f"安全策略拦截非法 AST 节点：{type(node).__name__}"

    def _check_window(fn: str, arg: ast.AST, min_w: int) -> tuple[bool, str]:
        if isinstance(arg, ast.UnaryOp) and isinstance(arg.op, ast.USub):
            return False, f"检测到未来函数：{fn} 窗口禁止使用负数"
        if not isinstance(arg, ast.Constant) or not isinstance(arg.value, int) or isinstance(arg.value, bool):
            return False, f"{fn} 窗口参数必须是正整数常量"
        w = int(arg.value)
        if w < min_w or w > 250:
            return False, f"{fn} 窗口 {w} 超出安全区间 [{min_w}, 250]"
        stats["node_count"] += 1
        stats["max_window"] = max(stats["max_window"], w)
        return True, ""

    ok, detail = _walk(tree)
    stats["fields_used"] = sorted(fields_used)
    return ok, detail or "AST 因果安全校验通过", stats


def eval_expression(expr: str, panel: pd.DataFrame) -> pd.Series:
    """在 MultiIndex (date, instrument) 行情面板上严格因果地求值 Qlib 表达式。"""
    ok, msg, _ = validate_expression(expr)
    if not ok:
        raise ValueError(f"非法因子表达式：{msg}")

    work = panel.sort_index(level=["instrument", "date"])
    inst = work.index.get_level_values("instrument")
    dt = work.index.get_level_values("date")
    tree = ast.parse(_rewrite_fields(expr), mode="eval")

    def _to_series(val: Any) -> pd.Series:
        if isinstance(val, pd.Series):
            return val.astype(float)
        return pd.Series(float(val), index=work.index, dtype=float)

    def _eval(node: ast.AST) -> pd.Series | float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.Name):
            col = node.id.removeprefix("__f_")
            if col not in work.columns:
                if col == "factor":
                    return pd.Series(1.0, index=work.index, dtype=float)
                raise ValueError(f"面板缺少列 {col}")
            return work[col].astype(float)
        if isinstance(node, ast.UnaryOp):
            v = _eval(node.operand)
            return -v if isinstance(node.op, ast.USub) else +v
        if isinstance(node, ast.BinOp):
            left, right = _eval(node.left), _eval(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            r_s = _to_series(right).replace(0.0, np.nan) if isinstance(right, pd.Series) else (np.nan if right == 0 else right)
            return _to_series(left) / r_s
        if isinstance(node, ast.Call):
            fn = node.func.id
            if fn in UNARY_FUNCS:
                s = _to_series(_eval(node.args[0]))
                if fn == "Abs":
                    return s.abs()
                if fn == "Sign":
                    return np.sign(s)
                if fn == "Log":
                    return np.log(s.clip(lower=1e-8))
                if fn == "Rank":
                    return s.groupby(dt, group_keys=False).rank(pct=True)
                if fn == "CSZScore":
                    g = s.groupby(dt, group_keys=False)
                    mu = g.transform("mean")
                    sd = g.transform("std").replace(0.0, np.nan)
                    return ((s - mu) / sd).fillna(0.0)
            if fn in WINDOW_FUNCS:
                s = _to_series(_eval(node.args[0]))
                w = int(node.args[1].value)
                grp = s.groupby(inst, group_keys=False)
                if fn == "Ref":
                    return grp.shift(w)
                if fn == "Delta":
                    return s - grp.shift(w)
                if fn == "Mean":
                    return grp.rolling(w, min_periods=max(1, w // 2)).mean().droplevel(0) if isinstance(grp.rolling(w).mean().index, pd.MultiIndex) and len(grp.rolling(w).mean().index.names) > 2 else grp.transform(lambda x: x.rolling(w, min_periods=max(1, w // 2)).mean())
                if fn == "Std":
                    return grp.transform(lambda x: x.rolling(w, min_periods=max(2, w // 2)).std())
                if fn == "Max":
                    return grp.transform(lambda x: x.rolling(w, min_periods=max(1, w // 2)).max())
                if fn == "Min":
                    return grp.transform(lambda x: x.rolling(w, min_periods=max(1, w // 2)).min())
                if fn == "Sum":
                    return grp.transform(lambda x: x.rolling(w, min_periods=max(1, w // 2)).sum())
                if fn == "EMA":
                    return grp.transform(lambda x: x.ewm(span=w, adjust=False, min_periods=max(1, w // 2)).mean())
            if fn in PAIR_WINDOW_FUNCS:
                s1 = _to_series(_eval(node.args[0]))
                s2 = _to_series(_eval(node.args[1]))
                w = int(node.args[2].value)
                df_tmp = pd.DataFrame({"a": s1, "b": s2}, index=work.index)
                out = pd.Series(np.nan, index=work.index, dtype=float)
                for _, idx in df_tmp.groupby(inst).groups.items():
                    sub = df_tmp.loc[idx]
                    out.loc[idx] = sub["a"].rolling(w, min_periods=max(3, w // 2)).corr(sub["b"])
                return out
        raise ValueError("不支持的表达式求值路径")

    res = _to_series(_eval(tree)).replace([np.inf, -np.inf], np.nan)
    return res.reindex(panel.index)
