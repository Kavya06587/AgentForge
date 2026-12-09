"""Agent tools. The calculator uses a safe AST evaluator (never `eval`)."""
from __future__ import annotations

import ast
import operator as op
import re

_OPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
        ast.Pow: op.pow, ast.Mod: op.mod, ast.USub: op.neg, ast.UAdd: op.pos}


def safe_eval(expr: str) -> float:
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            if isinstance(n.op, ast.Pow) and abs(ev(n.right)) > 100:
                raise ValueError("exponent too large")
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        raise ValueError("unsupported expression")
    return ev(ast.parse(expr, mode="eval"))


def calculator(question: str) -> str:
    q = question.lower().replace("×", "*").replace("x", "*").replace("^", "**")
    m = re.search(r"(\d[\d\s.+\-*/()%]*\d|\d)", q)
    if not m:
        raise ValueError("no arithmetic found")
    expr = m.group(1).replace("%", "/100")
    result = safe_eval(expr)
    return f"{expr.strip()} = {round(result, 6):g}"
