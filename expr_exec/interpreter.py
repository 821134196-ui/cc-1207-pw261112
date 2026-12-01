"""树走解释器：每次求值都经过解析树与规则注册表。"""

from __future__ import annotations

from . import ast_nodes as ast
from .rules import Registry
from .semantics import (
    ExprError,
    op_add,
    op_bool,
    op_div,
    op_eq,
    op_ge,
    op_gt,
    op_le,
    op_lt,
    op_mod,
    op_mul,
    op_ne,
    op_neg,
    op_not,
    op_sub,
)

_BINOPS = {
    "+": op_add,
    "-": op_sub,
    "*": op_mul,
    "/": op_div,
    "%": op_mod,
    "<": op_lt,
    "<=": op_le,
    ">": op_gt,
    ">=": op_ge,
    "==": op_eq,
    "!=": op_ne,
}


class Interpreter:
    def __init__(self, registry: Registry):
        self.registry = registry

    def eval(self, node, variables: dict[str, object]):
        if isinstance(node, ast.Literal):
            return node.value

        if isinstance(node, ast.Var):
            if node.name not in variables:
                raise ExprError(f"unknown variable {node.name!r}")
            return variables[node.name]

        if isinstance(node, ast.Unary):
            value = self.eval(node.operand, variables)
            return op_neg(value) if node.op == "-" else op_not(value)

        if isinstance(node, ast.Binary):
            return _BINOPS[node.op](
                self.eval(node.left, variables),
                self.eval(node.right, variables),
            )

        if isinstance(node, ast.Logical):
            left = self.eval(node.left, variables)
            if node.op == "and":
                if not op_bool(left):
                    return left
                return self.eval(node.right, variables)
            # or
            if op_bool(left):
                return left
            return self.eval(node.right, variables)

        if isinstance(node, ast.IfExpr):
            cond = self.eval(node.cond, variables)
            branch = node.then if op_bool(cond) else node.els
            return self.eval(branch, variables)

        if isinstance(node, ast.Call):
            raw = tuple(self.eval(arg, variables) for arg in node.args)
            return self.registry.call(node.name, raw)

        raise TypeError(f"unknown AST node {node!r}")  # pragma: no cover
