"""AST 节点定义、规范化序列化与结构分析。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Literal:
    value: Any  # float | int | bool | None

    def sexpr(self) -> str:
        if self.value is None:
            return "null"
        if self.value is True:
            return "true"
        if self.value is False:
            return "false"
        return repr(self.value)


@dataclass(frozen=True)
class Var:
    name: str

    def sexpr(self) -> str:
        return f"(var {self.name})"


@dataclass(frozen=True)
class Unary:
    op: str  # '-' | 'not'
    operand: Any

    def sexpr(self) -> str:
        return f"({self.op} {self.operand.sexpr()})"


@dataclass(frozen=True)
class Binary:
    op: str  # + - * / % < <= > >= == !=
    left: Any
    right: Any

    def sexpr(self) -> str:
        return f"({self.op} {self.left.sexpr()} {self.right.sexpr()})"


@dataclass(frozen=True)
class Logical:
    op: str  # 'and' | 'or'
    left: Any
    right: Any

    def sexpr(self) -> str:
        return f"({self.op} {self.left.sexpr()} {self.right.sexpr()})"


@dataclass(frozen=True)
class Call:
    name: str
    args: tuple

    def sexpr(self) -> str:
        inner = " ".join(a.sexpr() for a in self.args)
        return f"({self.name} {inner})" if inner else f"({self.name})"


@dataclass(frozen=True)
class IfExpr:
    cond: Any
    then: Any
    els: Any

    def sexpr(self) -> str:
        return f"(if {self.cond.sexpr()} {self.then.sexpr()} {self.els.sexpr()})"


def analyze(node) -> tuple[int, frozenset]:
    """返回 (节点数, 表达式引用到的函数名集合)。"""
    count = 1
    fns: set[str] = set()

    if isinstance(node, (Literal, Var)):
        pass
    elif isinstance(node, Unary):
        c, f = analyze(node.operand)
        count += c
        fns |= f
    elif isinstance(node, (Binary, Logical)):
        cl, fl = analyze(node.left)
        cr, fr = analyze(node.right)
        count += cl + cr
        fns |= fl | fr
    elif isinstance(node, Call):
        fns.add(node.name)
        for arg in node.args:
            c, f = analyze(arg)
            count += c
            fns |= f
    elif isinstance(node, IfExpr):
        for child in (node.cond, node.then, node.els):
            c, f = analyze(child)
            count += c
            fns |= f
    else:  # pragma: no cover - 防御性分支
        raise TypeError(f"unknown AST node {node!r}")

    return count, frozenset(fns)
