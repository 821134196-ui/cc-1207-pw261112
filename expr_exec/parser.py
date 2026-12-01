"""递归下降解析器：表达式 -> 逻辑 -> 比较 -> 加减 -> 乘除 -> 一元 -> 原子。"""

from __future__ import annotations

from . import ast_nodes as ast
from .lexer import tokenize
from .semantics import ExprError


class Parser:
    def __init__(self, source: str):
        self.tokens = tokenize(source)
        self.pos = 0

    # ---- 工具 ----
    @property
    def kind(self) -> str:
        return self.tokens[self.pos][0]

    def take(self) -> tuple[str, object]:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def expect(self, kind: str):
        if self.kind != kind:
            _, value = self.tokens[self.pos]
            raise ExprError(f"expected {kind!r}, got {value!r}")
        return self.take()

    # ---- 文法 ----
    def parse(self):
        node = self._logical()
        if self.kind != "EOF":
            raise ExprError(f"trailing tokens after expression: {self.tokens[self.pos][1]!r}")
        return node

    def _logical(self):
        node = self._comparison()
        while self.kind in ("and", "or"):
            op = self.take()[1]
            right = self._comparison()
            node = ast.Logical(op, node, right)
        return node

    def _comparison(self):
        node = self._additive()
        while self.kind in ("<", "<=", ">", ">=", "==", "!="):
            op = self.take()[1]
            right = self._additive()
            node = ast.Binary(op, node, right)
        return node

    def _additive(self):
        node = self._multiplicative()
        while self.kind in ("+", "-"):
            op = self.take()[1]
            right = self._multiplicative()
            node = ast.Binary(op, node, right)
        return node

    def _multiplicative(self):
        node = self._unary()
        while self.kind in ("*", "/", "%"):
            op = self.take()[1]
            right = self._unary()
            node = ast.Binary(op, node, right)
        return node

    def _unary(self):
        if self.kind in ("-", "not"):
            op = self.take()[1]
            return ast.Unary(op, self._unary())
        return self._primary()

    def _primary(self):
        kind = self.kind

        if kind == "NUMBER":
            return ast.Literal(self.take()[1])
        if kind == "true":
            self.take()
            return ast.Literal(True)
        if kind == "false":
            self.take()
            return ast.Literal(False)
        if kind == "null":
            self.take()
            return ast.Literal(None)
        if kind == "IDENT":
            name = self.take()[1]
            # 函数调用
            if self.kind == "(":
                self.take()
                args = []
                if self.kind != ")":
                    args.append(self._logical())
                    while self.kind == ",":
                        self.take()
                        args.append(self._logical())
                self.expect(")")
                return ast.Call(name, tuple(args))
            return ast.Var(name)
        if kind == "(":
            self.take()
            node = self._logical()
            self.expect(")")
            return node
        if kind == "if":
            self.take()
            cond = self._logical()
            self.expect("then")
            then = self._logical()
            self.expect("else")
            els = self._logical()
            return ast.IfExpr(cond, then, els)

        raise ExprError(f"unexpected token {self.take()[1]!r}")


# sexpr -> AST 的解析缓存（同一表达式只解析一次）
_PARSE_CACHE: dict[str, object] = {}


def parse(source: str):
    if source not in _PARSE_CACHE:
        _PARSE_CACHE[source] = Parser(source).parse()
    return _PARSE_CACHE[source]
