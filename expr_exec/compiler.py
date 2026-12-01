"""本地编译器：把 AST 翻译为 Python 源码并 exec 成可调用对象。

生成的函数把调用内联为 Registry.call(...) 并在头部固化每个被调函数
的规则版本；执行前与注册表当前版本比对，版本漂移即拒绝复用，由缓存
层触发重编译。这是「本地程序」路径，省去了树走解释的节点分发开销。
"""

from __future__ import annotations

from . import ast_nodes as ast
from .ast_nodes import analyze
from .rules import Registry
from .semantics import ExprError, RUNTIME_HELPERS

# AST 运算符 -> 语义辅助函数名
_OP_HELPER = {
    "+": "op_add",
    "-": "op_sub",
    "*": "op_mul",
    "/": "op_div",
    "%": "op_mod",
    "<": "op_lt",
    "<=": "op_le",
    ">": "op_gt",
    ">=": "op_ge",
    "==": "op_eq",
    "!=": "op_ne",
}


def _require(variables: dict, name: str):
    if name not in variables:
        raise ExprError(f"unknown variable {name!r}")
    return variables[name]


class Compiler:
    def __init__(self, registry: Registry):
        self.registry = registry

    def compile(self, node, key: str):
        _, fn_names = analyze(node)
        # 固化规则版本：任何一个被调函数的参数规则变化都会使产物失效
        rule_versions = self.registry.versions(fn_names)
        unknown = [n for n in fn_names if not self.registry.has(n)]
        if unknown:
            raise ExprError(f"unknown function(s): {', '.join(sorted(unknown))}")

        body = self._gen(node, indent=2)
        version_repr = ", ".join(
            f"{n!r}: {v}" for n, v in sorted(rule_versions.items())
        )
        source = (
            f"# compiled expression key={key!r}\n"
            f"_RULE_VERSIONS = {{{version_repr}}}\n\n"
            f"def _evaluate(variables, _registry):\n"
            f"  current = _registry.versions(_RULE_VERSIONS.keys())\n"
            f"  if current != _RULE_VERSIONS:\n"
            f"    raise _StaleArtifactError(key={key!r},\n"
            f"        expected=_RULE_VERSIONS, actual=current)\n"
            f"  return {body}\n"
        )

        namespace = dict(RUNTIME_HELPERS)
        namespace["_require"] = _require
        namespace["_StaleArtifactError"] = StaleArtifactError
        exec(compile(source, f"<compiled:{key}>", "exec"), namespace)
        evaluate = namespace["_evaluate"]

        return Artifact(
            key=key,
            rule_versions=dict(rule_versions),
            source=source,
            evaluate=evaluate,
            fn_names=frozenset(fn_names),
        )

    # ---- 代码生成（表达式全内联，无语句缩进需求）----
    def _gen(self, node, indent: int = 0) -> str:
        if isinstance(node, ast.Literal):
            return repr(node.value)

        if isinstance(node, ast.Var):
            return f"_require(variables, {node.name!r})"

        if isinstance(node, ast.Unary):
            operand = self._gen(node.operand)
            return f"op_neg({operand})" if node.op == "-" else f"op_not({operand})"

        if isinstance(node, ast.Binary):
            return (
                f"{_OP_HELPER[node.op]}("
                f"{self._gen(node.left)}, {self._gen(node.right)})"
            )

        if isinstance(node, ast.Logical):
            left = self._gen(node.left)
            right = self._gen(node.right)
            if node.op == "and":
                return f"({right} if op_bool({left}) else {left})"
            return f"({left} if op_bool({left}) else {right})"

        if isinstance(node, ast.IfExpr):
            cond = self._gen(node.cond)
            then = self._gen(node.then)
            els = self._gen(node.els)
            return f"({then} if op_bool({cond}) else {els})"

        if isinstance(node, ast.Call):
            args = ", ".join(self._gen(a) for a in node.args)
            return f"_registry.call({node.name!r}, ({args}{',' if node.args and len(node.args) == 1 else ''}))"

        raise TypeError(f"unknown AST node {node!r}")  # pragma: no cover


class StaleArtifactError(ExprError):
    """编译产物固化的规则版本与注册表当前版本不一致。"""

    def __init__(self, key: str, expected: dict, actual: dict):
        super().__init__(
            f"stale artifact {key!r}: rule versions drifted "
            f"expected={expected} actual={actual}"
        )
        self.key = key
        self.expected = expected
        self.actual = actual


class Artifact:
    """一次成功编译的产物。"""

    def __init__(self, key, rule_versions, source, evaluate, fn_names):
        self.key = key
        self.rule_versions = rule_versions
        self.source = source
        self.evaluate = evaluate
        self.fn_names = fn_names
        self.birth = None  # 由缓存层填入（虚拟时间戳）

    def is_current(self, registry: Registry) -> bool:
        return registry.versions(self.fn_names) == self.rule_versions

    def __call__(self, variables: dict, registry: Registry):
        return self.evaluate(variables, registry)
