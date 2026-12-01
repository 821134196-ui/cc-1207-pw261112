"""带版本号的函数参数规则注册表。

每个函数的参数规则是不可变的 ParamRule 元组；修改规则（改默认值、
取值范围、类型、新增参数等）会让该函数的规则版本号 +1。编译产物在
缓存键中固化所依赖函数的版本号，规则变化后旧产物即不可复用。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable

from .semantics import ExprError

_MISSING = object()
MISSING = _MISSING


@dataclass(frozen=True)
class ParamRule:
    name: str
    type: str = "any"            # "number" | "bool" | "any"
    default: Any = _MISSING      # MISSING 表示必填
    min: float | None = None
    max: float | None = None
    variadic: bool = False


@dataclass(frozen=True)
class FunctionRule:
    name: str
    params: tuple[ParamRule, ...]
    impl: Callable[..., Any]


def _check_type(value, expected: str, param: str):
    if expected == "number" and (isinstance(value, bool) or not isinstance(value, (int, float))):
        raise ExprError(f"parameter {param!r} expects number, got {value!r}")
    if expected == "bool" and not isinstance(value, bool):
        raise ExprError(f"parameter {param!r} expects bool, got {value!r}")


class Registry:
    def __init__(self):
        self._rules: dict[str, FunctionRule] = {}
        self._versions: dict[str, int] = {}

    # ---- 注册 ----
    def register(self, rule: FunctionRule):
        self._rules[rule.name] = rule
        self._versions[rule.name] = 1

    def has(self, name: str) -> bool:
        return name in self._rules

    def rule(self, name: str) -> FunctionRule:
        if name not in self._rules:
            raise ExprError(f"unknown function {name!r}")
        return self._rules[name]

    def version(self, name: str) -> int:
        return self._versions[name]

    def versions(self, names) -> dict[str, int]:
        return {n: self._versions[n] for n in names if n in self._versions}

    # ---- 规则演进（版本 +1，旧编译产物立刻失效）----
    def replace_param(self, fn_name: str, param_name: str, **changes) -> int:
        rule = self.rule(fn_name)
        new_params = tuple(
            replace(p, **changes) if p.name == param_name else p for p in rule.params
        )
        if new_params == rule.params:
            raise ValueError("replace_param produced no change")
        self._rules[fn_name] = FunctionRule(rule.name, new_params, rule.impl)
        self._versions[fn_name] += 1
        return self._versions[fn_name]

    def add_optional_param(self, fn_name: str, param: ParamRule) -> int:
        rule = self.rule(fn_name)
        if any(p.name == param.name for p in rule.params):
            raise ValueError(f"parameter {param.name!r} already exists")
        if param.default is _MISSING:
            raise ValueError("new parameter must be optional (have a default)")
        self._rules[fn_name] = FunctionRule(rule.name, rule.params + (param,), rule.impl)
        self._versions[fn_name] += 1
        return self._versions[fn_name]

    # ---- 按当前规则执行调用（解释器与新编译产物共用）----
    def call(self, fn_name: str, raw_args: tuple):
        rule = self.rule(fn_name)
        params = rule.params
        variadic = params and params[-1].variadic
        required = sum(1 for p in params if p.default is _MISSING)

        if not variadic and len(raw_args) > len(params):
            raise ExprError(f"function {fn_name!r} takes {len(params)} args, got {len(raw_args)}")
        if variadic and len(raw_args) < required:
            raise ExprError(f"function {fn_name!r} requires at least {required} arg(s), got {len(raw_args)}")
        fixed = params[:-1] if variadic else params
        if not variadic and len(raw_args) < required:
            raise ExprError(f"function {fn_name!r}: missing required parameter")

        values: list[Any] = []
        for i, param in enumerate(fixed):
            value = raw_args[i] if i < len(raw_args) else param.default
            if value is _MISSING:
                raise ExprError(f"function {fn_name!r}: missing required parameter {param.name!r}")
            _check_type(value, param.type, param.name)
            if param.min is not None and value < param.min:
                raise ExprError(f"parameter {param.name!r}={value!r} below min {param.min}")
            if param.max is not None and value > param.max:
                raise ExprError(f"parameter {param.name!r}={value!r} above max {param.max}")
            values.append(value)

        if variadic:
            var_param = params[-1]
            rest = list(raw_args[len(fixed):])
            for value in rest:
                _check_type(value, var_param.type, var_param.name)
            values.extend(rest)

        return rule.impl(*values)


# ---- 内置函数 ----
def _abs(x):
    return abs(x)


def _max(first, *rest):
    return max((first, *rest))


def _min(first, *rest):
    return min((first, *rest))


def _round(value, digits):
    return round(value, digits)


def _clamp(value, lo, hi):
    if lo > hi:
        raise ExprError("clamp: lo > hi")
    return min(max(value, lo), hi)


def builtin_registry() -> Registry:
    reg = Registry()
    reg.register(FunctionRule("abs", (ParamRule("x", "number"),), _abs))
    reg.register(
        FunctionRule(
            "max",
            (ParamRule("values", "number", variadic=True),),
            _max,
        )
    )
    reg.register(
        FunctionRule(
            "min",
            (ParamRule("values", "number", variadic=True),),
            _min,
        )
    )
    reg.register(
        FunctionRule(
            "round",
            (
                ParamRule("value", "number"),
                ParamRule("digits", "number", default=0, min=0, max=10),
            ),
            _round,
        )
    )
    reg.register(
        FunctionRule(
            "clamp",
            (
                ParamRule("value", "number"),
                ParamRule("lo", "number", default=0),
                ParamRule("hi", "number", default=100),
            ),
            _clamp,
        )
    )
    return reg
