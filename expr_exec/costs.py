"""模拟成本模型（全部以虚拟时间单位计）。

解释执行随表达式节点数线性增长；编译成本远大于一次解释，但编译后的
本地执行显著更便宜。编译成本按 AST 复杂度缩放，便于对照不同表达式。
"""

from __future__ import annotations

from .ast_nodes import analyze
from .parser import parse

# 每节点解释成本 / 编译后执行成本 / 每节点编译成本
INTERP_UNIT = 1.0
NATIVE_UNIT = 0.12
COMPILE_UNIT = 3.0
COMPILE_FIXED = 6.0
# 缓存查找（键哈希 + 版本比对）的固定小额开销
CACHE_LOOKUP_COST = 0.05


def expression_stats(source: str) -> tuple[int, frozenset]:
    return analyze(parse(source))


def interpret_cost(node_count: int) -> float:
    return INTERP_UNIT * node_count


def native_cost(node_count: int) -> float:
    return NATIVE_UNIT * node_count


def compile_cost(node_count: int) -> float:
    return COMPILE_FIXED + COMPILE_UNIT * node_count
