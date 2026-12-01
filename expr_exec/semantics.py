"""语言级错误与严格语义算子。

解释器与编译器共用同一套算子，保证两条执行路径的结果、
错误类型与错误消息逐字节一致（编译产物只是把调用内联化）。
名字使用单下划线前缀，避免类方法内的双下划线名称改写。
"""

from __future__ import annotations


class ExprError(Exception):
    """表达式求值期错误（类型错误、除零、未知变量/函数、规则校验失败）。"""


def _num(value, what: str):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ExprError(f"{what} expects number, got {value!r}")
    return value


def _bool(value, what: str):
    if not isinstance(value, bool):
        raise ExprError(f"{what} expects bool, got {value!r}")
    return value


# ---- 算术 ----
def op_add(a, b):
    return _num(a, "left operand of +") + _num(b, "right operand of +")


def op_sub(a, b):
    return _num(a, "left operand of -") - _num(b, "right operand of -")


def op_mul(a, b):
    return _num(a, "left operand of *") * _num(b, "right operand of *")


def op_div(a, b):
    _num(a, "left operand of /")
    _num(b, "right operand of /")
    if b == 0:
        raise ExprError("division by zero")
    return a / b


def op_mod(a, b):
    _num(a, "left operand of %")
    _num(b, "right operand of %")
    if b == 0:
        raise ExprError("modulo by zero")
    return a % b


def op_neg(a):
    return -_num(a, "operand of unary -")


# ---- 比较 / 逻辑 ----
def op_lt(a, b):
    return _num(a, "left operand of <") < _num(b, "right operand of <")


def op_le(a, b):
    return _num(a, "left operand of <=") <= _num(b, "right operand of <=")


def op_gt(a, b):
    return _num(a, "left operand of >") > _num(b, "right operand of >")


def op_ge(a, b):
    return _num(a, "left operand of >=") >= _num(b, "right operand of >=")


def op_eq(a, b):
    return a == b


def op_ne(a, b):
    return a != b


def op_not(a):
    return not _bool(a, "operand of not")


def op_bool(a):
    return _bool(a, "condition")


# 供生成代码注入的全部名字
RUNTIME_HELPERS = {
    "op_add": op_add,
    "op_sub": op_sub,
    "op_mul": op_mul,
    "op_div": op_div,
    "op_mod": op_mod,
    "op_neg": op_neg,
    "op_lt": op_lt,
    "op_le": op_le,
    "op_gt": op_gt,
    "op_ge": op_ge,
    "op_eq": op_eq,
    "op_ne": op_ne,
    "op_not": op_not,
    "op_bool": op_bool,
}
