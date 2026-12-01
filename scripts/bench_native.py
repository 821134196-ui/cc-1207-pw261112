#!/usr/bin/env python3
"""真实 wall-clock 微基准：树走解释 vs 编译为本地程序的单次求值开销。

与虚拟时间模拟不同，这里测量真实 Python 执行耗时，验证成本模型的
方向假设（编译产物内联了节点分发，单位求值显著更快），并给出编译
本身的一次性成本。运行：python3 -I scripts/bench_native.py
"""

import os
import sys
import timeit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from expr_exec.compiler import Compiler  # noqa: E402
from expr_exec.interpreter import Interpreter  # noqa: E402
from expr_exec.parser import parse  # noqa: E402
from expr_exec.rules import builtin_registry  # noqa: E402

EXPRESSIONS = [
    "(a + b) * 2 - c / 3",
    "round((price * qty) * (1 - discount), 2)",
    "if score > 60 then clamp(score + bonus, 0, 100) else 0",
    "max(a, b, c) - min(a, b, c)",
    "abs(x - y) % 7 + round(z)",
]

VARIABLES = dict(
    a=12, b=7, c=4, price=19.9, qty=3, discount=0.15,
    score=72, bonus=8, x=-30, y=17, z=2.5,
    flag=True, status=1,
)

REPEAT_EVAL = 20_000


def main():
    registry = builtin_registry()
    interp = Interpreter(registry)
    compiler = Compiler(registry)

    print(f"每表达式求值 {REPEAT_EVAL:,} 次，取总耗时(ms)与单次均值(µs)\n")
    header = f"{'表达式':<48}{'解释(ms)':>10}{'本地(ms)':>10}{'加速比':>8}{'编译(µs)':>10}"
    print(header)
    print("-" * len(header))

    ratios = []
    for source in EXPRESSIONS:
        node = parse(source)
        artifact = compiler.compile(node, node.sexpr())

        # 正确性先行
        assert interp.eval(node, VARIABLES) == artifact(VARIABLES, registry)

        t_interp = timeit.timeit(lambda: interp.eval(node, VARIABLES),
                                 number=REPEAT_EVAL)
        t_native = timeit.timeit(lambda artifact=artifact:
                                 artifact(VARIABLES, registry),
                                 number=REPEAT_EVAL)
        t_compile = timeit.timeit(
            lambda: compiler.compile(node, node.sexpr()), number=200
        ) / 200

        ratio = t_interp / t_native
        ratios.append(ratio)
        print(f"{source:<48}{t_interp * 1e3:>10.1f}{t_native * 1e3:>10.1f}"
              f"{ratio:>7.2f}x{t_compile * 1e6:>9.0f}")

    print("-" * len(header))
    print(f"平均加速比 {sum(ratios) / len(ratios):.2f}x；"
          f"编译是一次性成本，热点表达式重复求值后即可摊薄。")
    print("\n结论：本地程序路径省去 AST 节点分发与 isinstance 分支，"
          "单位求值稳定快于解释路径；")
    print("这正是虚拟时间模型中 NATIVE_UNIT < INTERP_UNIT 的现实依据。")


if __name__ == "__main__":
    main()
