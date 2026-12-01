"""表达式语言与双执行路径的正确性测试。"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from expr_exec.compiler import Compiler, StaleArtifactError
from expr_exec.interpreter import Interpreter
from expr_exec.parser import parse
from expr_exec.rules import builtin_registry
from expr_exec.semantics import ExprError

VARS = dict(
    a=12, b=7, c=4, price=19.9, qty=3, discount=0.15,
    score=72, bonus=8, x=-30, y=17, z=2.5, flag=True, status=1,
)

EXPRESSIONS = [
    "(a + b) * 2 - c / 3",
    "round((price * qty) * (1 - discount), 2)",
    "if score > 60 then clamp(score + bonus, 0, 100) else 0",
    "max(a, b, c) - min(a, b, c)",
    "abs(x - y) % 7 + round(z)",
    "not (flag and status == 1)",
    "a < b or c >= 4",
    "if not flag then a else b + 1",
    "null == null",
    "-x + abs(y)",
]


class LanguageParityTest(unittest.TestCase):
    def setUp(self):
        self.registry = builtin_registry()
        self.interp = Interpreter(self.registry)
        self.compiler = Compiler(self.registry)

    def _both(self, source, variables=None):
        variables = VARS if variables is None else variables
        node = parse(source)
        artifact = self.compiler.compile(node, node.sexpr())
        return (
            self.interp.eval(node, variables),
            artifact(variables, self.registry),
        )

    def test_value_parity(self):
        for source in EXPRESSIONS:
            with self.subTest(source=source):
                left, right = self._both(source)
                self.assertEqual(left, right)
                self.assertEqual(type(left), type(right))

    def test_error_parity(self):
        cases = [
            ("a / (b - b)", VARS, "division by zero"),
            ("a % 0", VARS, "modulo by zero"),
            ("1 + true", VARS, "expects number"),
            ("not 5", VARS, "expects bool"),
            ("missing_var + 1", VARS, "unknown variable"),
            ("round(3.14, -1)", VARS, "below min"),
            ("clamp(5, 10, 0)", VARS, "lo > hi"),
            ("max()", VARS, "at least 1 arg"),
            ("unknown_fn(a)", VARS, "unknown function"),
        ]
        for source, variables, fragment in cases:
            with self.subTest(source=source):
                node = parse(source)
                with self.assertRaises(ExprError) as cm1:
                    self.interp.eval(node, variables)
                self.assertIn(fragment, str(cm1.exception))
                # 含未知函数的表达式在编译期就拒绝
                try:
                    artifact = self.compiler.compile(node, node.sexpr())
                except ExprError as e:
                    self.assertIn(fragment, str(e))
                    continue
                with self.assertRaises(ExprError) as cm2:
                    artifact(variables, self.registry)
                self.assertEqual(str(cm1.exception), str(cm2.exception))

    def test_short_circuit(self):
        # 短路：被跳过的除零不应触发
        self.assertEqual(self._both("true or (1 / 0)"), (True, True))
        self.assertEqual(self._both("false and (1 / 0)"), (False, False))

    def test_default_arguments(self):
        self.assertEqual(self._both("round(3.7)"), (4.0, 4.0))
        self.assertEqual(self._both("clamp(score)"), (72, 72))
        self.assertEqual(self._both("clamp(score, 80)"), (80, 80))


class RuleVersionTest(unittest.TestCase):
    def setUp(self):
        self.registry = builtin_registry()
        self.compiler = Compiler(self.registry)

    def test_stale_artifact_rejected(self):
        node = parse("clamp(score)")
        artifact = self.compiler.compile(node, node.sexpr())
        self.assertEqual(artifact({"score": 90}, self.registry), 90)

        self.registry.replace_param("clamp", "hi", default=50)
        with self.assertRaises(StaleArtifactError):
            artifact({"score": 90}, self.registry)

        # 重新编译后按新规则工作
        fresh = self.compiler.compile(node, node.sexpr())
        self.assertEqual(fresh({"score": 90}, self.registry), 50)

    def test_add_optional_param_bumps_version(self):
        from expr_exec.rules import ParamRule
        before = self.registry.version("round")
        self.registry.add_optional_param(
            "round", ParamRule("mode", "number", default=0)
        )
        self.assertEqual(self.registry.version("round"), before + 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
