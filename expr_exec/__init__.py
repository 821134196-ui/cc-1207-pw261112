"""表达式执行器模拟工程。

模块划分：
- semantics/ast_nodes/lexer/parser : 表达式语言定义
- rules                            : 带版本的函数参数规则注册表
- interpreter/compiler/cache       : 解释执行 / 本地编译 / 编译产物缓存
- vtime                            : 确定性虚拟时间事件循环
- executor                         : 混合执行器（预算、热度、单飞入口、取消）
- traffic/sim                      : 同批输入生成与策略对照
"""

__all__ = [
    "ExprError",
    "Registry",
    "builtin_registry",
    "Interpreter",
    "Executor",
    "Compiler",
    "ArtifactCache",
    "VirtualLoop",
]
