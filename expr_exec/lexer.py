"""手写词法分析器，输出 (kind, value) token 流。"""

from __future__ import annotations

from .semantics import ExprError

KEYWORDS = {"true", "false", "null", "and", "or", "not", "if", "then", "else"}
PUNCT_2 = {"<=", ">=", "==", "!="}
PUNCT_1 = set("+-*/%<>(),")


def tokenize(source: str) -> list[tuple[str, object]]:
    tokens: list[tuple[str, object]] = []
    i, n = 0, len(source)

    while i < n:
        ch = source[i]

        if ch.isspace():
            i += 1
            continue

        # 标识符 / 关键字
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (source[j].isalnum() or source[j] == "_"):
                j += 1
            word = source[i:j]
            tokens.append((word if word in KEYWORDS else "IDENT", word))
            i = j
            continue

        # 数字（仅支持非负字面量；负数由一元 '-' 表达）
        if ch.isdigit() or (ch == "." and i + 1 < n and source[i + 1].isdigit()):
            j = i + 1
            dot = ch == "."
            while j < n and (source[j].isdigit() or (source[j] == "." and not dot)):
                if source[j] == ".":
                    dot = True
                j += 1
            text = source[i:j]
            tokens.append(("NUMBER", float(text) if dot else int(text)))
            i = j
            continue

        # 双字符运算符
        if i + 1 < n and source[i : i + 2] in PUNCT_2:
            tokens.append((source[i : i + 2], source[i : i + 2]))
            i += 2
            continue

        if ch in PUNCT_1:
            tokens.append((ch, ch))
            i += 1
            continue

        raise ExprError(f"unexpected character {ch!r} at position {i}")

    tokens.append(("EOF", None))
    return tokens
