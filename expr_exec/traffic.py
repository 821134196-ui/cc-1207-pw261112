"""确定性流量生成：固定随机种子，保证各策略跑的是同一批输入。"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .executor import Request

# 表达式目录：前 4 个为热点（高频），后 2 个为冷表达式
HOT_EXPRS = [
    "(a + b) * 2 - c / 3",
    "round((price * qty) * (1 - discount), 2)",
    "if score > 60 then clamp(score + bonus, 0, 100) else 0",
    "max(a, b, c) - min(a, b, c)",
]
COLD_EXPRS = [
    "not (flag and status == 1)",
    "abs(x - y) % 7 + round(z)",
]
CATALOG = HOT_EXPRS + COLD_EXPRS

# 权重：热点合计 80%，冷表达式合计 20%
WEIGHTS = [0.27, 0.25, 0.16, 0.12, 0.10, 0.10]

VAR_DOMAIN = {
    "a": (0, 100), "b": (0, 100), "c": (1, 60),
    "price": (1, 200), "qty": (1, 20), "discount": (0.0, 0.5),
    "score": (0, 100), "bonus": (0, 20),
    "x": (-50, 50), "y": (-50, 50), "z": (0, 20),
    "flag": None, "status": (0, 2),
}


def sample_variables(rng: random.Random) -> dict:
    variables = {}
    for name, domain in VAR_DOMAIN.items():
        if domain is None:
            variables[name] = rng.choice([True, False])
        else:
            lo, hi = domain
            if isinstance(hi, float) or name == "discount":
                variables[name] = round(rng.uniform(lo, hi), 3)
            else:
                variables[name] = rng.randint(lo, hi)
    return variables


@dataclass
class TrafficConfig:
    n_requests: int = 48
    arrival_gap: float = 2.0          # 固定到达间隔（让并发关系可解释）
    arrival_jitter: float = 0.4       # 小抖动
    budget: float = 60.0
    seed: int = 20261201
    cancel_fraction: float = 0.0
    cancel_delay: float = 8.0         # 到达后多久取消（短于多数编译耗时）
    tight_budget_fraction: float = 0.0
    tight_budget: float = 12.0


def generate(config: TrafficConfig, *, force_sources: list[str] | None = None) -> list[Request]:
    rng = random.Random(config.seed)
    requests = []
    arrival = 0.0
    for rid in range(config.n_requests):
        source = force_sources[rid] if force_sources else rng.choices(CATALOG, WEIGHTS, k=1)[0]
        variables = sample_variables(rng)
        arrival += config.arrival_gap + rng.uniform(-config.arrival_jitter, config.arrival_jitter)
        budget = config.budget
        if rng.random() < config.tight_budget_fraction:
            budget = config.tight_budget
        cancel_at = None
        if rng.random() < config.cancel_fraction:
            cancel_at = arrival + config.cancel_delay
        requests.append(
            Request(rid=rid, source=source, variables=variables,
                    budget=budget, arrival=round(arrival, 3),
                    cancel_at=cancel_at)
        )
    return requests


def make_batch(n: int, source: str, *, seed: int = 7, budget: float = 120.0) -> list[Request]:
    """同表达式、不同变量的批量输入，用于解释/编译结果逐条对照。"""
    rng = random.Random(seed)
    return [
        Request(
            rid=i, source=source, variables=sample_variables(rng),
            budget=budget, arrival=float(i),
        )
        for i in range(n)
    ]
