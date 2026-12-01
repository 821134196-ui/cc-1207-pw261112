"""场景驱动：在虚拟时间上跑策略对照实验并汇总指标。"""

from __future__ import annotations

from dataclasses import dataclass

from . import costs
from .executor import (
    BUDGET_FALLBACK,
    CANCELLED,
    COMPILED,
    DEADLINE_MISS,
    HIT,
    Executor,
    Request,
)
from .interpreter import Interpreter
from .parser import parse
from .rules import builtin_registry
from .vtime import VirtualLoop, gather


@dataclass
class RunMetrics:
    policy: str
    requests: int = 0
    native: int = 0
    interpreted: int = 0
    cache_hits: int = 0
    compilations: int = 0
    recompilations: int = 0
    singleflight_merges: int = 0
    budget_fallbacks: int = 0
    cancelled: int = 0
    deadline_misses: int = 0
    errors: int = 0
    total_wait: float = 0.0
    max_wait: float = 0.0
    total_elapsed: float = 0.0
    total_cache_lookup_cost: float = 0.0
    total_interp_cost: float = 0.0
    total_native_cost: float = 0.0
    total_compile_cost: float = 0.0
    preload_cost: float = 0.0
    makespan: float = 0.0

    @property
    def avg_wait(self) -> float:
        return self.total_wait / self.requests if self.requests else 0.0

    @property
    def avg_elapsed(self) -> float:
        return self.total_elapsed / self.requests if self.requests else 0.0


async def _drive(loop: VirtualLoop, executor: Executor, requests: list[Request]):
    """按到达时间投放请求，并在 cancel_at 时刻外部取消。"""
    async def one(req: Request):
        await loop.sleep(req.arrival - loop.now)
        task = loop.create_task(executor.handle(req))
        if req.cancel_at is not None:
            loop.call_later(req.cancel_at - loop.now, task.cancel)
        return await task

    return await gather(loop, *(one(r) for r in requests))


def run_policy(policy: str, requests: list[Request], *, pool_capacity: int = 1,
               heat_threshold: int = 4, preload_sources=None,
               registry=None) -> tuple[RunMetrics, list, Executor]:
    registry = registry or builtin_registry()
    loop = VirtualLoop()
    executor = Executor(loop, registry, policy=policy,
                        pool_capacity=pool_capacity,
                        heat_threshold=heat_threshold)

    async def main():
        if preload_sources:
            await executor.preload(preload_sources)
        preload_cost = loop.now
        outcomes = await _drive(loop, executor, requests)
        return preload_cost, outcomes

    preload_cost, raw = loop.run_until_complete(main())
    outcomes = [o for _, o in raw]

    m = RunMetrics(policy=policy, requests=len(outcomes), preload_cost=preload_cost,
                   makespan=loop.now)
    for o in outcomes:
        if o.mode == "native":
            m.native += 1
        elif o.mode == "interpreted":
            m.interpreted += 1
        if o.kind == HIT:
            m.cache_hits += 1
        if o.kind == BUDGET_FALLBACK:
            m.budget_fallbacks += 1
        if o.kind == CANCELLED:
            m.cancelled += 1
        if o.kind == DEADLINE_MISS:
            m.deadline_misses += 1
        if o.error is not None:
            m.errors += 1
        m.total_wait += o.wait_time
        m.max_wait = max(m.max_wait, o.wait_time)
        m.total_elapsed += o.elapsed
        m.total_cache_lookup_cost += o.cache_lookups * costs.CACHE_LOOKUP_COST
        m.total_interp_cost += o.interp_cost if o.mode == "interpreted" else 0.0
        m.total_native_cost += o.native_cost if o.mode == "native" else 0.0
        # 编译成本只在实际发起编译的请求上计一次，共享等待者不重复累加
        if o.kind == COMPILED and not o.shared:
            m.total_compile_cost += o.compile_cost

    # 缓存与池的全局指标：实际编译次数以缓存层为准（共享请求不重复计数）
    m.compilations = executor.cache.compilations
    m.recompilations = executor.cache.recompilations
    m.singleflight_merges = executor.pool.singleflight_merges
    return m, outcomes, executor


# ---------------------------------------------------------------- 场景

def check_parity(requests: list[Request], registry=None) -> tuple[int, list]:
    """同批输入：解释结果 vs 编译结果逐条对照（含错误消息）。"""
    registry = registry or builtin_registry()
    interp = Interpreter(registry)
    loop = VirtualLoop()
    executor = Executor(loop, registry, policy="jit_blocking", heat_threshold=1)

    mismatches = []
    checked = 0
    for req in requests:
        node = parse(req.source)
        try:
            expected = interp.eval(node, req.variables)
            expected_err = None
        except Exception as e:
            expected, expected_err = None, str(e)

        out = loop.run_until_complete(executor.handle(req))
        if out.error is not None or expected_err is not None:
            ok = out.error == expected_err
        else:
            ok = out.result == expected and type(out.result) is type(expected)
        checked += 1
        if not ok:
            mismatches.append((req.rid, req.source, (expected, expected_err),
                               (out.result, out.error)))
    return checked, mismatches
