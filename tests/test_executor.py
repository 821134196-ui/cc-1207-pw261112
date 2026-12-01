"""执行器并发/预算/缓存语义测试（虚拟时间，确定性）。"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from expr_exec.executor import (
    BUDGET_FALLBACK,
    CANCELLED,
    COMPILED,
    HIT,
    INTERP,
    Executor,
)
from expr_exec.rules import builtin_registry
from expr_exec.traffic import make_batch
from expr_exec.vtime import VirtualLoop, gather

HOT = "(a + b) * 2 - c / 3"


class ExecutorTest(unittest.TestCase):
    def _executor(self, **kw):
        self.registry = builtin_registry()
        self.loop = VirtualLoop()
        return Executor(self.loop, self.registry, **kw)

    def _batch(self, n, source=HOT, **kw):
        reqs = make_batch(n, source, seed=kw.pop("seed", 1))
        for req in reqs:
            req.arrival = 0.0
            req.budget = kw.pop("budget", 400.0)
        return reqs

    def test_heat_threshold_then_cache_hits(self):
        ex = self._executor(policy="jit_blocking", heat_threshold=3)
        reqs = self._batch(6)
        outs = [self.loop.run_until_complete(ex.handle(r)) for r in reqs]
        kinds = [o.kind for o in outs]
        self.assertEqual(kinds[:2], [INTERP, INTERP])
        self.assertEqual(kinds[2], COMPILED)
        self.assertTrue(all(k == HIT for k in kinds[3:]))
        self.assertEqual(ex.cache.compilations, 1)

    def test_singleflight_one_compilation(self):
        ex = self._executor(policy="jit_blocking", pool_capacity=1,
                            heat_threshold=1)
        reqs = self._batch(6)

        async def run():
            tasks = [self.loop.create_task(ex.handle(r)) for r in reqs]
            return await gather(self.loop, *tasks)

        raw = self.loop.run_until_complete(run())
        self.assertEqual(ex.cache.compilations, 1)
        self.assertEqual(ex.pool.singleflight_merges, 5)
        shared = [o for _, o in raw if o.shared]
        leaders = [o for _, o in raw if o.kind == COMPILED and not o.shared]
        self.assertEqual(len(shared), 5)
        self.assertEqual(len(leaders), 1)

    def test_leader_cancel_releases_slot(self):
        ex = self._executor(policy="jit_blocking", pool_capacity=1,
                            heat_threshold=1)
        reqs = self._batch(4, seed=9)

        async def run():
            tasks = [self.loop.create_task(ex.handle(r)) for r in reqs]
            self.loop.call_later(10, tasks[0].cancel)
            return await gather(self.loop, *tasks)

        raw = self.loop.run_until_complete(run())
        kinds = [o.kind for _, o in raw]
        self.assertEqual(kinds.count(CANCELLED), 1)
        self.assertEqual(ex.pool.leader_aborts, 1)
        self.assertEqual(ex.pool.sem.free, 1)
        self.assertEqual(len(ex.cache), 0)

        # 槽位释放后新请求可以编译成功
        follow = self._batch(1, source="abs(x - y) % 7 + round(z)", seed=2)[0]
        follow.arrival = 100.0
        out = self.loop.run_until_complete(ex.handle(follow))
        self.assertEqual(out.kind, COMPILED)
        self.assertEqual(ex.pool.sem.free, 1)

    def test_waiter_cancel_does_not_leak(self):
        ex = self._executor(policy="jit_blocking", pool_capacity=1,
                            heat_threshold=1)
        reqs = self._batch(4, seed=9)

        async def run():
            tasks = [self.loop.create_task(ex.handle(r)) for r in reqs]
            self.loop.call_later(10, tasks[0].cancel)
            self.loop.call_later(12, tasks[1].cancel)
            return await gather(self.loop, *tasks)

        raw = self.loop.run_until_complete(run())
        # 所有任务都正常产出 Outcome，没有 CancelledError 穿透
        self.assertTrue(all(hasattr(o, "rid") for _, o in raw))
        self.assertEqual(sum(o.kind == CANCELLED for _, o in raw), 2)
        self.assertEqual(ex.pool.sem.free, 1)

    def test_budget_rejection_never_enters_pool(self):
        ex = self._executor(policy="jit_blocking", heat_threshold=1)
        req = self._batch(1, budget=12.0)[0]
        out = self.loop.run_until_complete(ex.handle(req))
        self.assertEqual(out.kind, BUDGET_FALLBACK)
        self.assertEqual(out.mode, "interpreted")
        self.assertEqual(out.wait_time, 0.0)
        self.assertEqual(ex.pool.budget_rejections, 1)
        self.assertEqual(ex.cache.compilations, 0)

    def test_rule_change_invalidates_cache(self):
        ex = self._executor(policy="jit_blocking", heat_threshold=1)
        reqs = self._batch(3, source="clamp(score)", seed=7)

        first = self.loop.run_until_complete(ex.handle(reqs[0]))
        self.assertEqual(first.kind, COMPILED)
        self.registry.replace_param("clamp", "hi", default=50)
        second = self.loop.run_until_complete(ex.handle(reqs[1]))
        self.assertEqual(second.kind, COMPILED)  # 失效后重编译
        self.assertEqual(ex.cache.stale_invalidations, 1)
        self.assertEqual(ex.cache.recompilations, 1)
        third = self.loop.run_until_complete(ex.handle(reqs[2]))
        self.assertEqual(third.kind, HIT)

    def test_aot_preload_zero_wait(self):
        ex = self._executor(policy="aot")
        self.loop.run_until_complete(ex.preload([HOT]))
        req = self._batch(1)[0]
        out = self.loop.run_until_complete(ex.handle(req))
        self.assertEqual(out.kind, HIT)
        self.assertEqual(out.wait_time, 0.0)

    def test_async_jit_never_blocks(self):
        ex = self._executor(policy="jit_async", heat_threshold=2)
        reqs = self._batch(5)
        outs = [self.loop.run_until_complete(ex.handle(r)) for r in reqs]
        # 所有请求都不等待编译（后台任务不阻塞请求路径）
        self.assertTrue(all(o.wait_time == 0.0 for o in outs))
        # 首个热点请求本身仍走解释；后台编译落地后，后续请求可能命中本地缓存
        self.assertEqual(outs[0].mode, "interpreted")
        self.assertTrue(all(o.mode in ("interpreted", "native") for o in outs))
        # 后台编译已被事件循环驱动完成并落地缓存
        self.assertGreaterEqual(ex.background_compiles, 1)
        self.assertGreaterEqual(ex.cache.compilations, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
