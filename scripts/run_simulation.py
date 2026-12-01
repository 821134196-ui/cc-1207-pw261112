#!/usr/bin/env python3
"""表达式执行器模拟：场景演示与策略对照。

运行：python3 -I scripts/run_simulation.py
六个场景：
  1. 同批输入解释/编译结果逐条对照（正确性基线）
  2. 并发编译单飞共享（同表达式只编译一次）
  3. 函数参数规则变化 -> 旧产物失效 -> 重编译
  4. 查询取消并发（leader 取消 / waiter 取消 / 槽位释放）
  5. 请求预算约束（预算不足直接回退解释，不占入口）
  6. 提前编译(AOT) vs 热度编译(JIT) 的等待与缓存开销对照
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from expr_exec.executor import (  # noqa: E402
    BUDGET_FALLBACK,
    CANCELLED,
    COMPILED,
    HIT,
    Executor,
)
from expr_exec.interpreter import Interpreter  # noqa: E402
from expr_exec.parser import parse  # noqa: E402
from expr_exec.rules import builtin_registry  # noqa: E402
from expr_exec.sim import RunMetrics, run_policy  # noqa: E402
from expr_exec.traffic import (  # noqa: E402
    CATALOG,
    HOT_EXPRS,
    TrafficConfig,
    generate,
    make_batch,
)
from expr_exec.vtime import VirtualLoop, gather  # noqa: E402

LINE = "=" * 78


def section(title: str):
    print(f"\n{LINE}\n{title}\n{LINE}")


def show_metrics(m: RunMetrics):
    print(f"  策略={m.policy:<12} 请求数={m.requests}  模拟总时长={m.makespan:.1f}")
    print(f"  执行路径: 本地编译执行={m.native}  解释执行={m.interpreted}  "
          f"缓存命中={m.cache_hits}  实际编译次数={m.compilations}  重编译={m.recompilations}")
    print(f"  预算回退={m.budget_fallbacks}  取消={m.cancelled}  超预算={m.deadline_misses}  "
          f"求值错误={m.errors}")
    print(f"  等待: 总等待={m.total_wait:.1f}  平均等待={m.avg_wait:.2f}  "
          f"最大等待={m.max_wait:.1f}  平均端到端={m.avg_elapsed:.2f}")
    print(f"  开销(虚拟时间): 解释={m.total_interp_cost:.1f}  本地执行={m.total_native_cost:.1f}  "
          f"编译={m.total_compile_cost:.1f}  缓存查找={m.total_cache_lookup_cost:.2f}  "
          f"预热={m.preload_cost:.1f}")


# ---------------------------------------------------------------- 场景 1
def scenario_parity():
    section("场景 1：同批输入 —— 解释结果 vs 编译结果逐条对照")
    registry = builtin_registry()
    total, mismatches = 0, []
    for source in CATALOG:
        batch = make_batch(12, source, seed=101)
        checked, bad = _parity_one(registry, batch)
        total += checked
        mismatches.extend(bad)
        print(f"  {source!r}: {checked} 条输入全部一致" if not bad else
              f"  {source!r}: 存在 {len(bad)} 条不一致")

    # 含错误输入的对照（缺变量、除零、规则越界）
    error_batch = make_batch(6, "a / (b - b)", seed=102)
    for req in error_batch:
        req.variables.pop("c", None)
    checked, bad = _parity_one(registry, error_batch)
    total += checked
    mismatches.extend(bad)
    print(f"  错误路径（除零等）{checked} 条：错误类型与消息{'一致' if not bad else '不一致'}")

    assert not mismatches, mismatches
    print(f"  => 共 {total} 条对照，解释与编译路径结果/错误完全一致 ✔")


def _parity_one(registry, batch):
    interp = Interpreter(registry)
    loop = VirtualLoop()
    executor = Executor(loop, registry, policy="jit_blocking", heat_threshold=1)
    bad = []
    for req in batch:
        node = parse(req.source)
        try:
            expected, expected_err = interp.eval(node, req.variables), None
        except Exception as e:
            expected, expected_err = None, str(e)
        out = loop.run_until_complete(executor.handle(req))
        if expected_err is not None or out.error is not None:
            ok = out.error == expected_err
        else:
            ok = out.result == expected and type(out.result) is type(expected)
        if not ok:
            bad.append((req.rid, expected, out.result))
    return len(batch), bad


# ---------------------------------------------------------------- 场景 2
def scenario_singleflight():
    section("场景 2：并发编译单飞共享 —— 同表达式并发请求只编译一次")
    registry = builtin_registry()
    loop = VirtualLoop()
    executor = Executor(loop, registry, policy="jit_blocking",
                        pool_capacity=1, heat_threshold=1)
    batch = make_batch(6, HOT_EXPRS[0], seed=202)
    for req in batch:
        req.arrival = 0.0
        req.budget = 300.0

    async def main():
        tasks = [loop.create_task(executor.handle(r)) for r in batch]
        return await gather(loop, *tasks)

    raw = loop.run_until_complete(main())
    leaders = [o for _, o in raw if not o.shared and o.kind == COMPILED]
    shared = [o for _, o in raw if o.shared]
    print(f"  6 个相同表达式在 t=0 并发到达，编译池容量=1，单次编译耗时≈33")
    print(f"  实际编译次数={executor.cache.compilations}（期望 1），"
          f"单飞合并次数={executor.pool.singleflight_merges}（期望 5）")
    print(f"  leader 数={len(leaders)}，共享等待者={len(shared)}，"
          f"等待者均摊等待={sum(o.wait_time for o in shared) / max(1, len(shared)):.1f}")
    assert executor.cache.compilations == 1
    assert executor.pool.singleflight_merges == 5


# ---------------------------------------------------------------- 场景 3
def scenario_rule_change():
    section("场景 3：函数参数规则变化 —— 旧编译产物不可复用")
    registry = builtin_registry()
    loop = VirtualLoop()
    executor = Executor(loop, registry, policy="jit_blocking",
                        pool_capacity=2, heat_threshold=1)
    before = make_batch(2, "clamp(score)", seed=303)
    after = make_batch(4, "clamp(score)", seed=304)
    for req in before + after:
        req.arrival = 0.0
        req.budget = 300.0

    async def main():
        o1 = await executor.handle(before[0])
        v_before = registry.version("clamp")
        registry.replace_param("clamp", "hi", default=50)  # 默认上限 100 -> 50
        v_after = registry.version("clamp")
        outs = [await executor.handle(r) for r in after]
        return o1, v_before, v_after, outs

    o1, v_before, v_after, outs = loop.run_until_complete(main())
    print(f"  规则版本：clamp v{v_before} -> v{v_after}")
    print(f"  变更前编译结果={o1.result}（默认 hi=100）；变更后首请求={outs[0].result}（默认 hi=50）")
    print(f"  陈旧失效次数={executor.cache.stale_invalidations}（期望 1），"
          f"重编译次数={executor.cache.recompilations}（期望 1），"
          f"后续命中={sum(o.kind == HIT for o in outs[1:])} 次")
    interp = Interpreter(registry)
    parity = all(
        interp.eval(parse(r.source), r.variables) == o.result
        for r, o in zip(after, outs)
    )
    print(f"  新规则下编译产物与解释器结果一致：{parity}")
    assert executor.cache.stale_invalidations == 1
    assert executor.cache.recompilations == 1
    assert parity


# ---------------------------------------------------------------- 场景 4
def scenario_cancel():
    section("场景 4：查询取消并发 —— 已取消查询不占住编译入口")
    registry = builtin_registry()
    loop = VirtualLoop()
    executor = Executor(loop, registry, policy="jit_blocking",
                        pool_capacity=1, heat_threshold=1)
    batch = make_batch(4, HOT_EXPRS[1], seed=404)
    for req in batch:
        req.arrival = 0.0
        req.budget = 400.0

    async def main():
        tasks = [loop.create_task(executor.handle(r)) for r in batch]
        loop.call_later(10, tasks[0].cancel)   # leader 编译中途取消
        loop.call_later(12, tasks[1].cancel)   # 一个共享等待者也取消
        return await gather(loop, *tasks)

    raw = loop.run_until_complete(main())
    cancelled = [o for s, o in raw if s == "ok" and o.kind == CANCELLED]
    interpreted = [o for s, o in raw if s == "ok" and o.mode == "interpreted"]
    print(f"  leader 在编译完成前取消，1 个等待者随后取消；池容量=1")
    print(f"  取消请求数={len(cancelled)}（期望 2），回退解释数={len(interpreted)}（期望 2）")
    print(f"  leader 中止次数={executor.pool.leader_aborts}（期望 1），"
          f"剩余空闲编译槽={executor.pool.sem.free}（期望 1），缓存内产物数={len(executor.cache)}（期望 0）")

    # 槽位释放验证：新请求应能立即占用唯一编译槽并完成
    follow = make_batch(1, HOT_EXPRS[3], seed=405)[0]
    follow.arrival = 100.0
    follow.budget = 400.0
    out = loop.run_until_complete(executor.handle(follow))
    print(f"  取消后新请求占用编译槽：{out.kind}，完成后空闲槽={executor.pool.sem.free}")
    assert len(cancelled) == 2 and executor.pool.sem.free == 1
    assert out.kind == COMPILED


# ---------------------------------------------------------------- 场景 5
def scenario_budget():
    section("场景 5：请求预算约束 —— 编译耗时超预算则不进入入口")
    registry = builtin_registry()
    cfg = TrafficConfig(n_requests=24, budget=60, tight_budget_fraction=0.5,
                        tight_budget=12, seed=505)
    requests = generate(cfg)
    m, outcomes, executor = run_policy("jit_blocking", requests,
                                       pool_capacity=2, heat_threshold=2,
                                       registry=registry)
    show_metrics(m)
    rejected = [o for o in outcomes if o.kind == BUDGET_FALLBACK]
    print(f"  预算回退请求={len(rejected)}：这些请求编译耗时(≈33~40) > 剩余预算(12)，")
    print(f"  均未占用编译槽（池预算拒绝计数={executor.pool.budget_rejections}），"
          f"回退解释后在预算内完成={all(o.elapsed <= 12.5 for o in rejected)}")
    assert executor.pool.budget_rejections > 0
    assert all(o.wait_time == 0 for o in rejected)


# ---------------------------------------------------------------- 场景 6
def scenario_aot_vs_jit():
    section("场景 6：提前编译(AOT) vs 达到热度再编译(JIT) —— 同批输入对照")
    cfg = TrafficConfig(n_requests=48, seed=606, budget=400)
    requests = generate(cfg)

    m_interp, interp_out, _ = run_policy("interpret_only", generate(cfg))
    m_aot, aot_out, _ = run_policy("aot", generate(cfg), preload_sources=HOT_EXPRS)
    m_jit, jit_out, jit_exec = run_policy("jit_blocking", generate(cfg),
                                          pool_capacity=1, heat_threshold=4)
    m_async, async_out, async_exec = run_policy("jit_async", generate(cfg),
                                                pool_capacity=1, heat_threshold=4)

    for m in (m_interp, m_aot, m_jit, m_async):
        show_metrics(m)
        print()

    # 正确性：AOT/JIT 与纯解释的同 rid 结果必须一致
    interp_values = {o.rid: (o.result, o.error) for o in interp_out}
    aot_values = {o.rid: (o.result, o.error) for o in aot_out}
    jit_values = {o.rid: (o.result, o.error) for o in jit_out}
    assert interp_values == aot_values == jit_values, "策略间结果不一致"

    print("  对照结论：")
    print(f"  - AOT 预热成本={m_aot.preload_cost:.1f} 一次性前置；预热后热点请求零编译等待，"
          f"平均等待={m_aot.avg_wait:.2f}，缓存查找总开销={m_aot.total_cache_lookup_cost:.2f}")
    print(f"  - JIT 阻塞式无预热，但热点在第 4 次命中前一直解释；"
          f"触发请求承担平均等待={m_jit.avg_wait:.2f}、最大等待={m_jit.max_wait:.1f}")
    print(f"  - JIT 异步式请求不等待编译（平均等待={m_async.avg_wait:.2f}），"
          f"后台编译 {async_exec.background_compiles} 次，"
          f"代价是首个热点请求本身仍走解释")
    print(f"  - 纯解释无任何缓存/编译开销，但总解释成本={m_interp.total_interp_cost:.1f}，"
          f"远高于 AOT 的执行成本 {m_aot.total_interp_cost + m_aot.total_native_cost:.1f}")
    print("  - 三种策略对同一批输入的返回结果完全一致 ✔")


def main():
    scenario_parity()
    scenario_singleflight()
    scenario_rule_change()
    scenario_cancel()
    scenario_budget()
    scenario_aot_vs_jit()
    section("全部场景完成")


if __name__ == "__main__":
    main()
