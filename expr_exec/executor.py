"""混合表达式执行器。

职责覆盖题目全部约束：
- 既能解释执行，也能把热点表达式编译为本地程序；
- 编译耗时受请求预算约束（剩余预算不足直接回退解释，不进池排队）；
- 已取消的查询通过单飞入口的 finally 立即让出编译槽，不占住入口；
- 编译产物固化函数参数规则版本，规则变化后旧产物不可复用；
- 相同表达式的并发编译共享同一个单飞入口；
- 支持纯解释 / 提前编译(AOT) / 热度触发编译(JIT) 三种策略对照。
"""

from __future__ import annotations

from dataclasses import dataclass

from . import costs
from .cache import ArtifactCache
from .compiler import StaleArtifactError
from .parser import parse
from .rules import Registry
from .vtime import CancelledError, Future, Semaphore, VirtualLoop

# 结果分类
HIT = "cache_hit"                 # 命中有效产物，本地执行
COMPILED = "compiled"             # 本次触发/共享了编译，本地执行
INTERP = "interpreted"            # 解释执行（热度未到/纯解释策略）
BUDGET_FALLBACK = "budget_fallback"   # 预算不足以等待编译，回退解释
CANCELLED = "cancelled"           # 查询在执行前被取消
DEADLINE_MISS = "deadline_miss"   # 等待/执行超出请求预算
ERROR = "error"                   # 表达式求值错误（两种路径结果需一致）


@dataclass
class Request:
    rid: int
    source: str
    variables: dict
    budget: float
    arrival: float
    cancel_at: float | None = None  # 外部取消时刻；None 表示不取消

    @property
    def deadline(self) -> float:
        return self.arrival + self.budget


@dataclass
class Outcome:
    rid: int
    source: str
    mode: str                       # native | interpreted | none
    kind: str                       # 上面的结果分类常量
    arrival: float
    finish: float | None
    elapsed: float                  # finish - arrival
    wait_time: float                # 在编译入口/池中等待的时间
    interp_cost: float
    compile_cost: float = 0.0
    native_cost: float = 0.0
    cache_lookups: int = 0
    result: object = None
    error: str | None = None
    shared: bool = False            # 是否搭上了别人发起的编译
    background: bool = False


@dataclass
class _Entry:
    """单个表达式的单飞编译入口。"""
    key: str
    future: Future
    waiters: int = 0
    leader: object = None
    aborted: bool = False


class _RequestCancelled(Exception):
    """内部信号：请求在任意执行阶段被取消（统一在 handle 收口）。"""


def _node_count(node) -> int:
    from .ast_nodes import analyze
    return analyze(node)[0]


class CompilerPool:
    """有界编译池 + 单飞入口 + 预算准入 + 取消让出。"""

    def __init__(self, loop: VirtualLoop, cache: ArtifactCache, capacity: int):
        self.loop = loop
        self.cache = cache
        self.sem = Semaphore(loop, capacity)
        self.entries: dict[str, _Entry] = {}
        # 指标
        self.singleflight_merges = 0
        self.budget_rejections = 0
        self.leader_aborts = 0
        self.max_queue_depth = 0

    async def compile_or_get(self, req: Request, key: str, node,
                             node_count: int, background: bool):
        """返回 (状态, Artifact, shared)。

        状态取值：hit（缓存命中）/ compiled（新编译或共享完成）/
        budget（预算不足，未入池或排队后超时）/ aborted（leader 取消导致入口中止）。
        shared 仅对搭上他人单飞入口的请求为 True。
        查询被取消时抛 CancelledError。
        """
        c_cost = costs.compile_cost(node_count)
        cache_artifact, _stale_seen = self.cache.get(key)
        if cache_artifact is not None:
            return "hit", cache_artifact, False

        entry = self.entries.get(key)
        if entry is not None:
            # 单飞：共享正在进行的编译，不重复占用编译槽
            self.singleflight_merges += 1
            entry.waiters += 1
            try:
                await entry.future
            except CancelledError:
                entry.waiters -= 1
                raise
            except Exception:
                entry.waiters -= 1
                return "aborted", None, False
            entry.waiters -= 1
            # 等待期间 leader 中止（如 leader 被取消）或产物未落地
            if entry.aborted:
                return "aborted", None, False
            return "compiled", self.cache.get(key), True

        # 成为新入口的 leader
        if not background and c_cost > req.deadline - self.loop.now:
            # 编译耗时超出剩余请求预算：不进入入口、不占用编译槽
            self.budget_rejections += 1
            return "budget", None, False

        entry = _Entry(key, Future(self.loop), leader=self.loop.current)
        self.entries[key] = entry
        self.max_queue_depth = max(self.max_queue_depth, self.sem.waiting + 1)
        try:
            await self.sem.acquire()
            try:
                # 拿槽后再次核对预算（排队本身也消耗时间）
                if not background and c_cost > req.deadline - self.loop.now:
                    self.budget_rejections += 1
                    entry.aborted = True
                    entry.future._set_result(None)
                    return "budget", None, False
                await self.loop.sleep(c_cost)
                artifact = self.cache.compile_and_store(
                    key, node, self.loop.now
                )
                entry.future._set_result(artifact)
                return "compiled", artifact, False
            finally:
                self.sem.release()
        except CancelledError:
            # leader 被取消：中止本次编译，唤醒等待者回退解释
            entry.aborted = True
            self.leader_aborts += 1
            entry.future._set_result(None)
            raise
        except BaseException:
            entry.aborted = True
            entry.future._set_result(None)
            raise
        finally:
            self.entries.pop(key, None)

class Executor:
    def __init__(self, loop: VirtualLoop, registry: Registry, *,
                 policy: str = "jit_blocking", pool_capacity: int = 1,
                 heat_threshold: int = 4):
        if policy not in ("interpret_only", "aot", "jit_blocking", "jit_async"):
            raise ValueError(f"unknown policy {policy!r}")
        self.loop = loop
        self.registry = registry
        self.cache = ArtifactCache(registry)
        self.pool = CompilerPool(loop, self.cache, pool_capacity)
        self.policy = policy
        self.heat_threshold = heat_threshold
        self._heat: dict[str, int] = {}
        self._compiling: set[str] = set()
        # 指标
        self.background_compiles = 0
        self.stale_retries = 0

    # ---- AOT：服务启动前预编译已知热点（成本计入预热阶段）----
    async def preload(self, sources) -> list:
        outcomes = []
        for source in sources:
            node_count, _ = costs.expression_stats(source)
            key = parse(source).sexpr()
            node = parse(source)
            t0 = self.loop.now
            artifact, _stale = self.cache.get(key)
            if artifact is None:
                await self.loop.sleep(costs.compile_cost(node_count))
                artifact = self.cache.compile_and_store(key, node, self.loop.now)
            outcomes.append((key, self.loop.now - t0))
        return outcomes

    # ---- 处理一次请求 ----
    async def handle(self, req: Request) -> Outcome:
        node = parse(req.source)
        node_count, _ = costs.expression_stats(req.source)
        key = node.sexpr()
        i_cost = costs.interpret_cost(node_count)
        n_cost = costs.native_cost(node_count)
        state = {"wait": 0.0, "lookups": 0}

        def base(**kw):
            return Outcome(
                rid=req.rid, source=req.source,
                arrival=req.arrival, finish=self.loop.now,
                elapsed=self.loop.now - req.arrival,
                wait_time=state["wait"],
                interp_cost=i_cost, cache_lookups=state["lookups"], **kw
            )

        async def work(delay: float):
            """带取消保护的耗时推进：任何阶段被取消都归类为 cancelled。"""
            try:
                await self.loop.sleep(delay)
            except CancelledError:
                raise _RequestCancelled

        try:
            return await self._handle_locked(
                req, node, key, i_cost, n_cost, work, base, state
            )
        except _RequestCancelled:
            # 统一取消收口：槽位/入口由各 finally 负责释放
            return base(mode="none", kind=CANCELLED, result=None)

    async def _handle_locked(self, req, node, key, i_cost, n_cost, work, base, state):
        if self.loop.now >= req.deadline:
            return base(mode="none", kind=CANCELLED, result=None)

        # ---- 纯解释 ----
        if self.policy == "interpret_only":
            await work(i_cost)
            return self._finish_interpreted(base, req, node, i_cost, INTERP)

        # ---- AOT / JIT：缓存查找（含规则版本校验，计入缓存开销）----
        await work(costs.CACHE_LOOKUP_COST)
        state["lookups"] += 1
        artifact, _ = self.cache.get(key)
        if artifact is not None:
            await work(n_cost)
            return self._finish_native(base, req, node, key, n_cost, HIT)

        # 未命中
        if self.policy == "aot":
            # AOT 未覆盖的表达式：回退解释（预热外不做即时编译）
            await work(i_cost)
            return self._finish_interpreted(base, req, node, i_cost, INTERP)

        # ---- JIT：热度计数 ----
        self._heat[key] = self._heat.get(key, 0) + 1
        hot = self._heat[key] >= self.heat_threshold

        if not hot:
            await work(i_cost)
            return self._finish_interpreted(base, req, node, i_cost, INTERP)

        if self.policy == "jit_async":
            # 后台编译：本次仍解释，后续请求享受缓存
            if key not in self._compiling and key not in self.pool.entries:
                self._compiling.add(key)
                self.loop.create_task(
                    self._background_compile(req, key, node, _node_count(node))
                )
            await work(i_cost)
            return self._finish_interpreted(base, req, node, i_cost, INTERP)

        # ---- jit_blocking：同步等待编译（受预算约束）----
        t_wait = self.loop.now
        try:
            status, artifact, shared_entry = await self.pool.compile_or_get(
                req, key, node, _node_count(node), background=False
            )
        except CancelledError:
            raise _RequestCancelled
        state["wait"] = self.loop.now - t_wait

        if artifact is None:
            # 预算不足 / leader 中止：回退解释
            kind = BUDGET_FALLBACK if status == "budget" else INTERP
            await work(i_cost)
            out = self._finish_interpreted(base, req, node, i_cost, kind)
            return out

        # 编译完成：池返回的 shared 标记区分「自己发起」与「搭单飞入口」
        await work(n_cost)
        if self.loop.now > req.deadline:
            return base(mode="none", kind=DEADLINE_MISS,
                        compile_cost=costs.compile_cost(_node_count(node)))
        out = self._finish_native(base, req, node, key, n_cost, COMPILED)
        out.shared = shared_entry
        out.compile_cost = costs.compile_cost(_node_count(node))
        return out

    async def _background_compile(self, req, key, node, node_count):
        self.background_compiles += 1
        try:
            await self.pool.compile_or_get(
                req, key, node, node_count, background=True
            )
        except CancelledError:
            pass
        except Exception:
            pass
        finally:
            self._compiling.discard(key)

    # ---- 两种执行路径的结果收口（含同批输入正确性比对）----
    def _finish_native(self, base, req, node, key, n_cost, kind):
        try:
            value = self.cache.invoke(key, req.variables)
            error = None
        except StaleArtifactError:
            # 执行瞬间规则变更：版本校验失败，交给上层重编译
            self.stale_retries += 1
            raise
        except Exception as e:  # ExprError 等：与解释路径记录同样的消息
            value, error = None, str(e)
        out = base(mode="native", kind=kind, result=value, error=error,
                   native_cost=n_cost)
        if kind == HIT and self.loop.now > req.deadline:
            out.kind = DEADLINE_MISS  # 保留 native 模式与结果，仅改标记
        return out

    def _finish_interpreted(self, base, req, node, i_cost, kind):
        from .interpreter import Interpreter
        interp = Interpreter(self.registry)
        try:
            value = interp.eval(node, req.variables)
            error = None
        except Exception as e:  # ExprError 等：记录消息，供与编译路径比对
            value, error = None, str(e)
        # 超时只改种类标记，求值结果保留，保证不同策略对同一输入仍可逐条比对
        out_kind = DEADLINE_MISS if (
            kind in (INTERP, BUDGET_FALLBACK) and self.loop.now > req.deadline
        ) else kind
        return base(mode="interpreted", kind=out_kind, result=value, error=error)
