"""确定性虚拟时间事件循环。

不依赖 wall clock 与真实线程：所有耗时（解释、编译、排队等待）都建模为
虚拟时间轴上的定时器，任务间通过 Future 协作式切换。同一场景无论运行
多少次，事件顺序与指标完全一致，便于策略间严格对照。
"""

from __future__ import annotations

import heapq
from collections import deque
from dataclasses import dataclass


class CancelledError(Exception):
    """任务/等待被取消（对应查询取消）。"""


CANCELLED = object()


class Future:
    def __init__(self, loop: "VirtualLoop"):
        self.loop = loop
        self._done = False
        self._result = None
        self._exception = None
        self.cancelled = False
        self._callbacks: list = []

    def done(self) -> bool:
        return self._done

    def _set_result(self, value):
        if self._done:
            return
        self._done = True
        self._result = value
        self._fire()

    def _set_exception(self, exc):
        if self._done:
            return
        self._done = True
        self._exception = exc
        self._fire()

    def cancel(self) -> bool:
        if self._done:
            return False
        self.cancelled = True
        self._done = True
        self._exception = CancelledError("future cancelled")
        self._fire()
        return True

    def result(self):
        if not self._done:
            raise RuntimeError("future not done")
        if self._exception is not None:
            raise self._exception
        return self._result

    def add_done_callback(self, cb):
        if self._done:
            self.loop._ready.append(lambda: cb(self))
        else:
            self._callbacks.append(cb)

    def _fire(self):
        cbs, self._callbacks = self._callbacks, []
        for cb in cbs:
            self.loop._ready.append(lambda cb=cb: cb(self))

    def __await__(self):
        # 无条件经过一个 yield 点：即使 Future 在协程真正挂起前就已完成，
        # 取消（throw）也始终有挂起点可投递，不会落进已终止的委派帧。
        # 与 asyncio.Future 的「至少挂起一次」语义一致。
        yield self
        if self._exception is not None:
            raise self._exception
        return self._result


class Task(Future):
    def __init__(self, loop: "VirtualLoop", coro):
        super().__init__(loop)
        self.coro = coro
        self.waiting_on: Future | None = None
        self._wake_seq = 0
        self._cancel_generation = 0      # 已发起的取消代号
        self._delivered_generation = 0   # 已投递进协程的取消代号
        loop._ready.append((self, 0, None))

    def _step(self, seq: int, throw):
        if self._done or seq != self._wake_seq:
            return  # 过期唤醒（定时器/回调对应的等待已结束）
        # 任何一次有效唤醒，只要存在尚未投递的取消，都优先投递取消。
        # 用代号而非挂起态标志，杜绝「普通唤醒先消费、取消条目被当过期丢弃」。
        if self._cancel_generation > self._delivered_generation:
            self._delivered_generation = self._cancel_generation
            throw = CancelledError("query cancelled")
        # 恢复前断开旧等待关系：否则取消 throw 会落进这个已完成 Future
        # 的终止帧，而不是协程当前真正挂起的 await 点。
        self.waiting_on = None
        try:
            if throw is not None:
                yielded = self.coro.throw(throw)
            else:
                yielded = self.coro.send(None)
        except StopIteration as e:
            self._set_result(e.value)
            return
        except CancelledError as e:
            self.cancelled = True
            self._set_exception(e)
            return
        except BaseException as e:  # 求值错误等
            self._set_exception(e)
            return

        # 协程挂起到新的 Future 上
        self._wake_seq += 1
        self.waiting_on = yielded
        yielded.add_done_callback(self._on_done)
        if self._cancel_generation > self._delivered_generation:
            # 挂起期间取消已到达：立即在新 seq 上排一次取消唤醒
            self.loop._ready.append(
                (self, self._wake_seq, CancelledError("query cancelled"))
            )

    def _on_done(self, fut: Future):
        throw = fut._exception if fut.cancelled else None
        self.loop._ready.append((self, self._wake_seq, throw))

    def cancel(self) -> bool:
        if self._done:
            return False
        self._cancel_generation += 1
        # 在当前 seq 上排取消唤醒；即使普通唤醒先消费了该 seq，
        # _step 内部仍会按取消代号优先投递取消。
        self.loop._ready.append(
            (self, self._wake_seq, CancelledError("query cancelled"))
        )
        return True


@dataclass
class TimerHandle:
    due: float
    seq: int
    callback: object
    args: tuple
    cancelled: bool = False

    def cancel(self):
        self.cancelled = True


class VirtualLoop:
    def __init__(self):
        self.now = 0.0
        self._ready: deque = deque()
        self._timers: list[TimerHandle] = []
        self._timer_seq = 0
        self.tasks: set[Task] = set()
        self.current: Task | None = None

    def create_task(self, coro) -> Task:
        task = Task(self, coro)
        self.tasks.add(task)
        return task

    def _discard_finished(self):
        if len(self.tasks) <= 8:
            finished = [t for t in self.tasks if t.done()]
        else:
            finished = [t for t in tuple(self.tasks) if t.done()]
        for t in finished:
            self.tasks.discard(t)

    def call_later(self, delay: float, callback, *args) -> TimerHandle:
        self._timer_seq += 1
        handle = TimerHandle(self.now + delay, self._timer_seq, callback, args)
        heapq.heappush(self._timers, (handle.due, handle.seq, handle))
        return handle

    async def sleep(self, delay: float):
        future = Future(self)
        handle = self.call_later(delay, future._set_result, None)
        try:
            await future
        except CancelledError:
            handle.cancel()
            raise

    def run_until_complete(self, coro):
        root = self.create_task(coro)
        while self.tasks:
            if self._ready:
                entry = self._ready.popleft()
                if isinstance(entry, tuple):
                    task, seq, throw = entry
                    self.current = task
                    task._step(seq, throw)
                else:
                    entry()
                self.current = None
                self._discard_finished()
                continue
            # 没有就绪任务：跳过已取消的定时器，推进到下一个有效定时器
            while self._timers and self._timers[0][2].cancelled:
                heapq.heappop(self._timers)
            if not self._timers:
                pending = [t for t in self.tasks if not t.done()]
                if not pending:
                    break
                raise RuntimeError("deadlock: tasks waiting with no pending timers")
            _, _, handle = heapq.heappop(self._timers)
            self.now = handle.due
            handle.callback(*handle.args)
            self._discard_finished()
        return root.result()


async def gather(loop: VirtualLoop, *coros_or_tasks):
    """并发执行，逐任务返回 (status, value)，取消与异常都被捕获。

    入参可以是协程（自动包装为 Task），也可以是已创建的 Task。
    """
    tasks = [
        c if isinstance(c, Task) else loop.create_task(c)
        for c in coros_or_tasks
    ]
    results = []
    for task in tasks:
        try:
            results.append(("ok", await task))
        except CancelledError as e:
            results.append(("cancelled", str(e)))
        except Exception as e:  # 求值错误等也算正常产出
            results.append(("error", e))
    return results


class Semaphore:
    """有界并发槽（编译池容量），FIFO 准入，取消时正确退还槽位。"""

    def __init__(self, loop: VirtualLoop, value: int):
        if value < 1:
            raise ValueError("semaphore value must be >= 1")
        self.loop = loop
        self._value = value
        self._waiters: deque[Future] = deque()

    @property
    def waiting(self) -> int:
        return len(self._waiters)

    @property
    def free(self) -> int:
        return self._value

    async def acquire(self):
        if self._value > 0:
            self._value -= 1
            return
        future = Future(self.loop)
        self._waiters.append(future)
        try:
            await future
        except CancelledError:
            if future in self._waiters:
                # 还在排队：槽位从未到手，仅移出队列
                self._waiters.remove(future)
                raise
            # 槽位已转交后才收到取消：归还槽位（唤醒下一个等待者）后继续抛
            self.release()
            raise
        # 正常路径：槽位由 release 直接转交，无需再减

    def release(self):
        if self._waiters:
            waiter = self._waiters.popleft()
            waiter._set_result(None)
        else:
            self._value += 1
