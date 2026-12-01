"""虚拟时间事件循环原语测试：定时器、信号量、取消状态机。"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from expr_exec.vtime import Semaphore, VirtualLoop, gather


class VirtualLoopTest(unittest.TestCase):
    def test_sleep_advances_virtual_time(self):
        loop = VirtualLoop()

        async def main():
            await loop.sleep(10)
            await loop.sleep(5)
            return loop.now

        self.assertEqual(loop.run_until_complete(main()), 15.0)

    def test_concurrent_timers_deterministic(self):
        loop = VirtualLoop()
        order = []

        async def worker(name, delay):
            await loop.sleep(delay)
            order.append((name, loop.now))

        async def main():
            await gather(loop, worker("a", 5), worker("b", 2), worker("c", 5))

        loop.run_until_complete(main())
        self.assertEqual(order, [("b", 2.0), ("a", 5.0), ("c", 5.0)])

    def test_cancel_sleeping_task(self):
        loop = VirtualLoop()

        async def worker():
            await loop.sleep(100)
            return "finished"

        async def main():
            task = loop.create_task(worker())
            loop.call_later(10, task.cancel)
            status, payload = (await gather(loop, task))[0]
            return status, loop.now

        status, now = loop.run_until_complete(main())
        self.assertEqual(status, "cancelled")
        self.assertEqual(now, 10.0)

    def test_semaphore_fifo_and_capacity(self):
        loop = VirtualLoop()
        sem = Semaphore(loop, 2)
        entered = []

        async def worker(name):
            await sem.acquire()
            entered.append((name, loop.now))
            await loop.sleep(10)
            sem.release()

        async def main():
            await gather(loop, *(worker(n) for n in "abcd"))

        loop.run_until_complete(main())
        # 前两个立即进入，后两个在 t=10 槽位释放后进入
        self.assertEqual([n for n, _ in entered], ["a", "b", "c", "d"])
        self.assertEqual(entered[2][1], 10.0)
        self.assertEqual(sem.free, 2)

    def test_semaphore_cancel_while_waiting(self):
        loop = VirtualLoop()
        sem = Semaphore(loop, 1)

        async def leader():
            await sem.acquire()
            try:
                await loop.sleep(50)
            finally:
                sem.release()

        async def waiter():
            await sem.acquire()
            sem.release()

        async def main():
            t_leader = loop.create_task(leader())
            t_waiter = loop.create_task(waiter())
            loop.call_later(20, t_waiter.cancel)  # 仍在排队时取消
            results = await gather(loop, t_leader, t_waiter)
            return results

        results = loop.run_until_complete(main())
        self.assertEqual(results[1][0], "cancelled")
        self.assertEqual(sem.waiting, 0)

    def test_semaphore_cancel_after_handoff_releases_slot(self):
        loop = VirtualLoop()
        sem = Semaphore(loop, 1)

        async def leader():
            await sem.acquire()
            try:
                await loop.sleep(20)
            finally:
                sem.release()

        async def waiter():
            await sem.acquire()
            try:
                await loop.sleep(50)
            finally:
                sem.release()

        async def main():
            t_leader = loop.create_task(leader())
            t_waiter = loop.create_task(waiter())
            loop.call_later(15, t_leader.cancel)
            loop.call_later(25, t_waiter.cancel)  # 槽位已转交后取消
            return await gather(loop, t_leader, t_waiter)

        loop.run_until_complete(main())
        # 两次取消后槽位必须完整归还
        self.assertEqual(sem.free, 1)
        self.assertEqual(sem.waiting, 0)

    def test_cancel_completed_task_is_noop(self):
        loop = VirtualLoop()

        async def main():
            task = loop.create_task(loop.sleep(1))
            await loop.sleep(5)
            self.assertTrue(task.done())
            self.assertFalse(task.cancel())

        loop.run_until_complete(main())


if __name__ == "__main__":
    unittest.main(verbosity=2)
