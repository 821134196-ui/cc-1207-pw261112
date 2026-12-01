"""编译产物缓存：按表达式规范化键存储，规则版本漂移即失效。"""

from __future__ import annotations

from collections import OrderedDict

from .compiler import Artifact, Compiler, StaleArtifactError
from .rules import Registry


class ArtifactCache:
    def __init__(self, registry: Registry, capacity: int | None = None):
        self.registry = registry
        self.compiler = Compiler(registry)
        self.capacity = capacity
        self._store: OrderedDict[str, Artifact] = OrderedDict()
        self._recently_invalidated: set[str] = set()
        # 指标
        self.hits = 0
        self.misses = 0
        self.stale_invalidations = 0
        self.evictions = 0
        self.compilations = 0
        self.recompilations = 0  # 因规则失效而触发的重编译

    def get(self, key: str) -> tuple[Artifact | None, bool]:
        """返回 (产物, 本次是否摘除了陈旧产物)。未命中时产物为 None。"""
        artifact = self._store.get(key)
        if artifact is None:
            self.misses += 1
            return None, False
        if not artifact.is_current(self.registry):
            # 规则版本变化：旧产物不可复用，立即摘除
            del self._store[key]
            self.stale_invalidations += 1
            self._recently_invalidated.add(key)
            self.misses += 1
            return None, True
        self.hits += 1
        self._store.move_to_end(key)
        return artifact, False

    def compile_and_store(self, key: str, node, now: float, had_stale: bool | None = None) -> Artifact:
        # had_stale 显式传入；缺省时由缓存自身的失效记录判定
        if had_stale is None:
            had_stale = key in self._recently_invalidated
        if had_stale:
            self.recompilations += 1
        self._recently_invalidated.discard(key)
        self.compilations += 1
        artifact = self.compiler.compile(node, key)
        artifact.birth = now
        self._store[key] = artifact
        if self.capacity is not None and len(self._store) > self.capacity:
            self._store.popitem(last=False)
            self.evictions += 1
        return artifact

    def invalidate_all(self) -> int:
        """规则批量变更时的兜底全量失效（按版本逐键判定的慢路径之外使用）。"""
        stale = [k for k, a in self._store.items() if not a.is_current(self.registry)]
        for k in stale:
            del self._store[k]
        self.stale_invalidations += len(stale)
        return len(stale)

    def invoke(self, key: str, variables: dict):
        """供执行器调用：命中即执行，版本漂移抛 StaleArtifactError。"""
        artifact = self._store[key]
        try:
            return artifact(variables, self.registry)
        except StaleArtifactError:
            self._store.pop(key, None)
            self.stale_invalidations += 1
            raise

    def __len__(self):
        return len(self._store)

    def keys(self):
        return list(self._store.keys())
