from __future__ import annotations

from typing import Iterator

import numpy as np


def epoch_index_stream(pool: np.ndarray, rng: np.random.Generator) -> Iterator[int]:
    while True:
        perm = rng.permutation(len(pool))
        for idx in perm:
            yield int(pool[idx])


class InfiniteStratifiedBatchSampler:
    # Scheme B (IWR + SiriuS)：每个 micro-batch 严格 50% 人工纠偏 + 50% 锚点/纯自动成功
    def __init__(
        self,
        pool_iv: np.ndarray,
        pool_anchor: np.ndarray,
        micro_bs: int,
        seed: int,
        start_micro_step: int = 0,
    ) -> None:
        if micro_bs % 2 != 0 or micro_bs <= 0:
            raise ValueError(f"micro_bs must be a positive even integer for 50/50 split, got {micro_bs}")
        if len(pool_iv) == 0 or len(pool_anchor) == 0:
            raise ValueError("Both pool_iv and pool_anchor must be non-empty")
        self.pool_iv = np.asarray(pool_iv, dtype=np.int64).copy()
        self.pool_anchor = np.asarray(pool_anchor, dtype=np.int64).copy()
        self.half = micro_bs // 2
        self.seed = int(seed)
        self.start_micro_step = int(start_micro_step)

    def __iter__(self) -> Iterator[list[int]]:
        rng_iv = np.random.default_rng(self.seed + 101)
        rng_an = np.random.default_rng(self.seed + 202)
        rng_mix = np.random.default_rng(self.seed + 303)
        it_iv = epoch_index_stream(self.pool_iv, rng_iv)
        it_an = epoch_index_stream(self.pool_anchor, rng_an)
        for _ in range(self.start_micro_step):
            for _ in range(self.half):
                next(it_iv)
                next(it_an)
            _ = rng_mix.permutation(self.half * 2)
        while True:
            b_iv = [next(it_iv) for _ in range(self.half)]
            b_an = [next(it_an) for _ in range(self.half)]
            batch = b_iv + b_an
            order = rng_mix.permutation(len(batch))
            yield [batch[i] for i in order]

    def __len__(self) -> int:
        return 10**9


class InfiniteUniformBatchSampler:
    # Scheme A (Classic HG-DAgger)：在 100% 纯人类池上均匀随机重排采样
    def __init__(
        self,
        pool: np.ndarray,
        micro_bs: int,
        seed: int,
        start_micro_step: int = 0,
    ) -> None:
        if micro_bs <= 0:
            raise ValueError(f"micro_bs must be positive, got {micro_bs}")
        if len(pool) == 0:
            raise ValueError("pool must be non-empty")
        self.pool = np.asarray(pool, dtype=np.int64).copy()
        self.micro_bs = int(micro_bs)
        self.seed = int(seed)
        self.start_micro_step = int(start_micro_step)

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + 101)
        it = epoch_index_stream(self.pool, rng)
        for _ in range(self.start_micro_step):
            for _ in range(self.micro_bs):
                next(it)
        while True:
            yield [next(it) for _ in range(self.micro_bs)]

    def __len__(self) -> int:
        return 10**9
