from __future__ import annotations

import math


def lr_at_step(step: int, max_lr: float, min_lr: float, warmup_steps: int, total_steps: int) -> float:
    # 线性预热后按单周期余弦衰减至 min_lr
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    if step >= total_steps:
        return min_lr
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (max_lr - min_lr) * cosine


def ema_decay_at_step(step: int, max_decay: float = 0.99) -> float:
    # 标准步数预热公式：min(max_decay, (1 + step) / (10 + step))
    return min(float(max_decay), (1.0 + float(step)) / (10.0 + float(step)))
