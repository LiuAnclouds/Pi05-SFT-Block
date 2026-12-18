from __future__ import annotations

import threading

import torch


class AsyncCpuFp32Ema:
    # 零显存阻塞的精确 FP32 CPU EMA：CUDA 场景下通过 pinned 缓冲区 + 独立 copy stream 与下一步前反向重叠
    def __init__(self, model: torch.nn.Module) -> None:
        self.keys: list[str] = []
        self.params: list[torch.Tensor] = []
        self.ema_cpu: dict[str, torch.Tensor] = {}
        self.stage_cpu: list[torch.Tensor] = []
        self.use_cuda = any(v.is_cuda for v in model.state_dict().values()) and torch.cuda.is_available()

        for k, v in model.state_dict().items():
            self.keys.append(k)
            self.params.append(v)
            cpu_t = v.detach().to("cpu", dtype=torch.float32).clone()
            self.ema_cpu[k] = cpu_t
            self.stage_cpu.append(torch.empty_like(cpu_t, pin_memory=self.use_cuda))

        self.ema_list: list[torch.Tensor] = [self.ema_cpu[k] for k in self.keys]
        self.copy_stream = torch.cuda.Stream() if self.use_cuda else None
        self.opt_done = torch.cuda.Event() if self.use_cuda else None
        self.copy_done = torch.cuda.Event() if self.use_cuda else None
        self.has_pending_copy = False
        self.worker_thread: threading.Thread | None = None
        self.worker_exc: BaseException | None = None

    def load_state_dict_inplace(self, loaded: dict[str, torch.Tensor]) -> None:
        self.flush()
        for k in self.keys:
            self.ema_cpu[k].copy_(loaded[k].to(device="cpu", dtype=torch.float32))

    def wait_before_opt_step(self) -> None:
        if self.use_cuda and self.has_pending_copy and self.copy_done is not None:
            torch.cuda.current_stream().wait_event(self.copy_done)

    def schedule_update(self, decay: float) -> None:
        if self.worker_thread is not None:
            self.worker_thread.join()
            self.worker_thread = None
            if self.worker_exc is not None:
                raise self.worker_exc

        if self.use_cuda and self.copy_stream is not None and self.opt_done is not None and self.copy_done is not None:
            self.opt_done.record(torch.cuda.current_stream())
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_event(self.opt_done)
                for dst, src in zip(self.stage_cpu, self.params):
                    dst.copy_(src.detach(), non_blocking=True)
                self.copy_done.record(self.copy_stream)
            self.has_pending_copy = True
        else:
            for dst, src in zip(self.stage_cpu, self.params):
                dst.copy_(src.detach().to("cpu", dtype=torch.float32))
            self.has_pending_copy = False

        def apply_cpu_ema(d: float) -> None:
            try:
                if self.use_cuda and self.copy_done is not None:
                    self.copy_done.synchronize()
                one_m = 1.0 - d
                torch._foreach_mul_(self.ema_list, d)
                torch._foreach_add_(self.ema_list, self.stage_cpu, alpha=one_m)
            except BaseException as exc:
                self.worker_exc = exc

        self.worker_thread = threading.Thread(target=apply_cpu_ema, args=(float(decay),), daemon=True)
        self.worker_thread.start()

    def flush(self) -> None:
        if self.worker_thread is not None:
            self.worker_thread.join()
            self.worker_thread = None
            if self.worker_exc is not None:
                raise self.worker_exc
        self.has_pending_copy = False
