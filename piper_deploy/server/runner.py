"""Single-GPU compiled Stage 1 + Stage 2 runner with per-request denoising step hot-switching."""
from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from piper_deploy.common.normalizer import ActionNormalizer
from piper_deploy.models.stage1 import load_stage1_vla
from piper_deploy.models.stage2_checkpoint import load_stage2_checkpoint


def _decode_image_rgb(data: Any) -> np.ndarray:
    """Decode JPEG bytes or validate an RGB uint8 ndarray into contiguous ``[H, W, 3]`` RGB.

    Args:
        data: Raw JPEG ``bytes``/``bytearray`` or RGB ``np.ndarray``.

    Returns:
        Contiguous uint8 RGB image array of shape ``[H, W, 3]``.

    Raises:
        ValueError: If input shape, dtype, or JPEG payload is invalid.
    """
    if isinstance(data, np.ndarray):
        image = np.asarray(data)
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(f"Expected RGB uint8 [H, W, 3] image, got {image.shape} {image.dtype}")
        return np.ascontiguousarray(image)
    buf = np.frombuffer(bytes(data), dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Invalid JPEG image payload.")
    return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def select_denoise_steps(
    *,
    op: str,
    rlt_switch: bool,
    has_stage2: bool,
    stage1_num_steps: int,
    stage2_num_steps: int,
    explicit_steps: int | None = None,
) -> int:
    """Resolve the flow-matching denoising step count for a single GPU task.

    Routing policy:
      1. If ``explicit_steps`` is provided, validate and honor it.
      2. For ``op == "infer"``, use ``stage2_num_steps`` (default ``5``) when
         Stage 2 RL is loaded and ``rlt_switch=True``; otherwise use
         ``stage1_num_steps`` (default ``10``) for pure Stage 1 VLA.
      3. For non-infer ops (e.g., ``extract_final`` for Stage 2 replay buffer),
         always use ``stage2_num_steps`` so cached features match Stage 2.

    Args:
        op: Worker operation name (``"infer"``, ``"extract_final"``, etc.).
        rlt_switch: Whether the client requested Stage 2 RL execution.
        has_stage2: Whether a Stage 2 actor checkpoint is currently loaded.
        stage1_num_steps: Default denoising steps for pure Stage 1 VLA.
        stage2_num_steps: Default denoising steps for Stage 2 RL.
        explicit_steps: Optional per-request step override in ``[1, 50]``.

    Returns:
        Validated integer number of Euler denoising iterations.

    Raises:
        ValueError: If the resolved step count is outside ``[1, 50]``.
    """
    if explicit_steps is not None:
        steps = int(explicit_steps)
    elif op == "infer":
        steps = int(stage2_num_steps) if (has_stage2 and rlt_switch) else int(stage1_num_steps)
    else:
        steps = int(stage2_num_steps)
    if not (1 <= steps <= 50):
        raise ValueError(f"Unsupported num_steps={steps} (expected 1..50)")
    return steps


def _clone_nested_tensors(obj: Any) -> Any:
    """Recursively clone PyTorch tensors inside nested tuples, lists, or dicts.

    Required after CUDA Graph replay so cached KV tensors are not overwritten by
    subsequent graph invocations.

    Args:
        obj: Tensor or arbitrarily nested container of tensors.

    Returns:
        Structurally identical copy with cloned leaf tensors.
    """
    import torch

    if isinstance(obj, torch.Tensor):
        return obj.clone()
    if isinstance(obj, tuple):
        return tuple(_clone_nested_tensors(x) for x in obj)
    if isinstance(obj, list):
        return [_clone_nested_tensors(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _clone_nested_tensors(v) for k, v in obj.items()}
    return obj


class CompiledStage1Runner:
    """Single-GPU TF32 + CUDA Graph runner supporting 10-step VLA / 5-step RL hot-switching.

    Because the suffix velocity network is compiled for a single denoising step,
    alternating between ``stage1_num_steps=10`` (pure VLA) and ``stage2_num_steps=5``
    (Stage 2 RL) incurs zero extra VRAM and zero recompilation overhead.
    """

    def __init__(self, phys_gpu: int, cfg: dict[str, Any]) -> None:
        """Load models, compile prefix/suffix graphs, and pre-allocate denoising schedules.

        Args:
            phys_gpu: Physical GPU index (used for log labeling; worker process sets
                ``CUDA_VISIBLE_DEVICES`` so device inside worker is ``cuda:0``).
            cfg: Worker configuration dictionary built from :class:`ServerConfig`.
        """
        import torch
        from rlinf.models.embodiment.openpi.modules.model import preprocess_observation

        self.phys_gpu = int(phys_gpu)
        self.gpu_label = f"cuda:{self.phys_gpu}"
        self.preprocess_observation = preprocess_observation
        self.exec_horizon = int(cfg["exec_horizon"])
        self.num_steps = int(cfg["stage2_num_steps"])
        self.stage1_num_steps = int(cfg.get("stage1_num_steps", 10))
        self.compile_mode = str(cfg["compile_mode"])
        self.default_prompt = str(cfg["default_prompt"])
        self.stage1_checkpoint = str(cfg["stage1_checkpoint"])
        self.allow_stage1_mismatch = bool(cfg.get("allow_stage1_mismatch", False))

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

        norm_path = Path(cfg["norm_stats_path"])
        self.normalizer = ActionNormalizer.from_legacy_norm_stats(norm_path)
        self.model = load_stage1_vla(
            self.stage1_checkpoint,
            norm_path,
            config_name=str(cfg["config_name"]),
            num_steps=self.num_steps,
            device="cuda:0",
            use_compile=(self.compile_mode != "none"),
        )

        self.stage2_policy: Any = None
        self.stage2_normalizer: ActionNormalizer = self.normalizer
        self.stage2_ckpt_path: str | None = None
        self.stage2_norm_mode: str = "none"
        self.stage2_step: int | None = None
        self.stage2_exp_name: str | None = None
        if cfg.get("stage2_checkpoint"):
            self.reload_stage2(str(cfg["stage2_checkpoint"]))

        def denoise_one_step(prepared_obs, x_t, t_tensor, kv_cache, prefix_mask):
            suffix_out = self.model.run_suffix(prepared_obs, x_t, t_tensor, kv_cache, prefix_mask)
            return self.model.velocity_from_suffix(suffix_out)

        self.prefix_cg = False
        self.suffix_cg = False
        if self.compile_mode == "default":
            self.build_prefix_fn = torch.compile(self.model.build_prefix_cache, mode="default")
            self.encode_z_fn = torch.compile(self.model._encode_stage2_z, mode="default")
            self.denoise_step_fn = torch.compile(denoise_one_step, mode="default")
        elif self.compile_mode == "hybrid":
            self.build_prefix_fn = torch.compile(self.model.build_prefix_cache, mode="default")
            self.encode_z_fn = torch.compile(self.model._encode_stage2_z, mode="reduce-overhead")
            self.denoise_step_fn = torch.compile(denoise_one_step, mode="reduce-overhead")
            self.suffix_cg = True
        elif self.compile_mode == "reduce-overhead":
            self.build_prefix_fn = torch.compile(self.model.build_prefix_cache, mode="reduce-overhead")
            self.encode_z_fn = torch.compile(self.model._encode_stage2_z, mode="reduce-overhead")
            self.denoise_step_fn = torch.compile(denoise_one_step, mode="reduce-overhead")
            self.prefix_cg = True
            self.suffix_cg = True
        else:
            self.build_prefix_fn = self.model.build_prefix_cache
            self.encode_z_fn = self.model._encode_stage2_z
            self.denoise_step_fn = denoise_one_step

        self._schedule_cache: dict[int, tuple[float, list[Any]]] = {}
        self._get_denoise_schedule(self.num_steps)
        self._get_denoise_schedule(self.stage1_num_steps)

    def _get_denoise_schedule(self, steps: int) -> tuple[float, list[Any]]:
        """Retrieve or lazily construct Euler time-step tensors on ``cuda:0``.

        Args:
            steps: Number of flow-matching integration steps in ``[1, 50]``.

        Returns:
            Tuple ``(dt, t_tensors)`` where ``dt = -1.0 / steps``.
        """
        import torch

        n = int(steps)
        if not (1 <= n <= 50):
            raise ValueError(f"Unsupported num_steps={n} (expected 1..50)")
        sched = self._schedule_cache.get(n)
        if sched is None:
            dt = -1.0 / float(n)
            t_tensors = [
                torch.full((1,), float(1.0 + i * dt), device="cuda:0", dtype=torch.float32)
                for i in range(n)
            ]
            sched = (dt, t_tensors)
            self._schedule_cache[n] = sched
        return sched

    def _predict_stage2_chunk(self, feat: dict[str, np.ndarray]) -> np.ndarray:
        """Run the loaded Stage 2 actor on extracted features and unnormalize to physical units.

        Shared by both :meth:`run_warmup` and :meth:`handle_task` so warmup exercises the
        exact same tensor layout, normalizer, and deterministic forward pass as production.

        Args:
            feat: Feature dictionary from :meth:`extract_rlt_features`.

        Returns:
            Float32 physical action chunk of shape ``[exec_horizon, 7]`` (6 deg + 1 mm).
        """
        import torch

        assert self.stage2_policy is not None
        s2_proprio = self.stage2_normalizer.normalize_state(feat["proprio"])
        s2_ref = self.stage2_normalizer.normalize(feat["proprio"], feat["ref_chunk"][: self.exec_horizon])
        obs_t = {
            "z_rl": torch.from_numpy(feat["z_rl"][None, ...]).to("cuda:0"),
            "proprio": torch.from_numpy(s2_proprio[None, ...]).to("cuda:0"),
            "ref_chunk": torch.from_numpy(s2_ref[None, ...]).to("cuda:0"),
        }
        with torch.no_grad():
            act_norm, _, _ = self.stage2_policy.sac_forward(obs_t, deterministic=True)
        act_norm_np = act_norm[0].detach().cpu().numpy().reshape(self.exec_horizon, 7)
        return self.stage2_normalizer.unnormalize(feat["proprio"], act_norm_np)

    def reload_stage2(self, ckpt_path: str) -> dict[str, Any]:
        """Atomically swap the Stage 2 policy weights and normalizer on this GPU.

        Args:
            ckpt_path: Path to the new Stage 2 ``.pt`` checkpoint.

        Returns:
            Dictionary describing the loaded checkpoint metadata and swap latency.
        """
        t0 = time.monotonic()
        policy, normalizer, meta = load_stage2_checkpoint(
            ckpt_path,
            fallback_normalizer=self.normalizer,
            exec_horizon=self.exec_horizon,
            expected_num_steps=self.num_steps,
            expected_stage1_checkpoint=self.stage1_checkpoint,
            allow_stage1_mismatch=self.allow_stage1_mismatch,
            device="cuda:0",
        )
        self.stage2_policy = policy
        self.stage2_normalizer = normalizer
        self.stage2_ckpt_path = str(Path(ckpt_path))
        self.stage2_norm_mode = normalizer.mode
        self.stage2_step = int(meta["step"]) if "step" in meta else None
        self.stage2_exp_name = str(meta["exp_name"]) if "exp_name" in meta else None
        return {
            "stage2_ckpt": self.stage2_ckpt_path,
            "stage2_norm_mode": self.stage2_norm_mode,
            "stage2_step": self.stage2_step,
            "stage2_exp_name": self.stage2_exp_name,
            "stage2_act_span": [round(float(x), 3) for x in self.stage2_normalizer.span],
            "reload_ms": 1000.0 * (time.monotonic() - t0),
        }

    def extract_rlt_features(
        self,
        front_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        state_deg_mm: np.ndarray,
        prompt: str,
        *,
        noise_seed: int | None = None,
        num_steps: int | None = None,
    ) -> dict[str, np.ndarray]:
        """Run Stage 1 prefix encoding and flow-matching denoising for one observation.

        Args:
            front_rgb: Front camera RGB uint8 image ``[H, W, 3]``.
            wrist_rgb: Wrist camera RGB uint8 image ``[H, W, 3]``.
            state_deg_mm: Current 7-D proprioceptive state ``[6 deg, 1 mm]``.
            prompt: Language task instruction.
            noise_seed: Optional deterministic RNG seed for reproducible parity tests.
            num_steps: Denoising steps; defaults to ``self.num_steps``.

        Returns:
            Dictionary containing ``z_rl`` (``[2048]``), ``proprio`` (``[7]``),
            ``proprio_norm`` (``[7]``), ``ref_chunk`` (``[50, 7]`` physical), and
            ``ref_chunk_norm`` (``[exec_horizon, 7]`` normalized).
        """
        import torch

        with torch.no_grad():
            env_obs = {
                "main_images": torch.from_numpy(np.ascontiguousarray(front_rgb)[None, ...]),
                "wrist_images": torch.from_numpy(np.ascontiguousarray(wrist_rgb)[None, ...]),
                "states": torch.from_numpy(np.asarray(state_deg_mm, dtype=np.float32).reshape(1, 7)),
                "task_descriptions": [prompt],
            }
            observation = self.model.env_obs_to_observation(env_obs)
            prepared_obs = self.preprocess_observation(observation, train=False)

            if self.prefix_cg:
                torch.compiler.cudagraph_mark_step_begin()
            prefix_output, prefix_mask, kv_cache = self.build_prefix_fn(prepared_obs)
            if self.prefix_cg:
                prefix_output = prefix_output.clone()
                prefix_mask = prefix_mask.clone()
                kv_cache = _clone_nested_tensors(kv_cache)

            if self.suffix_cg:
                torch.compiler.cudagraph_mark_step_begin()
            z_rl = self.encode_z_fn(prefix_output, prefix_mask, prepared_obs.tokenized_prompt).to(
                dtype=torch.float32
            )
            if self.suffix_cg:
                z_rl = z_rl.clone()

            if noise_seed is not None:
                gen = torch.Generator(device="cuda:0")
                gen.manual_seed(int(noise_seed))
                x_t = torch.randn(
                    1, self.model.action_horizon, self.model.action_dim, device="cuda:0", generator=gen
                )
            else:
                x_t = torch.randn(1, self.model.action_horizon, self.model.action_dim, device="cuda:0")

            steps = int(self.num_steps if num_steps is None else num_steps)
            dt, t_tensors = self._get_denoise_schedule(steps)
            for t_tensor in t_tensors:
                if self.suffix_cg:
                    torch.compiler.cudagraph_mark_step_begin()
                v_t = self.denoise_step_fn(prepared_obs, x_t, t_tensor, kv_cache, prefix_mask)
                x_t = x_t + dt * v_t
            model_actions = x_t.clone() if self.suffix_cg else x_t

            ref_chunk = self.model.output_transform(
                {"actions": model_actions, "state": observation.state}
            )["actions"]

            z_np = z_rl[0].detach().cpu().to(torch.float32).numpy().copy()
            proprio = np.asarray(state_deg_mm, dtype=np.float32).reshape(7).copy()
            ref_np = ref_chunk[0].detach().cpu().to(torch.float32).numpy().copy()
            return {
                "z_rl": z_np,
                "proprio": proprio,
                "proprio_norm": self.normalizer.normalize_state(proprio),
                "ref_chunk": ref_np,
                "ref_chunk_norm": self.normalizer.normalize(proprio, ref_np[: self.exec_horizon]),
            }

    def run_warmup(self) -> dict[str, Any]:
        """Compile CUDA Graphs and verify finite outputs on both Stage 1 and Stage 2 paths.

        Returns:
            Warmup telemetry dictionary including steady latencies, VRAM usage, and
            ``finite`` / ``stage2_finite`` health indicators.

        Raises:
            RuntimeError: If Stage 2 produces any non-finite physical action.
        """
        import torch

        torch.cuda.reset_peak_memory_stats()
        state = np.zeros((7,), dtype=np.float32)
        black_480 = np.zeros((480, 640, 3), dtype=np.uint8)
        black_224 = np.zeros((168, 224, 3), dtype=np.uint8)

        t0 = time.monotonic()
        _ = self.extract_rlt_features(black_480, black_480, state, self.default_prompt, num_steps=self.stage1_num_steps)
        torch.cuda.synchronize()
        warm1_ms = (time.monotonic() - t0) * 1000.0

        t1 = time.monotonic()
        _ = self.extract_rlt_features(black_224, black_224, state, self.default_prompt, num_steps=self.stage1_num_steps)
        torch.cuda.synchronize()
        warm2_ms = (time.monotonic() - t1) * 1000.0

        t2 = time.monotonic()
        feat_s1 = self.extract_rlt_features(
            black_224, black_224, state, self.default_prompt, num_steps=self.stage1_num_steps
        )
        torch.cuda.synchronize()
        steady_s1_ms = (time.monotonic() - t2) * 1000.0

        t3 = time.monotonic()
        feat = (
            self.extract_rlt_features(black_224, black_224, state, self.default_prompt, num_steps=self.num_steps)
            if self.num_steps != self.stage1_num_steps
            else feat_s1
        )
        s2_finite = True
        if self.stage2_policy is not None:
            s2_phys = self._predict_stage2_chunk(feat)
            s2_finite = bool(np.isfinite(s2_phys).all())
            if not s2_finite:
                raise RuntimeError("Stage 2 warmup produced non-finite physical actions.")
        torch.cuda.synchronize()
        steady_s2_ms = (time.monotonic() - t3) * 1000.0

        return {
            "gpu": self.gpu_label,
            "warm1_ms": warm1_ms,
            "warm2_ms": warm2_ms,
            "steady_ms": steady_s2_ms if self.num_steps != self.stage1_num_steps else steady_s1_ms,
            "steady_s1_ms": steady_s1_ms,
            "steady_s2_ms": steady_s2_ms,
            "stage1_num_steps": self.stage1_num_steps,
            "num_steps": self.num_steps,
            "z_shape": list(feat["z_rl"].shape),
            "z_norm": float(np.linalg.norm(feat["z_rl"])),
            "ref_shape": list(feat["ref_chunk"].shape),
            "finite": bool(
                np.isfinite(feat_s1["ref_chunk"]).all()
                and np.isfinite(feat["ref_chunk"]).all()
                and np.isfinite(feat["z_rl"]).all()
                and s2_finite
            ),
            "stage2_finite": s2_finite,
            "vram_gb": float(torch.cuda.max_memory_allocated() / (1024**3)),
            "stage2_norm_mode": self.stage2_norm_mode,
            "stage2_step": self.stage2_step,
            "stage2_exp_name": self.stage2_exp_name,
            "stage2_act_span": (
                [round(float(x), 3) for x in self.stage2_normalizer.span]
                if self.stage2_policy is not None
                else None
            ),
        }

    def handle_task(self, task: dict[str, Any]) -> dict[str, Any]:
        """Dispatch a worker RPC task (``reload_stage2``, ``infer``, or feature extraction).

        Args:
            task: IPC dictionary sent from :class:`MultiGPUPolicyService`.

        Returns:
            Response dictionary containing timing metrics, ``num_steps_used``,
            decoded features, and (for ``op="infer"``) physical ``actions``.
        """
        import torch

        op = str(task["op"])
        if op == "reload_stage2":
            info = self.reload_stage2(str(task["stage2_ckpt"]))
            return {"ok": True, "gpu": self.gpu_label, **info}

        t0 = time.monotonic()
        front_rgb = _decode_image_rgb(task["front_raw"])
        wrist_rgb = _decode_image_rgb(task["wrist_raw"])
        t_dec = time.monotonic()
        state = np.asarray(task["state"], dtype=np.float32).reshape(7)
        prompt = str(task.get("prompt") or self.default_prompt)
        noise_seed = task.get("noise_seed")
        rlt_switch = bool(task.get("rlt_switch", False))

        use_steps = select_denoise_steps(
            op=op,
            rlt_switch=rlt_switch,
            has_stage2=(self.stage2_policy is not None),
            stage1_num_steps=self.stage1_num_steps,
            stage2_num_steps=self.num_steps,
            explicit_steps=task.get("num_steps"),
        )
        feat = self.extract_rlt_features(
            front_rgb, wrist_rgb, state, prompt, noise_seed=noise_seed, num_steps=use_steps
        )
        torch.cuda.synchronize()
        t_inf = time.monotonic()

        resp: dict[str, Any] = {
            "ok": True,
            "gpu": self.gpu_label,
            "feat": feat,
            "decode_ms": 1000.0 * (t_dec - t0),
            "infer_ms": 1000.0 * (t_inf - t_dec),
            "num_steps_used": use_steps,
        }

        if op == "infer":
            actions = feat["ref_chunk"].copy()
            policy_source = "stage1_vla"
            if self.stage2_policy is not None and rlt_switch:
                actions[: self.exec_horizon] = self._predict_stage2_chunk(feat)
                policy_source = "stage2_actor"
            resp["actions"] = actions
            resp["policy_source"] = policy_source
            resp["stage2_norm_mode"] = self.stage2_norm_mode
            resp["worker_total_ms"] = 1000.0 * (time.monotonic() - t0)
        return resp
