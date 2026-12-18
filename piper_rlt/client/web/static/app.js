/* Pi-RLT Daylight Precision Robotics Workstation Controller */

(function () {
  "use strict";

  const JOINTS = ["J1", "J2", "J3", "J4", "J5", "J6", "夹爪"];

  const PHASE_LABEL = {
    initializing: "初始化中",
    idle: "待机就绪",
    running: "AI 运行 · 30Hz",
    paused_align: "已暂停",
    aligning_teacher: "主臂 0xFC 慢速对齐",
    teacher_wait: "等待主臂首帧 CAN",
    teacher: "示教直连 · 200Hz",
    moving: "回初始位",
    saving: "异步入队存盘",
    discarding: "已作废",
    abort: "安全锁止",
    exiting: "安全退出",
  };

  const els = {
    root: document.documentElement,
    phaseText: document.getElementById("phase-text"),
    modelMeta: document.getElementById("model-meta"),
    epTitle: document.getElementById("ep-title"),
    alignMax: document.getElementById("align-max"),
    alignGrip: document.getElementById("align-grip"),
    alignGate: document.getElementById("align-gate"),
    alignRows: document.getElementById("align-rows"),
    kpiFrames: document.getElementById("kpi-frames"),
    kpiElapsed: document.getElementById("kpi-elapsed"),
    kpiCrit: document.getElementById("kpi-crit"),
    kpiCritState: document.getElementById("kpi-crit-state"),
    kpiSaved: document.getElementById("kpi-saved"),
    kpiOkFail: document.getElementById("kpi-okfail"),
    compDetail: document.getElementById("comp-detail"),
    segPre: document.getElementById("seg-pre"),
    segCrit: document.getElementById("seg-crit"),
    segInt: document.getElementById("seg-int"),
    teacherStatus: document.getElementById("teacher-status"),
    policyReadout: document.getElementById("policy-readout"),
    btnA: document.getElementById("btn-a"),
    btnT: document.getElementById("btn-t"),
    btnS: document.getElementById("btn-s"),
    labelS: document.getElementById("label-s"),
    btnP: document.getElementById("btn-p"),
    btnV: document.getElementById("btn-v"),
    vlaRecBadge: document.getElementById("vla-rec-badge"),
    btnB: document.getElementById("btn-b"),
    critBadge: document.getElementById("crit-badge"),
    btnN: document.getElementById("btn-n"),
    evalBadge: document.getElementById("eval-badge"),
    btnC: document.getElementById("btn-c"),
    btnF: document.getElementById("btn-f"),
    btnX: document.getElementById("btn-x"),
    labelX: document.getElementById("label-x"),
    btnR: document.getElementById("btn-r"),
    mRtt: document.getElementById("m-rtt"),
    mGpu: document.getElementById("m-gpu"),
    mD0: document.getElementById("m-d0"),
    nodeMetrics: document.getElementById("node-metrics"),
    cmdToast: document.getElementById("cmd-toast"),
  };

  let toastTimer = null;

  function tone(absVal, warnVal, okVal) {
    if (absVal <= okVal) return "ok";
    if (absVal <= warnVal) return "warn";
    return "bad";
  }

  function fmtSigned(val, unit, dec) {
    if (val === null || val === undefined || Number.isNaN(val)) return "--" + unit;
    return (val >= 0 ? "+" : "") + Number(val).toFixed(dec) + unit;
  }

  function fmtVal(val, unit, dec) {
    if (val === null || val === undefined || Number.isNaN(val)) return "--";
    return Number(val).toFixed(dec) + unit;
  }

  function showToast(msg) {
    if (!els.cmdToast) return;
    els.cmdToast.textContent = msg;
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      els.cmdToast.textContent = "就绪";
    }, 3000);
  }

  function renderTelemetry(data) {
    const st = data.state || {};
    const srv = data.server || {};
    const phase = st.phase || "idle";
    const critOn = Boolean(st.record_enabled);
    const rlEvalOn = Boolean(st.rlt_switch) && !critOn;
    const total = Number(st.frame_count || 0);
    const critFrames = Number(st.rlt_switch_frames || 0);
    const intFrames = Number(st.intervention_frames || 0);
    const tMode = st.teacher_mode || "OFF";

    els.root.setAttribute("data-phase", phase);
    els.root.setAttribute("data-crit", critOn ? "on" : "off");
    els.root.setAttribute("data-teacher", tMode);

    els.phaseText.textContent = PHASE_LABEL[phase] || st.phase_label || phase;
    const gpus = Array.isArray(srv.devices) ? srv.devices.length : 0;
    els.modelMeta.textContent =
      (srv.config_name || "pi05") + " · " + (srv.checkpoint || "ckpt") + (gpus ? " · " + gpus + " GPU" : "");
    els.epTitle.textContent = "EP " + String(st.ep_counter || 0).padStart(2, "0");

    els.kpiFrames.textContent = String(total);
    els.kpiElapsed.textContent = Number(st.ep_elapsed_s || 0).toFixed(1) + " s";

    const vlaRecOn = critOn && !Boolean(st.rlt_switch);
    const rlRecOn = critOn && Boolean(st.rlt_switch);
    els.kpiCrit.textContent = critOn ? String(vlaRecOn ? total : critFrames) : rlEvalOn ? "RL" : "--";
    els.kpiCrit.classList.toggle("is-crit", critOn);
    els.kpiCritState.textContent = vlaRecOn
      ? "纯VLA录帧中（[V]存盘）"
      : rlRecOn
        ? "RL录帧中（[B]存盘）"
        : rlEvalOn
          ? "RL纯测中（不录帧）"
          : "演示模式（不录帧）";

    const savePending = Number(st.save_pending || 0);
    const saveFailed = Number(st.save_failed || 0);
    els.kpiSaved.textContent = String(Number(st.local_saved_eps || 0));
    let savedSub = "成 " + Number(st.session_ok || 0) + " · 败 " + Number(st.session_fail || 0);
    if (savePending > 0) savedSub += " · 存盘 " + savePending;
    if (saveFailed > 0) savedSub += " · 异常 " + saveFailed;
    els.kpiOkFail.textContent = savedSub;

    // Stacked frame composition bar
    const preFrames = Math.max(0, total - critFrames);
    const aiCritFrames = Math.max(0, critFrames - intFrames);
    els.compDetail.textContent = "AI常规 " + preFrames + " · 关键段 " + critFrames + " · 示教 " + intFrames;
    if (total > 0) {
      const pPre = (preFrames / total) * 100;
      const pInt = (Math.min(intFrames, total) / total) * 100;
      const pCrit = Math.max(0, 100 - pPre - pInt);
      els.segPre.style.width = pPre.toFixed(1) + "%";
      els.segCrit.style.width = (aiCritFrames > 0 ? pCrit : 0).toFixed(1) + "%";
      els.segInt.style.width = pInt.toFixed(1) + "%";
    } else {
      els.segPre.style.width = "0%";
      els.segCrit.style.width = "0%";
      els.segInt.style.width = "0%";
    }

    // Teacher hardware status readout
    const followTxt =
      phase === "teacher"
        ? "200Hz 直接跟随中"
        : phase === "teacher_wait"
          ? "等待首帧 CAN"
          : phase === "aligning_teacher"
            ? "慢速对齐中"
            : "待命";
    els.teacherStatus.textContent =
      tMode === "0xFA"
        ? "0xFA 示教主臂 · " + followTxt
        : tMode === "0xFC"
          ? "0xFC 从臂锁稳 · " + followTxt
          : "未启用主臂";

    els.policyReadout.textContent =
      (st.policy_source || "stage1_vla") + " · CHK " + String(st.chunk_id || 0).padStart(3, "0");

    const rtt = st.last_rtt_ms != null ? Math.round(st.last_rtt_ms) + " ms" : "-- ms";
    const gpu = st.last_gpu_ms != null ? Math.round(st.last_gpu_ms) + " ms" : "-- ms";
    const d0 = st.delta0_max != null ? Number(st.delta0_max).toFixed(1) + "°" : "--°";
    if (els.mRtt) els.mRtt.textContent = rtt;
    if (els.mGpu) els.mGpu.textContent = gpu;
    if (els.mD0) els.mD0.textContent = d0;
    const hz = data.control_hz || 30;
    const h = data.exec_horizon || 10;
    els.nodeMetrics.textContent = hz + "Hz 流式编码 (H=" + h + ") · 200Hz 直接跟随 · 后台异步存盘";
  }

  function renderCameras(data) {
    const cams = data.cameras || {};
    ["front", "wrist"].forEach((role) => {
      const info = cams[role] || {};
      const rateEl = document.getElementById("rate-" + role);
      const phEl = document.getElementById("ph-" + role);
      if (rateEl) {
        rateEl.textContent = info.fps ? Number(info.fps).toFixed(1) + " FPS" : "-- FPS";
      }
      if (phEl) {
        phEl.classList.toggle("hidden", Boolean(info.ready));
      }
    });
  }

  function renderAlignment(data) {
    const al = data.alignment || {};
    const maxDiff = al.max_joint_diff_deg;
    const gripDiff = al.gripper_diff_mm;

    if (!al.enabled) {
      els.alignMax.textContent = "纯模型模式";
      els.alignGrip.textContent = "主臂未启用";
      els.alignGate.textContent = "";
    } else if (!al.teacher_ready) {
      els.alignMax.textContent = "等待主臂 CAN 帧";
      els.alignGrip.textContent = "--";
      els.alignGate.className = "gate-text is-warn";
      els.alignGate.textContent = "轻动主臂或按 [A]";
    } else {
      els.alignMax.textContent = "最大偏差 " + Number(maxDiff).toFixed(1) + "°";
      els.alignGrip.textContent = "夹爪差 " + fmtSigned(gripDiff, "mm", 1);
      els.alignGate.className = "gate-text " + (maxDiff <= 3.0 ? "is-ok" : "is-warn");
      els.alignGate.textContent = maxDiff <= 3.0 ? "贴合 ≤ 3.0°" : "偏差 " + Number(maxDiff).toFixed(1) + "° (直连无限制)";
    }

    const stu = Array.isArray(al.student) ? al.student : [];
    const tea = Array.isArray(al.teacher) ? al.teacher : [];
    const del = Array.isArray(al.delta) ? al.delta : [];

    els.alignRows.innerHTML = JOINTS.map((label, idx) => {
      const isGrip = idx === 6;
      const unit = isGrip ? "mm" : "°";
      const dec = 1;
      const fullScale = isGrip ? 35.0 : 15.0;
      const dRaw = del[idx];

      let left = 50;
      let width = 0;
      let cls = "ok";
      if (dRaw != null && !Number.isNaN(dRaw)) {
        const clamped = Math.max(-fullScale, Math.min(fullScale, Number(dRaw)));
        const pct = (Math.abs(clamped) / fullScale) * 50;
        width = Math.max(2, pct);
        left = clamped >= 0 ? 50 : 50 - width;
        cls = isGrip ? tone(Math.abs(dRaw), 20.0, 6.0) : tone(Math.abs(dRaw), 8.0, 3.0);
      }

      return (
        '<div class="joint-row" role="listitem">' +
        '<span class="j-name">' + label + "</span>" +
        '<span class="j-pos num">' + fmtVal(tea[idx], unit, dec) + "</span>" +
        '<span class="j-pos num">' + fmtVal(stu[idx], unit, dec) + "</span>" +
        '<div class="j-track">' +
        '<div class="j-safe"></div>' +
        '<div class="j-zero"></div>' +
        '<div class="j-fill ' + cls + '" style="left:' + left.toFixed(1) + "%;width:" + width.toFixed(1) + '%"></div>' +
        "</div>" +
        '<span class="j-delta num ' + cls + '">' + fmtSigned(dRaw, unit, dec) + "</span>" +
        "</div>"
      );
    }).join("");
  }

  function renderControls(data) {
    const st = data.state || {};
    const phase = st.phase || "idle";
    const tMode = st.teacher_mode || "OFF";
    const inEp = ["running", "paused_align", "aligning_teacher", "teacher_wait", "teacher", "saving"].includes(phase);
    const hasTeacher = Boolean(data.enable_teacher);
    const critOn = Boolean(st.record_enabled);
    const rlEvalOn = Boolean(st.rlt_switch) && !critOn;
    const critFrames = Number(st.rlt_switch_frames || 0);

    // Master arm physical mode highlight (0xFC vs 0xFA)
    els.btnA.classList.toggle("is-active", hasTeacher && (tMode === "0xFC" || phase === "aligning_teacher"));
    els.btnT.classList.toggle("is-active", hasTeacher && (tMode === "0xFA" || phase === "teacher" || phase === "teacher_wait"));

    els.btnS.classList.toggle("is-active", phase === "running");
    els.btnP.classList.toggle("is-active", phase === "paused_align");
    els.labelS.textContent = phase === "idle" ? "纯演示 (不录)" : "AI 运行";

    const vlaRecOn = critOn && !Boolean(st.rlt_switch);
    const rlRecOn = critOn && Boolean(st.rlt_switch);
    const total = Number(st.frame_count || 0);
    if (els.btnV) {
      els.btnV.classList.toggle("is-active", vlaRecOn);
      els.btnV.setAttribute("aria-checked", vlaRecOn ? "true" : "false");
      els.btnV.disabled = phase === "moving" || critOn;
    }
    if (els.vlaRecBadge) {
      els.vlaRecBadge.textContent = vlaRecOn ? total + " 帧" : critOn ? "RL录帧中" : "未激活";
    }

    els.btnB.classList.toggle("is-active", rlRecOn);
    els.btnB.setAttribute("aria-checked", rlRecOn ? "true" : "false");
    els.critBadge.textContent = rlRecOn ? critFrames + " 帧" : critOn ? "VLA录帧中" : "未激活";

    if (els.btnN) {
      els.btnN.classList.toggle("is-active", rlEvalOn);
      els.btnN.setAttribute("aria-checked", rlEvalOn ? "true" : "false");
      els.btnN.disabled = !inEp || critOn;
    }
    if (els.evalBadge) {
      els.evalBadge.textContent = rlEvalOn ? "Stage 2 纯测中" : critOn ? "录帧中禁用" : "关闭";
    }

    els.btnA.disabled = !hasTeacher;
    els.btnT.disabled = !hasTeacher;
    els.btnP.disabled = !inEp;
    els.btnB.disabled = phase === "moving" || critOn;
    // Save buttons [C]/[F] ONLY enabled when [B] recording is active!
    els.btnC.disabled = !inEp || !critOn;
    els.btnF.disabled = !inEp || !critOn;
    els.btnX.disabled = !inEp;
    if (els.labelX) {
      els.labelX.textContent = critOn ? "作废" : "结束演示";
    }
    // [R] return-home works in idle AND during no-record demo ([N] / pre-[B]); locked only while [B] recording!
    els.btnR.disabled = phase === "moving" || (inEp && critOn);
  }

  async function sendKey(key) {
    try {
      const res = await fetch("/api/key", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ key }),
      });
      const payload = await res.json();
      if (!res.ok || !payload.ok) {
        showToast(payload.error || "操作被拒绝");
      } else {
        showToast("已执行 " + String(payload.key || key).toUpperCase());
      }
    } catch (_) {
      showToast("连接断开");
    }
  }

  function bindInputs() {
    document.querySelectorAll("[data-key]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (!btn.disabled) {
          sendKey(btn.getAttribute("data-key"));
        }
      });
    });

    const KEY_MAP = {
      s: "s",
      Enter: "enter",
      v: "v",
      a: "a",
      t: "t",
      " ": "space",
      p: "p",
      b: "b",
      n: "n",
      c: "c",
      f: "f",
      x: "x",
      r: "r",
      q: "q",
    };

    window.addEventListener("keydown", (ev) => {
      if (ev.repeat) return;
      if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
      const tag = (ev.target && ev.target.tagName) || "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      const raw = ev.key === " " || ev.key === "Enter" ? ev.key : String(ev.key || "").toLowerCase();
      const mapped = KEY_MAP[raw];
      if (!mapped) return;
      ev.preventDefault();
      // Honor button disabled state for keyboard shortcuts too (e.g. [C]/[F] locked before [B], [R] locked during [B])
      const btnKey = mapped === "enter" ? "s" : mapped === "p" ? "space" : mapped;
      const btn = document.querySelector('[data-key="' + btnKey + '"]');
      if (btn && btn.disabled) return;
      sendKey(mapped);
    });
  }

  async function pollOnce() {
    try {
      const res = await fetch("/api/state", { cache: "no-store" });
      if (!res.ok) return;
      const data = await res.json();
      renderTelemetry(data);
      renderCameras(data);
      renderAlignment(data);
      renderControls(data);
    } catch (_) {}
  }

  bindInputs();
  pollOnce();
  setInterval(pollOnce, 180);
})();
