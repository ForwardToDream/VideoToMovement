"""CLI entry point for live real-time webcam/video -> humanoid SONIC MuJoCo imitation.

Usage:
    python -m streaming_movement --camera 0
    python -m streaming_movement --video path/to/video.mp4 --filter balanced --delay-ms 60

Hotkeys inside window:
    f       : Cycle anti-tremor filter preset (balanced -> fast -> smooth -> raw)
    m       : Toggle Mirror Mode (face-to-face mirror <-> direct mapping)
    1 / 2   : Switch MediaPipe Lite / Full
    l       : Cycle buffer cursor delay (60 ms -> 120 ms -> 200 ms)
    r / SPC : Recalibrate scale/floor & reset robot upright
    [ / ]   : Orbit camera left / right
    + / -   : Zoom camera in / out
    q / ESC : Quit
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import threading
import time
from typing import List, Optional

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import cv2
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from video_to_movement.common import load_robot_config
from video_to_movement.control import load_control_config

from .filters import FilterPreset
from .live_buffer import LiveBufferConfig, LiveSonicReferenceBuffer, SonicRefFrame, StreamingSonicPolicy
from .retargeter import CausalKinodynamicRetargeter, CausalRetargetConfig
from .vision import MediaPipePoseFrontend, MediaPipeVariant

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_ROBOT_CFG = _REPO_ROOT / "config/robots/roban_s17/robot_roban_s17.yaml"
_DEFAULT_RETARGET_CFG = _REPO_ROOT / "config/robots/roban_s17/retargeting_roban_s17.yaml"
_DEFAULT_CONTROL_CFG = _REPO_ROOT / "config/robots/roban_s17/control_roban_s17.yaml"

_MP_EDGES = (
    (11, 12), (11, 23), (12, 24), (23, 24),
    (11, 13), (13, 15), (15, 19),
    (12, 14), (14, 16), (16, 20),
    (23, 25), (25, 27), (27, 31),
    (24, 26), (26, 28), (28, 32),
)


def _draw_2d_skeleton(img: np.ndarray, k2d_norm: np.ndarray | None, mirror_display: bool) -> None:
    if k2d_norm is None:
        return
    h, w = img.shape[:2]
    pts = []
    for i in range(len(k2d_norm)):
        nx, ny, vis = float(k2d_norm[i, 0]), float(k2d_norm[i, 1]), float(k2d_norm[i, 2])
        if mirror_display:
            nx = 1.0 - nx
        pts.append((int(round(nx * w)), int(round(ny * h)), vis))

    for a, b in _MP_EDGES:
        if pts[a][2] < 0.35 or pts[b][2] < 0.35:
            continue
        if a in (11, 13, 15, 23, 25, 27) and b in (13, 15, 19, 25, 27, 31):
            col = (80, 230, 120)
        elif a in (12, 14, 16, 24, 26, 28) and b in (14, 16, 20, 26, 28, 32):
            col = (60, 170, 255)
        else:
            col = (240, 240, 240)
        cv2.line(img, (pts[a][0], pts[a][1]), (pts[b][0], pts[b][1]), col, 2, cv2.LINE_AA)

    for idx in (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 31, 32):
        if pts[idx][2] >= 0.35:
            cv2.circle(img, (pts[idx][0], pts[idx][1]), 4, (255, 255, 255), -1, cv2.LINE_AA)


def _fit_panel(bgr: np.ndarray, width: int, height: int) -> np.ndarray:
    h, w = bgr.shape[:2]
    if w == width and h == height:
        return bgr.copy()
    scale = min(width / max(w, 1), height / max(h, 1))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    out = np.zeros((height, width, 3), dtype=np.uint8)
    y0, x0 = (height - nh) // 2, (width - nw) // 2
    out[y0 : y0 + nh, x0 : x0 + nw] = resized
    return out


class _SharedStreamState:
    def __init__(
        self,
        *,
        model_variant: MediaPipeVariant,
        mirror_mode: bool,
        delay_ms: float,
        filter_preset: FilterPreset,
    ) -> None:
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.model_variant: MediaPipeVariant = model_variant
        self.mirror_mode = mirror_mode
        self.delay_ms = float(delay_ms)
        self.filter_preset: FilterPreset = filter_preset
        self.recal_requested = True
        self.epoch = 0

        self.latest_frame_bgr: Optional[np.ndarray] = None
        self.latest_k2d: Optional[np.ndarray] = None
        self.latest_state = "WAITING"
        self.latest_qpos_init: Optional[np.ndarray] = None
        self.vision_ms = 0.0
        self.retarget_ms = 0.0
        self.vision_fps = 0.0
        self.upper_obs = 1.0
        self.lower_obs = 1.0
        self.vision_error: Optional[str] = None
        self.frames_processed = 0


def _vision_worker(
    source: int | str,
    state: _SharedStreamState,
    buf: LiveSonicReferenceBuffer,
    *,
    robot_cfg_path: Path,
    retarget_cfg_path: Path,
    ctrl_cfg,
    input_width: int,
    pace_video: bool,
) -> None:
    is_file = isinstance(source, str)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        with state.lock:
            state.vision_error = f"Cannot open video source: {source}"
        return
    if not is_file:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if src_fps < 5.0 or src_fps > 120.0:
        src_fps = 30.0
    frame_interval = 1.0 / src_fps

    active_variant = ""
    active_filter = ""
    active_mirror: Optional[bool] = None
    frontend: Optional[MediaPipePoseFrontend] = None
    retargeter: Optional[CausalKinodynamicRetargeter] = None
    fps_win: List[float] = []
    next_video_t = time.perf_counter()

    try:
        while not state.stop_event.is_set():
            with state.lock:
                want_variant = state.model_variant
                want_mirror = state.mirror_mode
                want_filter = state.filter_preset
                want_recal = state.recal_requested
                if want_recal:
                    state.recal_requested = False

            if frontend is None or want_variant != active_variant:
                if frontend is not None:
                    frontend.close()
                frontend = MediaPipePoseFrontend(variant=want_variant, input_width=input_width)
                active_variant = want_variant

            if retargeter is None or active_mirror != want_mirror or active_filter != want_filter or want_recal:
                rcfg = CausalRetargetConfig(filter_preset=want_filter, mirror_mode=want_mirror)
                retargeter = CausalKinodynamicRetargeter(robot_cfg_path, retarget_cfg_path, ctrl_cfg, cfg=rcfg)
                active_mirror = want_mirror
                active_filter = want_filter
                want_recal = True

            ok, bgr = cap.read()
            if not ok:
                if is_file:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                time.sleep(0.005)
                continue

            t_now = time.perf_counter()
            vres = frontend.infer(bgr, t_now)
            sout = retargeter.step(vres.kpts_24, t_now, valid=vres.valid, kpts_conf=vres.kpts_conf)
            sf_out = sout.sonic_frame

            with state.lock:
                state.latest_frame_bgr = bgr
                state.latest_k2d = vres.kpts_2d_norm if vres.valid else None
                state.vision_ms = vres.latency_ms
                state.retarget_ms = sout.compute_ms
                state.upper_obs = sout.upper_obs
                state.lower_obs = sout.lower_obs
                state.latest_state = sout.state if sout.valid else "WAITING"
                state.frames_processed += 1

                if sout.valid:
                    if want_recal or state.latest_qpos_init is None:
                        state.epoch += 1
                        cur_epoch = state.epoch
                        state.latest_qpos_init = sout.qpos_xml.copy()
                        pre_n = max(4, int(math.ceil((buf.cfg.cursor_delay_s + 0.08) / buf.cfg.policy_dt)))
                        for k in range(pre_n, -1, -1):
                            zero_f = SonicRefFrame(
                                pos=sf_out.pos.copy(),
                                quat=sf_out.quat.copy(),
                                jpos=sf_out.jpos.copy(),
                                jvel=np.zeros_like(sf_out.jvel),
                            )
                            buf.push(t_now - k * buf.cfg.policy_dt, zero_f, valid=True, calibrated=True, epoch=cur_epoch)
                    else:
                        buf.push(t_now, sf_out, valid=True, calibrated=True, epoch=state.epoch)

            fps_win.append(t_now)
            while len(fps_win) > 2 and (t_now - fps_win[0]) > 1.0:
                fps_win.pop(0)
            if len(fps_win) >= 2:
                with state.lock:
                    state.vision_fps = (len(fps_win) - 1) / max(fps_win[-1] - fps_win[0], 1e-3)

            if is_file and pace_video:
                next_video_t += frame_interval
                rem = next_video_t - time.perf_counter()
                if rem > 0.001:
                    time.sleep(rem)
                elif rem < -0.2:
                    next_video_t = time.perf_counter()
    except Exception as exc:
        with state.lock:
            state.vision_error = str(exc)
    finally:
        if frontend is not None:
            frontend.close()
        cap.release()


def _reset_mujoco_robot(
    model: mj.MjModel,
    data: mj.MjData,
    policy: StreamingSonicPolicy,
    qpos_xml: np.ndarray,
    n_dof: int,
) -> None:
    mj.mj_resetData(model, data)
    data.qpos[: 7 + n_dof] = qpos_xml
    mj.mj_forward(model, data)
    policy.reset(qpos_xml[7 : 7 + n_dof])


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time webcam/video -> humanoid SONIC MuJoCo imitation.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0).")
    parser.add_argument("--video", type=str, default=None, help="Optional video file instead of webcam.")
    parser.add_argument("--robot-config", type=Path, default=_DEFAULT_ROBOT_CFG)
    parser.add_argument("--retarget-config", type=Path, default=_DEFAULT_RETARGET_CFG)
    parser.add_argument("--control-config", type=Path, default=_DEFAULT_CONTROL_CFG)
    parser.add_argument("--model", choices=["lite", "full"], default="lite", help="MediaPipe variant.")
    parser.add_argument(
        "--filter",
        choices=["balanced", "fast", "smooth", "raw"],
        default="balanced",
        help="Anti-tremor causal filter preset (hot-switchable via 'f').",
    )
    parser.add_argument("--delay-ms", type=float, default=60.0, help="Reference cursor delay in ms.")
    parser.add_argument("--no-mirror", action="store_true", help="Disable face-to-face Mirror Mode.")
    parser.add_argument("--width", type=int, default=640, help="Vision inference input width.")
    parser.add_argument("--panel-size", type=str, default="640x480", help="Per-panel render size WxH.")
    parser.add_argument("--record", type=str, default=None, help="Optional MP4 path to record session.")
    parser.add_argument("--headless-frames", type=int, default=0, help="Run N render frames headlessly.")
    args = parser.parse_args()

    pw, ph = (int(x) for x in args.panel_size.lower().split("x"))
    robot_cfg = load_robot_config(args.robot_config)
    ctrl_cfg = load_control_config(args.control_config, args.robot_config)
    policy = StreamingSonicPolicy(ctrl_cfg.rl_policy_checkpoint, ctrl_cfg, n_ort_threads=4)
    n_dof = len(robot_cfg.xml_order)

    buf = LiveSonicReferenceBuffer(LiveBufferConfig(cursor_delay_s=args.delay_ms / 1000.0, extrapolation_mode="clamp"))
    state = _SharedStreamState(
        model_variant=args.model,
        mirror_mode=not args.no_mirror,
        delay_ms=args.delay_ms,
        filter_preset=args.filter,
    )

    source: int | str = args.video if args.video is not None else int(args.camera)
    vis_thread = threading.Thread(
        target=_vision_worker,
        args=(source, state, buf),
        kwargs={
            "robot_cfg_path": args.robot_config,
            "retarget_cfg_path": args.retarget_config,
            "ctrl_cfg": ctrl_cfg,
            "input_width": args.width,
            "pace_video": (args.headless_frames == 0),
        },
        daemon=True,
    )
    vis_thread.start()

    model = mj.MjModel.from_xml_path(str(ctrl_cfg.mjcf_xml))
    model.opt.timestep = ctrl_cfg.sim_dt
    data = mj.MjData(model)
    renderer = mj.Renderer(model, height=ph, width=pw)

    cam = mj.MjvCamera()
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.azimuth = 180.0
    cam.elevation = -12.0
    cam.distance = 2.35
    cam.lookat[:] = [0.0, 0.0, 0.72]

    q_stand = np.zeros(7 + n_dof, dtype=np.float64)
    q_stand[2] = robot_cfg.kinodynamic_geometry.nominal_pelvis_height_m
    q_stand[3] = 1.0
    _reset_mujoco_robot(model, data, policy, q_stand, n_dof)

    sonic_cfg = ctrl_cfg.rl_tracker.sonic
    head_kp, head_kd, head_lim = sonic_cfg.head_pd_kp, sonic_cfg.head_pd_kd, sonic_cfg.head_torque_limit_nm
    n_act = int(model.nu)
    policy_dt = 0.02
    substeps = max(1, int(round(policy_dt / ctrl_cfg.sim_dt)))

    writer = None
    if args.record:
        rec_path = Path(args.record)
        rec_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(rec_path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (pw * 2, ph))

    robot_label = robot_cfg.name or "Humanoid"
    win_name = f"{robot_label} Streaming Imitation (f:Filter | m:Mirror | 1/2:Lite/Full | l:Delay | r:Reset | q:Quit)"
    if args.headless_frames == 0:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, pw * 2, ph)

    applied_epoch = 0
    fell_since: Optional[float] = None
    sonic_ms = sim_ms = render_ms = 0.0
    rendered_frames = tick = 0
    next_tick_t = time.perf_counter()
    delay_cycle = [60.0, 120.0, 200.0]
    filter_cycle: List[FilterPreset] = ["balanced", "fast", "smooth", "raw"]

    try:
        while True:
            with state.lock:
                verr = state.vision_error
                cur_epoch = state.epoch
                q_init = state.latest_qpos_init.copy() if state.latest_qpos_init is not None else None
                mirror_on = state.mirror_mode
                model_var = state.model_variant
                filter_preset = state.filter_preset
                delay_ms = state.delay_ms
                v_ms, r_ms, v_fps = state.vision_ms, state.retarget_ms, state.vision_fps
                u_obs, l_obs = state.upper_obs, state.lower_obs
                t_state = state.latest_state
                cam_bgr = state.latest_frame_bgr.copy() if state.latest_frame_bgr is not None else None
                cam_k2d = state.latest_k2d.copy() if state.latest_k2d is not None else None

            if verr is not None:
                raise RuntimeError(verr)

            if cur_epoch != applied_epoch and q_init is not None:
                _reset_mujoco_robot(model, data, policy, q_init, n_dof)
                applied_epoch = cur_epoch
                fell_since = None

            if applied_epoch > 0:
                t_now = time.perf_counter()
                with state.lock:
                    window, _ = buf.sample_window(t_now, policy.future_steps)
                if window:
                    t_p0 = time.perf_counter()
                    policy.step_policy(data.qpos, data.qvel, window)
                    sonic_ms = (time.perf_counter() - t_p0) * 1000.0

                    t_m0 = time.perf_counter()
                    for _ in range(substeps):
                        tau, _ = policy.compute_pd_torques(data.qpos, data.qvel)
                        data.ctrl[: len(tau)] = tau
                        if n_act > len(tau):
                            n_p = n_act - len(tau)
                            hq = data.qpos[7 + n_dof : 7 + n_dof + n_p]
                            hv = data.qvel[6 + n_dof : 6 + n_dof + n_p]
                            data.ctrl[len(tau) :] = np.clip(-head_kp * hq - head_kd * hv, -head_lim, head_lim)
                        mj.mj_step(model, data)
                    sim_ms = (time.perf_counter() - t_m0) * 1000.0

                    qw, qx, qy, qz = data.qpos[3:7]
                    r_mat = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
                    tilt_rad = math.acos(max(-1.0, min(1.0, float(r_mat[2, 2]))))
                    is_fallen = (
                        float(data.qpos[2]) < ctrl_cfg.fall_min_base_height_m
                        or tilt_rad > ctrl_cfg.fall_max_roll_pitch_rad
                    )
                    if is_fallen:
                        if fell_since is None:
                            fell_since = t_now
                        elif (t_now - fell_since) >= 1.5:
                            with state.lock:
                                state.recal_requested = True
                            fell_since = None
                    else:
                        fell_since = None

            if tick % 2 == 0:
                t_r0 = time.perf_counter()
                cam.lookat[0] = 0.85 * cam.lookat[0] + 0.15 * float(data.qpos[0])
                cam.lookat[1] = 0.85 * cam.lookat[1] + 0.15 * float(data.qpos[1])
                cam.lookat[2] = 0.72

                renderer.update_scene(data, camera=cam)
                sim_bgr = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)

                if cam_bgr is not None:
                    left_raw = cv2.flip(cam_bgr, 1) if mirror_on else cam_bgr
                    _draw_2d_skeleton(left_raw, cam_k2d, mirror_display=mirror_on)
                    left_panel = _fit_panel(left_raw, pw, ph)
                else:
                    left_panel = np.zeros((ph, pw, 3), dtype=np.uint8)
                    cv2.putText(
                        left_panel, "Starting camera...", (pw // 4, ph // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (220, 220, 220), 2,
                    )

                canvas = np.hstack([left_panel, sim_bgr])
                render_ms = (time.perf_counter() - t_r0) * 1000.0

                e2e_ms = v_ms + r_ms + delay_ms
                overlay = canvas.copy()
                cv2.rectangle(overlay, (0, 0), (pw * 2, 58), (18, 20, 26), -1)
                cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0.0, canvas)

                mode_txt = "MIRROR" if mirror_on else "DIRECT"
                st_col = (
                    (80, 240, 120)
                    if (t_state == "TRACKING" and fell_since is None)
                    else ((70, 190, 255) if fell_since is None else (60, 70, 255))
                )
                st_txt = "FELL (auto-reset...)" if fell_since is not None else t_state
                line1 = (
                    f"MP-{model_var.upper()} | {filter_preset.upper()} | {mode_txt} | "
                    f"Delay: {delay_ms:.0f}ms | {st_txt} | Obs U:{u_obs:.2f} L:{l_obs:.2f}"
                )
                line2 = (
                    f"Cam: {v_fps:.1f} FPS | Vis: {v_ms:.1f}ms | Ret: {r_ms:.1f}ms | SONIC: {sonic_ms:.1f}ms | "
                    f"E2E: {e2e_ms:.0f}ms | [f]Filter [m]Mirror [1/2]Model [l]Delay [r]Reset [q]Quit"
                )
                cv2.putText(canvas, line1, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.60, st_col, 2, cv2.LINE_AA)
                cv2.putText(canvas, line2, (14, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (225, 225, 230), 1, cv2.LINE_AA)
                cv2.putText(canvas, "1. Live Camera + 2D Pose", (14, ph - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)
                cv2.putText(canvas, f"2. {robot_label} SONIC (1000 Hz MuJoCo)", (pw + 14, ph - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)

                if writer is not None:
                    writer.write(canvas)
                rendered_frames += 1

                if args.headless_frames > 0:
                    if rendered_frames >= args.headless_frames:
                        print(
                            f"Headless smoke OK: {rendered_frames} frames | filter={filter_preset} | "
                            f"vis={v_ms:.1f}ms ({v_fps:.1f}FPS) | ret={r_ms:.1f}ms | sonic={sonic_ms:.1f}ms | "
                            f"sim={sim_ms:.1f}ms | render={render_ms:.1f}ms | E2E={e2e_ms:.0f}ms"
                        )
                        break
                else:
                    cv2.imshow(win_name, canvas)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    elif key == ord("f"):
                        with state.lock:
                            ci = filter_cycle.index(state.filter_preset) if state.filter_preset in filter_cycle else 0
                            state.filter_preset = filter_cycle[(ci + 1) % len(filter_cycle)]
                            state.recal_requested = True
                    elif key == ord("m"):
                        with state.lock:
                            state.mirror_mode = not state.mirror_mode
                            state.recal_requested = True
                    elif key == ord("1"):
                        with state.lock:
                            state.model_variant = "lite"
                    elif key == ord("2"):
                        with state.lock:
                            state.model_variant = "full"
                    elif key == ord("l"):
                        with state.lock:
                            cur_i = min(range(len(delay_cycle)), key=lambda i: abs(delay_cycle[i] - state.delay_ms))
                            nxt = delay_cycle[(cur_i + 1) % len(delay_cycle)]
                            state.delay_ms = nxt
                            buf.cfg.cursor_delay_s = nxt / 1000.0
                    elif key in (ord("r"), ord(" ")):
                        with state.lock:
                            state.recal_requested = True
                    elif key == ord("["):
                        cam.azimuth -= 10.0
                    elif key == ord("]"):
                        cam.azimuth += 10.0
                    elif key in (ord("+"), ord("=")):
                        cam.distance = max(1.2, cam.distance - 0.15)
                    elif key == ord("-"):
                        cam.distance = min(4.5, cam.distance + 0.15)

            tick += 1
            if args.headless_frames == 0:
                next_tick_t += policy_dt
                sleep_s = next_tick_t - time.perf_counter()
                if sleep_s > 0.001:
                    time.sleep(sleep_s)
                elif sleep_s < -0.1:
                    next_tick_t = time.perf_counter()
            else:
                time.sleep(0.015)
    finally:
        state.stop_event.set()
        vis_thread.join(timeout=2.0)
        if writer is not None:
            writer.release()
        renderer.close()
        if args.headless_frames == 0:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
