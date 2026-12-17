"""Continuous per-limb visual, frustum, and geometric observability estimation (zero if/else)."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np

# SMPL-24 anatomical left/right swap permutation for face-to-face Mirror Mode
SMPL24_LR_SWAP = np.array(
    [
        0,      # pelvis
        2, 1,   # L/R hip
        3,      # spine1
        5, 4,   # L/R knee
        6,      # spine2
        8, 7,   # L/R ankle
        9,      # spine3
        11, 10, # L/R foot/toe
        12,     # neck
        14, 13, # L/R collar
        15,     # head
        17, 16, # L/R shoulder
        19, 18, # L/R elbow
        21, 20, # L/R wrist
        23, 22, # L/R hand
    ],
    dtype=np.int64,
)


def frustum_observability(
    x_norm: float,
    y_norm: float,
    *,
    margin: float = 0.03,
    steepness: float = 35.0,
) -> float:
    """Smooth C-infinity image-border frustum visibility in [0, 1] (0 outside frame, 1 well inside)."""

    def _sig(d: float) -> float:
        z = max(-20.0, min(20.0, steepness * (d - margin)))
        return 1.0 / (1.0 + math.exp(-z))

    return _sig(x_norm) * _sig(1.0 - x_norm) * _sig(y_norm) * _sig(1.0 - y_norm)


def assemble_smpl24_conf(
    *,
    l_hip: float,
    r_hip: float,
    l_knee: float,
    r_knee: float,
    l_ankle: float,
    r_ankle: float,
    l_toe: float,
    r_toe: float,
    l_sh: float,
    r_sh: float,
    l_el: float,
    r_el: float,
    l_wr: float,
    r_wr: float,
    head: float,
) -> np.ndarray:
    """Assemble (24,) SMPL-24 per-joint continuous observability vector in [0, 1]."""
    c = np.zeros(24, dtype=np.float64)
    pel = 0.5 * (l_hip + r_hip)
    neck = 0.5 * (l_sh + r_sh)
    c[0] = pel
    c[1], c[2] = l_hip, r_hip
    c[3] = 0.7 * pel + 0.3 * neck
    c[4], c[5] = l_knee, r_knee
    c[6] = 0.5 * (pel + neck)
    c[7], c[8] = l_ankle, r_ankle
    c[9] = 0.2 * pel + 0.8 * neck
    c[10], c[11] = l_toe, r_toe
    c[12] = neck
    c[13], c[14] = l_sh, r_sh
    c[15] = head
    c[16], c[17] = l_sh, r_sh
    c[18], c[19] = l_el, r_el
    c[20], c[21] = l_wr, r_wr
    c[22], c[23] = l_wr, r_wr
    return np.clip(c, 0.0, 1.0)


class CausalObservabilityTracker:
    """Fuses external visual/frustum confidence with causal geometric self-consistency."""

    _KEYS = ("l_uarm", "l_farm", "r_uarm", "r_farm", "l_leg", "r_leg", "hips", "torso")

    def __init__(
        self,
        *,
        ema_alpha: float = 0.28,
        mirror_mode: bool = False,
        leg_inversion_z_m: float = -0.10,
    ) -> None:
        self.ema_alpha = float(ema_alpha)
        self.mirror_mode = bool(mirror_mode)
        self.leg_inversion_z_m = float(leg_inversion_z_m)
        self.reset()

    def reset(self) -> None:
        self._ema: Dict[str, float] = {k: 1.0 for k in self._KEYS}
        self._initialized = False
        self._prev_rel_kpts: np.ndarray | None = None

    def update(
        self,
        k_aligned: np.ndarray,
        kpts_conf: np.ndarray | None,
        dt: float,
    ) -> Dict[str, float]:
        """Return smooth per-limb observability precisions in [0, 1]."""
        if kpts_conf is not None:
            ext = np.clip(np.asarray(kpts_conf, dtype=np.float64), 0.0, 1.0)
            if self.mirror_mode:
                ext = ext[SMPL24_LR_SWAP]
        else:
            ext = np.ones(24, dtype=np.float64)

        torso_len = max(float(np.linalg.norm(0.5 * (k_aligned[16] + k_aligned[17]) - k_aligned[0])), 0.25)

        def _bone_geom_ok(p_a: np.ndarray, p_b: np.ndarray, nom_ratio: float, sigma: float = 0.55) -> float:
            ratio = float(np.linalg.norm(p_b - p_a)) / torso_len
            err = abs(ratio - nom_ratio) / max(nom_ratio, 0.1)
            return math.exp(-((max(0.0, err - 0.35) / sigma) ** 2))

        rel_k = k_aligned - k_aligned[0:1]
        if self._prev_rel_kpts is not None:
            rel_spd = np.linalg.norm(rel_k - self._prev_rel_kpts, axis=1) / max(dt, 1e-3)
        else:
            rel_spd = np.zeros(24, dtype=np.float64)
        self._prev_rel_kpts = rel_k.copy()

        def _spd_ok(idx: int, v_free: float = 4.2, v_sig: float = 2.5) -> float:
            ex = max(0.0, float(rel_spd[idx]) - v_free)
            return math.exp(-((ex / v_sig) ** 2))

        def _leg_obs(i_hip: int, i_knee: int, i_ank: int) -> float:
            g_th = _bone_geom_ok(k_aligned[i_hip], k_aligned[i_knee], 0.84)
            g_sh = _bone_geom_ok(k_aligned[i_knee], k_aligned[i_ank], 0.80)
            dz = float(k_aligned[i_hip, 2] - k_aligned[i_ank, 2])
            g_vert = 1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, 12.0 * (dz - self.leg_inversion_z_m)))))
            g_spd = min(_spd_ok(i_knee), _spd_ok(i_ank))
            e_leg = math.sqrt(max(0.0, float(ext[i_knee]) * float(ext[i_ank]))) * (0.4 + 0.6 * float(ext[i_hip]))
            return float(np.clip(e_leg * g_th * g_sh * g_vert * g_spd, 0.0, 1.0))

        def _arm_obs(i_sh: int, i_el: int, i_wr: int) -> Tuple[float, float]:
            g_u = _bone_geom_ok(k_aligned[i_sh], k_aligned[i_el], 0.56) * _spd_ok(i_el, 5.5, 3.0)
            g_f = _bone_geom_ok(k_aligned[i_el], k_aligned[i_wr], 0.49) * _spd_ok(i_wr, 6.5, 3.5)
            o_u = float(np.clip(math.sqrt(max(0.0, float(ext[i_sh]) * float(ext[i_el]))) * g_u, 0.0, 1.0))
            o_f = float(np.clip(math.sqrt(max(0.0, float(ext[i_el]) * float(ext[i_wr]))) * g_f, 0.0, 1.0))
            return o_u, o_f

        l_u, l_f = _arm_obs(16, 18, 20)
        r_u, r_f = _arm_obs(17, 19, 21)
        raw = {
            "l_uarm": l_u,
            "l_farm": l_f,
            "r_uarm": r_u,
            "r_farm": r_f,
            "l_leg": _leg_obs(1, 4, 7),
            "r_leg": _leg_obs(2, 5, 8),
            "hips": float(np.clip(math.sqrt(max(0.0, float(ext[1]) * float(ext[2]))), 0.0, 1.0)),
            "torso": float(np.clip(math.sqrt(max(0.0, float(ext[16]) * float(ext[17]))), 0.0, 1.0)),
        }
        if not self._initialized:
            self._ema = dict(raw)
            self._initialized = True
        else:
            a = self.ema_alpha
            for k, v in raw.items():
                self._ema[k] = (1.0 - a) * self._ema[k] + a * v
        return dict(self._ema)
