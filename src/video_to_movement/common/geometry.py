"""Shared quaternion conversion, continuity, and MuJoCo self-collision utilities."""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np


def align_quat_hemisphere(quats: np.ndarray) -> np.ndarray:
    """Flip quaternion signs along axis 0 so consecutive frames stay in one hemisphere."""
    out = np.asarray(quats, dtype=np.float64).copy()
    if out.ndim != 2 or out.shape[1] != 4:
        raise ValueError(f"quats must have shape (T, 4), got {out.shape}")
    for i in range(1, out.shape[0]):
        if float(np.dot(out[i], out[i - 1])) < 0.0:
            out[i] = -out[i]
    return out


def quat_xyzw_to_wxyz(quats: np.ndarray) -> np.ndarray:
    """Convert quaternion(s) from SciPy/GMR xyzw order to MuJoCo wxyz order."""
    arr = np.asarray(quats)
    return arr[..., [3, 0, 1, 2]]


def quat_wxyz_to_xyzw(quats: np.ndarray) -> np.ndarray:
    """Convert quaternion(s) from MuJoCo wxyz order to SciPy/GMR xyzw order."""
    arr = np.asarray(quats)
    return arr[..., [1, 2, 3, 0]]


BodyCollisionGroup = Tuple[int, int, float, Tuple[Tuple[int, int, float], ...]]


def resolve_self_collision_geom_pairs(
    model,
    body_pairs: Sequence[Tuple[str, str]],
) -> List[BodyCollisionGroup]:
    """Resolve configured `(body_a, body_b)` names into active MuJoCo collision geom pairs.

    Returns one entry per body pair `(b1, b2, body_r_sum, ((g1, g2, r_sum), ...))` so solvers can
    apply O(1) body- and geom-level bounding-sphere culling and push at most one witness per pair.
    """
    import mujoco as mj

    groups: List[BodyCollisionGroup] = []
    seen: set[tuple[int, int]] = set()
    for name_a, name_b in body_pairs:
        b1 = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, name_a))
        b2 = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, name_b))
        if b1 <= 0 or b2 <= 0 or b1 == b2:
            continue
        key = (min(b1, b2), max(b1, b2))
        if key in seen:
            continue
        seen.add(key)
        g1s = [
            g
            for g in range(model.ngeom)
            if int(model.geom_bodyid[g]) == b1
            and (int(model.geom_contype[g]) > 0 or int(model.geom_conaffinity[g]) > 0)
        ]
        g2s = [
            g
            for g in range(model.ngeom)
            if int(model.geom_bodyid[g]) == b2
            and (int(model.geom_contype[g]) > 0 or int(model.geom_conaffinity[g]) > 0)
        ]
        pairs: List[Tuple[int, int, float]] = []
        r1_max = 0.0
        r2_max = 0.0
        for g1 in g1s:
            t1, a1 = int(model.geom_contype[g1]), int(model.geom_conaffinity[g1])
            r1 = float(model.geom_rbound[g1])
            r1_max = max(r1_max, float(np.linalg.norm(model.geom_pos[g1])) + r1)
            for g2 in g2s:
                t2, a2 = int(model.geom_contype[g2]), int(model.geom_conaffinity[g2])
                if (t1 & a2) == 0 and (t2 & a1) == 0:
                    continue
                r2 = float(model.geom_rbound[g2])
                r2_max = max(r2_max, float(np.linalg.norm(model.geom_pos[g2])) + r2)
                pairs.append((g1, g2, r1 + r2))
        if pairs:
            groups.append((b1, b2, r1_max + r2_max, tuple(pairs)))
    return groups


def compute_self_collision_residuals(
    model,
    data,
    groups: Sequence[BodyCollisionGroup],
    margin_m: float,
    nv: int,
    jp1: np.ndarray,
    jp2: np.ndarray,
    fromto: np.ndarray,
) -> List[Tuple[np.ndarray, float]]:
    """Compute exact analytical signed-distance barrier rows `(j_row, d - margin)` for close pairs."""
    import mujoco as mj

    if margin_m <= 0.0 or not groups:
        return []
    bpos = data.xpos
    gpos = data.geom_xpos
    out: List[Tuple[np.ndarray, float]] = []
    ft_best = np.empty(6, dtype=np.float64)
    for b1, b2, body_r_sum, pairs in groups:
        bdx = bpos[b2] - bpos[b1]
        blim = body_r_sum + margin_m
        if float(bdx[0] * bdx[0] + bdx[1] * bdx[1] + bdx[2] * bdx[2]) > blim * blim:
            continue
        best_d = margin_m
        best_g1 = -1
        best_g2 = -1
        for g1, g2, r_sum in pairs:
            dx = gpos[g2] - gpos[g1]
            lim = r_sum + margin_m
            if float(dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]) > lim * lim:
                continue
            d = float(mj.mj_geomDistance(model, data, g1, g2, margin_m, fromto))
            if d < best_d:
                best_d = d
                best_g1 = g1
                best_g2 = g2
                ft_best[:] = fromto
        if best_g1 < 0:
            continue
        p1 = ft_best[:3]
        p2 = ft_best[3:6]
        diff = p2 - p1
        dn = float(np.linalg.norm(diff))
        if dn > 1e-7 and abs(best_d) > 1e-7:
            # MuJoCo `fromto` points g1->g2 when d > 0 and reverses when penetrating (d < 0)
            n = (diff / dn) if best_d > 0.0 else (-diff / dn)
        else:
            fallback = gpos[best_g2] - gpos[best_g1]
            fn = float(np.linalg.norm(fallback))
            if fn < 1e-7:
                continue
            n = fallback / fn
        mj.mj_jac(model, data, jp1, None, p1, b1)
        mj.mj_jac(model, data, jp2, None, p2, b2)
        j_row = n @ (jp2[:, :nv] - jp1[:, :nv])
        out.append((j_row, best_d - margin_m))
    return out
