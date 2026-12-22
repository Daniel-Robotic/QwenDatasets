"""Small dependency-free geometry helpers for sg-2 intent validation.

Poses are ``(x, y, z, a, b, c)`` in metres and KUKA ABC radians (fixed-axis
ZYX: ``R = Rz(a) @ Ry(b) @ Rx(c)``).  Relative offsets in the ``tcp`` frame are
right-multiplied onto the current pose (``current @ offset``).
"""

from __future__ import annotations

import math

Pose = tuple[float, float, float, float, float, float]


def _matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    return [
        [sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)]
        for i in range(4)
    ]


def rotation_from_abc(a: float, b: float, c: float) -> list[list[float]]:
    ca, sa = math.cos(a), math.sin(a)
    cb, sb = math.cos(b), math.sin(b)
    cc, sc = math.cos(c), math.sin(c)
    rz = [[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]]
    ry = [[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]]
    rx = [[1.0, 0.0, 0.0], [0.0, cc, -sc], [0.0, sc, cc]]
    r = [[sum(rz[i][k] * ry[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    return [[sum(r[i][k] * rx[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def pose_to_matrix(pose: Pose) -> list[list[float]]:
    x, y, z, a, b, c = (float(v) for v in pose)
    r = rotation_from_abc(a, b, c)
    return [
        [*r[0], x],
        [*r[1], y],
        [*r[2], z],
        [0.0, 0.0, 0.0, 1.0],
    ]


def matrix_to_pose(m: list[list[float]]) -> Pose:
    x, y, z = m[0][3], m[1][3], m[2][3]
    # R = Rz(a) Ry(b) Rx(c)
    sb = max(-1.0, min(1.0, -m[2][0]))
    b = math.asin(sb)
    if abs(abs(sb) - 1.0) < 1e-9:
        # Gimbal lock: set c=0 and solve a.
        a = math.atan2(-m[0][1], m[1][1])
        c = 0.0
    else:
        a = math.atan2(m[1][0], m[0][0])
        c = math.atan2(m[2][1], m[2][2])
    return (x, y, z, a, b, c)


def compose_poses(left: Pose, right: Pose) -> Pose:
    return matrix_to_pose(_matmul(pose_to_matrix(left), pose_to_matrix(right)))


def apply_relative_tcp(current: Pose, offset: Pose) -> Pose:
    """Right-multiply a relative TCP offset onto the current pose."""
    return compose_poses(current, offset)


def distance(left: Pose, right: Pose) -> float:
    return math.sqrt(sum((left[i] - right[i]) ** 2 for i in range(3)))


def same_pose(left: Pose, right: Pose, eps: float = 1e-6) -> bool:
    return all(abs(left[i] - right[i]) <= eps for i in range(6))


def pose_equidistant(center: Pose, first: Pose, second: Pose, tol: float = 1e-4) -> bool:
    return abs(distance(center, first) - distance(center, second)) <= tol


def points_collinear(first: Pose, middle: Pose, last: Pose, tol: float = 1e-6) -> bool:
    ax, ay, az = middle[0] - first[0], middle[1] - first[1], middle[2] - first[2]
    bx, by, bz = last[0] - first[0], last[1] - first[1], last[2] - first[2]
    cx = ay * bz - az * by
    cy = az * bx - ax * bz
    cz = ax * by - ay * bx
    return math.sqrt(cx * cx + cy * cy + cz * cz) <= tol
