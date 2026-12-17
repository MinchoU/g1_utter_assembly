"""Smooth visual threads that match the convex collision pieces (thread_convex.py).

Same trapezoid profile (radii and axial half-widths from thread_convex.profile),
same helix phase: male crest centre on z = PITCH * theta / 2pi, female half a
pitch further. Used for rendering only (group 1, no contact).

  male_stub()      threaded stub, z in [0, stub_len] in the stub-base frame
  female_sleeve()  boss with a threaded bore, mouth at z = 0, z in [0, sock_depth];
                   theta_range=(t0, t0 + pi) gives the cut-away half with capped faces
"""
import math

import numpy as np

from .thread_convex import P, PITCH, profile


def _r(theta, z, root, crest, a, b, zoff):
    """Radius of a ridge surface whose crest centre follows z = PITCH * theta / 2pi + zoff."""
    u = (z - zoff) / PITCH - theta / (2 * math.pi)
    c = np.abs(u - np.round(u)) * PITCH          # axial distance to the nearest crest centre
    w = np.clip((a - c) / max(a - b, 1e-9), 0, 1)  # 1 on the crest, 0 on the root
    return root + (crest - root) * w


def _quads(rows, cols, off=0, wrap=True, flip=False):
    F = []
    for i in range(rows - 1):
        for j in range(cols if wrap else cols - 1):
            a = off + i * cols + j
            b = off + i * cols + (j + 1) % cols
            c, d = a + cols, b + cols
            t1, t2 = (a, b, d), (a, d, c)
            F += [t1[::-1], t2[::-1]] if flip else [t1, t2]
    return F


def male_stub(n_th=144, per_pitch=36, chamfer=0.0015, **kw):
    pr = profile(**kw)
    L = P["stub_len"]
    th = np.linspace(0, 2 * math.pi, n_th, endpoint=False)
    z = np.linspace(0, L, int(L / PITCH * per_pitch) + 1)
    T, Z = np.meshgrid(th, z)
    R = _r(T, Z, pr["m_root"], pr["m_crest"], pr["a"], pr["b"], 0.0)
    tip = np.clip((L - Z) / chamfer, 0, 1)
    R = pr["m_root"] + (R - pr["m_root"]) * tip
    V = np.stack([R * np.cos(T), R * np.sin(T), Z], -1).reshape(-1, 3)
    F = _quads(len(z), n_th)
    n = len(V)
    V = np.vstack([V, [[0, 0, 0], [0, 0, L]]])
    top = (len(z) - 1) * n_th
    for j in range(n_th):
        F += [(n, (j + 1) % n_th, j), (n + 1, top + j, top + (j + 1) % n_th)]
    return V, np.array(F)


def female_sleeve(r_out=None, theta_range=None, n_th=144, per_pitch=36, chamfer=0.0015, **kw):
    pr = profile(**kw)
    L = P["sock_depth"]
    r_out = r_out or P["boss_r"]
    full = theta_range is None
    t0, t1 = theta_range or (0.0, 2 * math.pi)
    th = np.linspace(t0, t1, n_th, endpoint=not full)
    z = np.linspace(0, L, int(L / PITCH * per_pitch) + 1)
    T, Z = np.meshgrid(th, z)
    R = _r(T, Z, pr["f_root"], pr["f_crest"], pr["a"], pr["b"], PITCH / 2)
    mouth = np.clip(Z / chamfer, 0, 1)
    R = pr["f_root"] + (R - pr["f_root"]) * mouth
    Vi = np.stack([R * np.cos(T), R * np.sin(T), Z], -1).reshape(-1, 3)
    Vo = np.stack([r_out * np.cos(T), r_out * np.sin(T), Z], -1).reshape(-1, 3)
    nz, nt = len(z), len(th)
    V = np.vstack([Vi, Vo])
    F = _quads(nz, nt, 0, wrap=full, flip=True)          # bore, normals inward
    F += _quads(nz, nt, len(Vi), wrap=full)              # outer wall
    o = len(Vi)
    rng = range(nt) if full else range(nt - 1)
    for j in rng:                                        # mouth ring (z = 0) and bottom ring (z = L)
        k = (j + 1) % nt
        F += [(j, o + k, o + j), (j, k, o + k)]
        t = (nz - 1) * nt
        F += [(t + j, o + t + k, t + k), (t + j, o + t + j, o + t + k)]
    if not full:                                         # cap the two cut faces
        for col, sgn in ((0, 1), (nt - 1, -1)):
            for i in range(nz - 1):
                a, b = i * nt + col, (i + 1) * nt + col
                c, d = o + a, o + b
                F += [(a, d, b), (a, c, d)] if sgn > 0 else [(a, b, d), (a, d, c)]
    return V, np.array(F)


def write_obj(path, V, F):
    with open(path, "w") as f:
        for v in V:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for t in F:
            f.write(f"f {t[0] + 1} {t[1] + 1} {t[2] + 1}\n")
