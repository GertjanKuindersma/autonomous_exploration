"""Synthetic ground-truth terrain (stands in for Sec. 3.2.1 / Eq. (1))."""
from __future__ import annotations

from collections import deque

import numpy as np

from .params import NONTRAV


def fractal_field(shape, rng, beta=3.0):
    """Zero-mean, unit-std random field with power spectrum ~ f^-beta (FFT filtering)."""
    H, W = shape
    spec = np.fft.fft2(rng.standard_normal(shape))
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W)[None, :]
    f = np.hypot(fx, fy)
    f[0, 0] = 1.0
    spec *= f ** (-beta / 2.0)
    spec[0, 0] = 0.0
    out = np.fft.ifft2(spec).real
    return (out - out.mean()) / out.std()


def plane_fit_stats(z, half=2):
    """Local plane fit z ~ c + a x + b y in a (2*half+1)^2 window.
    Returns slope angle [deg] and flatness = mean squared point-to-plane distance [m^2],
    the two quantities LRAE derives from the point cloud (Sec. 3.2.1)."""
    H, W = z.shape
    k = 2 * half + 1
    xs = np.arange(-half, half + 1)
    pad = np.pad(z, half, mode="edge")
    Sz = Sxz = Syz = Szz = 0.0
    for iy in range(k):
        for ix in range(k):
            w = pad[iy:iy + H, ix:ix + W]
            Sz = Sz + w
            Sxz = Sxz + xs[ix] * w
            Syz = Syz + xs[iy] * w
            Szz = Szz + w * w
    n = k * k
    Sxx = k * float(np.sum(xs ** 2))
    a, b = Sxz / Sxx, Syz / Sxx
    var = Szz / n - (Sz / n) ** 2
    resid = np.maximum(var - (a * a + b * b) * Sxx / n, 0.0)   # vertical residual variance
    flat = resid / (1.0 + a * a + b * b)                        # perpendicular distance
    slope = np.degrees(np.arctan(np.hypot(a, b)))
    return slope, flat


def _largest_component(free):
    """4-connected largest component of a boolean mask."""
    H, W = free.shape
    label = np.zeros((H, W), int)
    sizes = []
    for sy in range(H):
        for sx in range(W):
            if free[sy, sx] and label[sy, sx] == 0:
                lab = len(sizes) + 1
                label[sy, sx] = lab
                q, cnt = deque([(sy, sx)]), 0
                while q:
                    y, x = q.popleft()
                    cnt += 1
                    for ny, nx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                        if 0 <= ny < H and 0 <= nx < W and free[ny, nx] and label[ny, nx] == 0:
                            label[ny, nx] = lab
                            q.append((ny, nx))
                sizes.append(cnt)
    return label == (1 + int(np.argmax(sizes)))


def generate_terrain(seed=0, size=64, z_std=1.3, s_t=30.0, r_t=0.03, mu=0.5,
                     n_walls=5, n_boulders=8, sigma_base=0.02, sigma_rough=0.15, beta=5.0):
    """Pseudo-random uneven terrain.

    Elevation = fractal field (hills/slopes) + white noise whose amplitude is raised in a few
    smooth patches (rough ground). Slope and flatness come from a local plane fit and are mapped
    to the traversability value exactly as in Sec. 3.2.1:
        m = 100*(mu*s/s_t + (1-mu)*r/r_t)   if s < s_t and r < r_t,   else non-traversable.
    [ASSUMPTION] mu = 0.5 and r_t = 0.03 m^2 (the paper gives neither; chosen so the synthetic map
    has a realistic mix of Type-A and Type-B blocks). Border walls, walls and
    boulders are added as non-traversable occluders; pockets disconnected from the start region
    are filled so that 95 % coverage is attainable.
    Returns (m_true, occluders, start_xy)."""
    rng = np.random.default_rng(seed)
    H = W = size
    z = z_std * fractal_field((H, W), rng, beta=beta)
    patch = fractal_field((H, W), rng, beta=3.0)
    sigma = sigma_base + sigma_rough * np.clip((patch - 0.7) / 0.5, 0.0, 1.0)
    z = z + sigma * rng.standard_normal((H, W))

    slope, flat = plane_fit_stats(z)
    m = np.full((H, W), NONTRAV)
    ok = (slope < s_t) & (flat < r_t)
    m[ok] = 100.0 * (mu * slope[ok] / s_t + (1.0 - mu) * flat[ok] / r_t)

    occ = np.zeros((H, W), bool)
    occ[0, :] = occ[-1, :] = occ[:, 0] = occ[:, -1] = True
    for _ in range(n_walls):
        L, t = int(rng.integers(8, 22)), int(rng.integers(1, 3))
        x, y = int(rng.integers(3, W - 3)), int(rng.integers(3, H - 3))
        if rng.random() < 0.5:
            occ[y:y + t, x:x + L] = True
        else:
            occ[y:y + L, x:x + t] = True
    yy, xx = np.mgrid[:H, :W]
    for _ in range(n_boulders):
        cx, cy = int(rng.integers(3, W - 3)), int(rng.integers(3, H - 3))
        rad = float(rng.uniform(1.0, 2.8))
        occ |= (xx - cx) ** 2 + (yy - cy) ** 2 <= rad * rad
    m[occ] = NONTRAV

    main = _largest_component((m >= 0) & (m <= 89.0))
    m[~main & (m <= 89.0)] = NONTRAV                      # fill unreachable pockets
    # start: random cell whose 5x5 neighbourhood lies fully in the main component
    inner = np.zeros_like(main)
    inner[2:-2, 2:-2] = [[main[y - 2:y + 3, x - 2:x + 3].all() for x in range(2, W - 2)]
                         for y in range(2, H - 2)]
    cand = np.argwhere(inner)
    sy, sx = cand[int(rng.integers(len(cand)))]
    return m, occ, (int(sx), int(sy))


def sample_start(m, rng):
    """Random start cell on a fixed map. Same rule as generate_terrain: the cell and its 5x5
    neighbourhood lie in the largest traversable component. Used for the paper's fixed-map training
    (Sec. 4: random start within the traversable area in each episode)."""
    H, W = m.shape
    main = _largest_component((m >= 0) & (m <= 89.0))
    inner = np.zeros_like(main)
    inner[2:-2, 2:-2] = [[main[y - 2:y + 3, x - 2:x + 3].all() for x in range(2, W - 2)]
                         for y in range(2, H - 2)]
    cand = np.argwhere(inner)
    sy, sx = cand[int(rng.integers(len(cand)))]
    return (int(sx), int(sy))
