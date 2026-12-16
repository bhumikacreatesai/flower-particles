"""Photo -> glowing particle flowers (code-made rebuild of the reference photo)."""
import numpy as np, cv2
W, H = 1080, 1920

class ParticleFlower:
    def __init__(self, path, seed=1, density=0.95):
        rng = np.random.default_rng(seed)
        img = cv2.resize(cv2.imread(path), (W, H), interpolation=cv2.INTER_AREA)
        img[1620:, 760:] = 0                                   # remove the generator's corner mark
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hsv[..., 1] = np.clip(hsv[..., 1].astype(np.int16) * 1.12, 0, 255).astype(np.uint8)
        img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        lum = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mask = lum > 16
        ys, xs = np.nonzero(mask)
        keep = rng.random(len(xs)) < density * np.clip(lum[ys, xs] / 60.0, 0.45, 1.0)
        ys, xs = ys[keep], xs[keep]
        n = len(xs)
        self.n = n
        self.tx = (xs + rng.random(n) - 0.5).astype(np.float32)
        self.ty = (ys + rng.random(n) - 0.5).astype(np.float32)
        self.col = img[ys, xs].astype(np.float32) * (0.9 + 0.25 * rng.random((n, 1))).astype(np.float32)
        self.col = np.clip(self.col, 0, 255).astype(np.uint8)
        # depth from soft brightness: bright petals sit closer to the camera
        z = cv2.GaussianBlur(lum.astype(np.float32) / 255.0, (0, 0), 25)
        self.zmap = (z / (z.max() + 1e-6)).astype(np.float32)
        # growth order: bottom (stems) first, then up to the flowers
        self.delay = (0.5 * (ys / H) ** 0 * (1 - ys / H) + 0.22 * rng.random(n)).astype(np.float32)
        self.delay_rows = (0.5 * (1 - np.arange(H) / H) + 0.11).astype(np.float32)
        sgn = np.where(rng.random(n) < 0.5, -1.0, 1.0).astype(np.float32)
        self.ox = (sgn * (150 + 900 * rng.random(n) ** 1.5)).astype(np.float32)
        self.oy = rng.normal(0, 25, n).astype(np.float32)
        self.dur = 0.18
        self.ph = (rng.random(n) * 6.283).astype(np.float32)
        self.amp = (0.6 + 1.4 * rng.random(n)).astype(np.float32)
        self.tw = rng.random(n) < 0.04                       # dots that twinkle
        npol = 420
        self.pol_x = rng.uniform(80, W - 80, npol).astype(np.float32)
        self.pol_y = rng.uniform(300, 1700, npol).astype(np.float32)
        self.pol_v = rng.uniform(8, 35, npol).astype(np.float32)
        self.pol_ph = rng.uniform(0, 6.283, npol).astype(np.float32)
        self.pol_c = np.clip(np.array([200, 230, 255], np.float32) * rng.uniform(0.5, 1.0, (npol, 1)), 0, 255)
        # glowing fibres on the edges (pre-drawn once)
        m8 = (cv2.GaussianBlur(lum, (0, 0), 1.2) > 22).astype(np.uint8)
        edges = m8 - cv2.erode(m8, np.ones((3, 3), np.uint8))      # outer silhouette only
        gx = cv2.Sobel(cv2.GaussianBlur(lum, (0, 0), 3).astype(np.float32), cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(cv2.GaussianBlur(lum, (0, 0), 3).astype(np.float32), cv2.CV_32F, 0, 1)
        ey, ex = np.nonzero(edges)
        pick = rng.random(len(ex)) < min(1.0, 16000 / max(1, len(ex)))
        ey, ex = ey[pick], ex[pick]
        hair = np.zeros((H, W, 3), np.uint8)
        for x, y in zip(ex, ey):
            dx, dy = -gx[y, x], -gy[y, x]
            ln = np.hypot(dx, dy)
            if ln < 1e-3: continue
            L = 3 + 11 * rng.random() ** 1.5
            ang = np.arctan2(dy, dx) + rng.normal(0, 0.35)
            c = np.clip(img[y, x].astype(np.float32) * 1.35 + 40, 0, 255)
            cv2.line(hair, (int(x), int(y)), (int(x + np.cos(ang) * L), int(y + np.sin(ang) * L)),
                     tuple(int(v) for v in c), 1, cv2.LINE_AA)
        self.hair = hair
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        self.gx, self.gy = xx, yy
        self.final = None

    def frame(self, p, t):
        loc = np.clip((p * (1 + self.dur + 0.22) - self.delay) / self.dur, 0, 1)
        e = 1 - (1 - loc) ** 3
        k = (1 - e)
        # living dots: every dot keeps breathing around its place, like a running particle sim
        live = np.float32(min(1.0, p * 1.2))
        jx = np.sin(t * 2.1 + self.ph) * self.amp * 1.3 * live
        jy = np.cos(t * 1.7 + self.ph * 1.3) * self.amp * 1.0 * live
        x = self.tx + self.ox * k * k + jx
        y = self.ty + self.oy * k + jy
        vis = loc > 0
        img = np.zeros((H, W, 3), np.uint8)
        flat = img.reshape(-1, 3)
        moving = vis & (loc < 1)
        for back in (0.10, 0.05):
            xb = self.tx + self.ox * (k + back) ** 2 * (k > 0)
            sel = moving & (xb >= 0) & (xb < W - 1)
            xi = xb[sel].astype(np.int32); yi = np.clip(y[sel], 0, H - 1).astype(np.int32)
            flat[yi * W + xi] = np.clip(self.col[sel] * 0.9, 0, 255).astype(np.uint8)
        sel = vis & (x >= 0) & (x < W - 1) & (y >= 0) & (y < H - 1)
        xi = x[sel].astype(np.int32); yi = y[sel].astype(np.int32)
        c = self.col[sel].astype(np.float32)
        boost = 1 + 1.4 * (1 - loc[sel])
        twk = self.tw[sel]
        boost = boost + twk * np.clip(np.sin(t * 5 + self.ph[sel]), 0, 1) * 1.2
        flat[yi * W + xi] = np.clip(c * boost[:, None], 0, 255).astype(np.uint8)
        # fibres shimmer
        rows = np.clip((p * (1 + self.dur + 0.22) - self.delay_rows) / 0.2, 0, 1)[:, None, None]
        hk = 0.6 + 0.2 * np.sin(t * 3.0)
        img = cv2.add(img, (self.hair.astype(np.float32) * rows * hk).astype(np.uint8))
        # drifting pollen sparks rising through the bouquet
        if p > 0.5:
            pa = min(1.0, (p - 0.5) * 3)
            py = (self.pol_y - self.pol_v * t) % 1500 + 250
            px = self.pol_x + 18 * np.sin(t * 0.8 + self.pol_ph)
            for dx, dy, f in ((0, 0, 1.0), (1, 0, 0.5), (0, 1, 0.5)):
                xi = np.clip(px + dx, 0, W - 1).astype(np.int32); yi = np.clip(py + dy, 0, H - 1).astype(np.int32)
                tw = (0.5 + 0.5 * np.sin(t * 4 + self.pol_ph))[:, None]
                flat[yi * W + xi] = np.maximum(flat[yi * W + xi], (self.pol_c * tw * pa * f).astype(np.uint8))
        small = cv2.resize(img, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        glow = cv2.resize(cv2.GaussianBlur(small, (0, 0), 4), (W, H), interpolation=cv2.INTER_LINEAR)
        base = cv2.addWeighted(img, 1.0, glow, 0.42 + 0.06 * np.sin(t * 1.3), 0)
        # wind: a soft wave travels up the bouquet, near parts sway more, and the camera slowly pushes in
        amp = (self.zmap - 0.3) * live
        wave = np.sin(t * 1.25 - self.gy * 0.0045).astype(np.float32)
        zoom = 1.0 + 0.05 * min(1.0, max(0.0, p - 0.6) / 0.4) + 0.012 * np.sin(t * 0.5)
        cx, cy = W / 2, H * 0.45
        mx = cx + (self.gx - cx) / zoom + amp * (14 * wave + 6 * np.float32(np.sin(t * 0.7)))
        my = cy + (self.gy - cy) / zoom + amp * 5 * np.float32(np.cos(t * 0.9 + 1))
        return cv2.remap(base, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR, borderValue=(0, 0, 0))
