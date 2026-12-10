#!/usr/bin/env python3
"""
Geometrie des Dinosaurier-Kopfes – reines numpy (kein bpy), damit die Silhouette
direkt gegen das Referenzbild geprüft werden kann (siehe check_silhouette.py).

Koordinaten: X = vorwärts (Schnauze +X), Z = oben, Y = seitlich (Kamera blickt auf -Y).
Die Profilkurven wurden im Referenzbild (reference/00_dino_reference.png) in Pixeln
vermessen; 283 px = 1 Einheit, Schnauzenspitze bei X = 3.37.
"""
import math
import numpy as np

PX, TIPX, Y0 = 283.0, 1722.0, 585.0


def px(x, y):
    return (3.37 - (TIPX - x) / PX, (Y0 - y) / PX)


def w2px(X, Z):
    return (TIPX - (3.37 - X) * PX, Y0 - Z * PX)


# ---- Silhouette (ohne Hörner/Dornen) -------------------------------------
TOP = [px(*p) for p in [
    (1722, 592), (1720, 555), (1713, 520), (1699, 487), (1676, 458), (1642, 430), (1592, 402),
    (1545, 378), (1505, 352), (1472, 312), (1442, 278), (1402, 258), (1332, 243), (1252, 222),
    (1132, 192), (1002, 160), (902, 135), (842, 146), (762, 176), (702, 204), (602, 262),
    (540, 318), (480, 382), (400, 410), (302, 426), (182, 432)]] + [(-3.0, 0.28), (-4.5, 0.02), (-7.5, -0.35)]
BOT = [px(*p) for p in [
    (1722, 592), (1721, 628), (1714, 664), (1700, 690), (1672, 706), (1602, 720), (1502, 736),
    (1302, 756), (1102, 766), (952, 768), (902, 764), (868, 768), (838, 780), (800, 800),
    (750, 830), (700, 866), (640, 926)]] + [(-1.2, -1.95), (-2.1, -2.65), (-3.5, -3.35), (-7.5, -4.8)]
HW = [(3.37, 0.04), (3.34, 0.17), (3.25, 0.27), (3.05, 0.35), (2.6, 0.43), (2.0, 0.52), (1.5, 0.62),
      (1.28, 0.66), (0.9, 0.72), (0.55, 0.75), (0.25, 0.74), (-0.3, 0.74), (-1.0, 0.80), (-2.0, 0.98),
      (-3.0, 1.22), (-5.0, 1.62), (-7.5, 2.05)]
MOUTH = [px(*p) for p in [(884, 492), (940, 494), (1000, 502), (1100, 528), (1250, 580), (1350, 616),
                          (1450, 650), (1540, 672), (1620, 686), (1690, 690), (1716, 676)]]
EYE = px(1130, 335)
NOSTRIL = px(1612, 518)


def mouth_curve(n=8):
    """Dichte, leicht wellige Lippenlinie (organisch statt schnurgerade)."""
    d = _dense(MOUTH, n)
    x = d[:, 0]
    fade = np.clip((x - MOUTH[0][0]) / 0.3, 0, 1) * np.clip((MOUTH[-1][0] - x) / 0.15, 0, 1)
    d[:, 1] += fade * (0.010 * np.sin(13.0 * x + 0.6) + 0.006 * np.sin(31.0 * x + 2.0) + 0.004 * np.sin(57.0 * x))
    return d


def _dense(poly, n=40):
    """Catmull-Rom-Verdichtung einer Polylinie."""
    P = np.array(poly, dtype=float)
    P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for k in range(len(P) - 3):
        p0, p1, p2, p3 = P[k:k + 4]
        for u in np.linspace(0, 1, n, endpoint=False):
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u ** 2
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3))
    out.append(P[-2])
    return np.array(out)


_T = _dense(TOP); _B = _dense(BOT); _H = np.array(HW)[::-1]
_Ts = _T[np.argsort(_T[:, 0])]; _Bs = _B[np.argsort(_B[:, 0])]


def ztop(X):
    return np.interp(X, _Ts[:, 0], _Ts[:, 1])


def zbot(X):
    return np.interp(X, _Bs[:, 0], _Bs[:, 1])


def hwid(X):
    X = np.asarray(X, dtype=float)
    # glatte Interpolation der Breite
    d = _dense(np.array(HW)[::-1].tolist(), 20)
    d = d[np.argsort(d[:, 0])]
    return np.interp(X, d[:, 0], d[:, 1])


def sstep(a, b, x):
    t = np.clip((np.asarray(x, dtype=float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def gauss(d, w):
    return np.exp(-(np.asarray(d) / w) ** 2)


def dist_poly(P, poly):
    """Abstand der Punkte P (n,2) zu einer Polylinie (k,2)."""
    poly = np.array(poly, dtype=float)
    best = np.full(len(P), 1e9)
    for a, b in zip(poly[:-1], poly[1:]):
        ab = b - a
        t = np.clip(((P - a) @ ab) / (ab @ ab + 1e-12), 0, 1)
        d = np.linalg.norm(P - (a + t[:, None] * ab), axis=1)
        best = np.minimum(best, d)
    return best


def stations():
    xs = [3.37 - 0.22 * t * t for t in np.linspace(0.05, 1, 34)]
    x = xs[-1]
    while x > -0.9:
        x -= 0.0085; xs.append(x)
    step = 0.0085
    while x > -7.4:
        step = min(step * 1.045, 0.16); x -= step; xs.append(x)
    return np.array(xs)


# ---- Skulptur-Merkmale in der Profilebene (X,Z) ----------------------------
BROW = [(0.80, 1.10), (1.05, 1.20), (1.35, 1.23), (1.62, 1.15), (1.90, 1.02), (2.15, 0.93)]
PREORB = [(1.52, 0.80), (1.90, 0.66), (2.35, 0.52), (2.70, 0.42)]
CHEEK = [(0.55, 0.56), (1.05, 0.52), (1.55, 0.42), (2.05, 0.24), (2.5, 0.06)]
JAWLOW = [(0.50, -0.42), (1.5, -0.44), (2.6, -0.40), (3.1, -0.33)]
FOLDS = [
    ([(0.46, 1.45), (0.33, 1.0), (0.27, 0.5), (0.33, 0.0), (0.44, -0.5)], 0.036),
    ([(0.10, 1.40), (-0.04, 0.9), (-0.10, 0.3), (-0.04, -0.4), (0.06, -0.75)], 0.022),
    ([(-0.36, 1.22), (-0.52, 0.7), (-0.58, 0.1), (-0.52, -0.6), (-0.40, -1.1)], 0.020),
    ([(-0.85, 0.98), (-1.02, 0.4), (-1.10, -0.3), (-1.05, -1.0)], 0.018),
    ([(-1.40, 0.72), (-1.58, 0.1), (-1.66, -0.7), (-1.6, -1.3)], 0.016),
    ([(0.62, -0.20), (0.50, -0.45), (0.30, -0.62), (0.05, -0.80)], 0.022),   # Kehlfalte
]
DARKBAND = [(1.05, 0.95), (1.30, 0.86), (1.72, 0.66), (2.25, 0.56), (2.72, 0.46)]
ORANGE = [(2.16, 0.40, 0.24), (2.70, 0.08, 0.20), (1.62, 0.16, 0.22), (2.46, 0.74, 0.14),
          (0.95, -0.15, 0.25), (-0.9, 0.15, 0.32), (-1.7, -0.5, 0.35), (3.05, -0.05, 0.16)]
DARKBLOB = [(0.1, 0.75, 0.40), (-0.75, 0.55, 0.45), (-1.5, 0.15, 0.5), (-0.3, -0.35, 0.35),
            (-2.2, -0.6, 0.6), (2.9, 0.55, 0.2), (0.75, 1.0, 0.3)]


def build_body(M=320, seed=11, sym=False):
    xs = stations()
    N = len(xs)
    zt, zb, hw = ztop(xs), zbot(xs), hwid(xs)
    # kleine Abrundung der Spitze
    head = sstep(-1.1, 0.9, xs)                     # 1 = Kopf, 0 = Hals (weicher Übergang)
    zm = zb + (zt - zb) * (0.50 + 0.06 * head)
    t_ = np.linspace(0, 2 * np.pi, M, endpoint=False)
    a = t_ - 0.30 * np.sin(2 * t_) + (0.0 if sym else 0.28) * np.sin(t_)   # kameraseitig (-Y) zusätzlich verdichtet;                    # Ringpunkte an den Flanken verdichten
    c, s = np.cos(a), np.sin(a)
    pt = 2.25 + 0.95 * head                           # kantiges Schädeldach
    pb = 2.25 + 0.15 * head
    V = np.zeros((N, M, 3))
    for i in range(N):
        p = np.where(s >= 0, pt[i], pb[i])
        e = 2.0 / p
        y = hw[i] * np.sign(c) * np.abs(c) ** e
        z = np.where(s >= 0, zm[i] + (zt[i] - zm[i]) * np.abs(s) ** e, zm[i] - (zm[i] - zb[i]) * np.abs(s) ** e)
        # Unterkiefer nach unten schmaler; Schnauzenrücken schmaler (Dach)
        y = y * np.where(s < 0, 1 - (0.30 * head[i]) * s * s, 1 - 0.18 * head[i] * s ** 4)
        V[i, :, 0] = xs[i]; V[i, :, 1] = y; V[i, :, 2] = z

    def normals(V):
        du = np.gradient(V, axis=0); dv = np.roll(V, -1, axis=1) - np.roll(V, 1, axis=1)
        n = np.cross(dv, du)
        n /= (np.linalg.norm(n, axis=2, keepdims=True) + 1e-12)
        cen = np.zeros_like(V); cen[..., 0] = V[..., 0]; cen[..., 2] = zm[:, None]
        flip = np.sum(n * (V - cen), axis=2) < 0
        n[flip] *= -1
        return n

    Nrm = normals(V)
    P2 = V[..., [0, 2]].reshape(-1, 2)
    side = sstep(0.12, 0.55, np.abs(Nrm[..., 1])).reshape(-1)
    disp = np.zeros(N * M)
    crease = np.zeros(N * M)

    # Maul: überhängende Oberlippe, scharfer Spalt, zurückgesetzter Unterkiefer, Unterlippenwulst
    mc = mouth_curve()
    dm = dist_poly(P2, mc)
    md = mc[np.argsort(mc[:, 0])]
    zmouth = np.interp(P2[:, 0], md[:, 0], md[:, 1])
    inrange = sstep(MOUTH[0][0] - 0.05, MOUTH[0][0] + 0.12, P2[:, 0])
    above = P2[:, 1] > zmouth
    disp += -0.075 * gauss(dm, 0.013)                                        # Spalt
    disp += np.where(above, 0.052 * gauss(dm - 0.040, 0.032) + 0.020 * gauss(dm - 0.13, 0.07), 0.0)   # Oberlippe
    disp += np.where(~above, 0.030 * gauss(dm - 0.050, 0.030), 0.0) * inrange                        # Unterlippe
    disp += -0.042 * (~above) * inrange * (1 - sstep(0.03, 0.40, dm))         # Unterkiefer unter die Oberlippe
    crease += gauss(dm, 0.016)
    mouth_attr = gauss(dm, 0.011) * side
    lip_attr = gauss(dm, 0.034) * side * inrange
    # Falten am Maulwinkel
    C = np.array(MOUTH[0])
    for dx, dz, amp in ((-0.24, 0.07, 0.022), (-0.22, -0.07, 0.026), (-0.13, -0.22, 0.020), (-0.10, 0.16, 0.012)):
        poly = [C, C + [dx * 0.5, dz * 0.4], C + [dx, dz]]
        df = dist_poly(P2, _dense([tuple(p) for p in poly], 5))
        disp += -amp * gauss(df, 0.026) + amp * 0.6 * gauss(df - 0.06, 0.04)
        crease += 0.4 * gauss(df, 0.02)

    # Auge: kleine Höhle, mandelförmige Lider (vorn tiefer = grimmiger Blick), Überaugenwulst
    E = np.array(EYE)
    de = np.linalg.norm(P2 - E, axis=1)
    disp += -0.100 * gauss(de, 0.125)
    lid_up = [(-0.21, 0.035), (-0.12, 0.092), (0.0, 0.105), (0.11, 0.070), (0.20, -0.005)]
    lid_lo = [(-0.20, 0.0), (-0.09, -0.078), (0.03, -0.092), (0.14, -0.066), (0.21, -0.02)]
    d_up = dist_poly(P2, _dense([(E[0] + x, E[1] + z) for x, z in lid_up], 6))
    d_lo = dist_poly(P2, _dense([(E[0] + x, E[1] + z) for x, z in lid_lo], 6))
    disp += 0.082 * gauss(d_up, 0.040) + 0.055 * gauss(d_lo, 0.038)
    supra = [(E[0] - 0.36, E[1] + 0.13), (E[0] - 0.1, E[1] + 0.225), (E[0] + 0.2, E[1] + 0.20), (E[0] + 0.48, E[1] + 0.07)]
    disp += 0.070 * gauss(dist_poly(P2, _dense(supra, 6)), 0.075)
    disp += -0.030 * gauss(np.linalg.norm(P2 - (E + [0.05, -0.2]), axis=1), 0.12)       # Tränensack-Mulde
    # Schädel-Landmarken
    disp += 0.105 * gauss(dist_poly(P2, BROW), 0.115)
    disp += -0.058 * gauss(dist_poly(P2, PREORB), 0.15)                                 # Antorbital-Mulde
    disp += 0.055 * gauss(dist_poly(P2, CHEEK), 0.10)                                   # Jochbein
    disp += 0.034 * gauss(dist_poly(P2, JAWLOW), 0.10)
    disp += 0.060 * gauss(np.linalg.norm(P2 - np.array([0.66, 0.02]), axis=1), 0.34)    # Kiefermuskel
    disp += 0.050 * gauss(dist_poly(P2, [(1.02, 1.16), (0.97, 0.88), (0.90, 0.62)]), 0.07)   # Postorbital-Spange
    disp += -0.050 * gauss(np.linalg.norm(P2 - np.array([0.70, 0.86]), axis=1), 0.17)   # Schläfengrube
    disp += 0.050 * gauss(np.linalg.norm(P2 - np.array([0.50, 0.40]), axis=1), 0.13)    # Kiefergelenk
    disp += -0.028 * gauss(np.linalg.norm(P2 - np.array([1.35, -0.14]), axis=1), 0.28)  # Unterkiefer-Fenster
    disp += 0.032 * gauss(dist_poly(P2, [(2.30, 0.96), (2.70, 0.76), (3.05, 0.55)]), 0.07)   # Nasenkante
    disp += 0.030 * gauss(np.linalg.norm(P2 - np.array([3.05, -0.20]), axis=1), 0.14)   # Kinn
    # Nasenloch: schmaler Schlitz, kaum Rand
    dn = np.linalg.norm((P2 - np.array(NOSTRIL)) * np.array([1.5, 0.75]), axis=1)
    disp += -0.060 * gauss(dn, 0.030) + 0.014 * gauss(dn - 0.07, 0.04)
    crease += gauss(dn, 0.03)
    # Hals-/Nackenfalten (große) + viele feine, unregelmäßige Hautfalten
    for poly, amp in FOLDS:
        df = dist_poly(P2, _dense(poly, 8))
        disp += -amp * 0.6 * gauss(df, 0.05) + amp * 0.5 * gauss(df - 0.15, 0.12)
        crease += 0.35 * gauss(df, 0.04) * amp / 0.04
    rng = np.random.default_rng(seed)
    for k in range(30):
        x0 = rng.uniform(-6.8, 0.25)
        zt0, zb0 = float(ztop(x0)), float(zbot(x0))
        z1 = zt0 - rng.uniform(0.05, 0.5) * (zt0 - zb0); z0 = z1 - rng.uniform(0.25, 0.6) * (zt0 - zb0)
        ph, tilt, wob = rng.uniform(0, 6.28), rng.uniform(-0.25, 0.25), rng.uniform(0.03, 0.10)
        zz = np.linspace(z0, z1, 9)
        poly = [(x0 + tilt * (z - z0) + wob * math.sin(3.0 * z + ph), z) for z in zz]
        df = dist_poly(P2, _dense(poly, 4))
        amp = rng.uniform(0.006, 0.016)
        disp += -amp * gauss(df, 0.028) + amp * 0.6 * gauss(df - 0.07, 0.05)
        crease += 0.25 * gauss(df, 0.025)
    # unregelmäßige Beulen/Dellen, damit keine Fläche „glatt" bleibt
    for k in range(420):
        bx = rng.uniform(-7.0, 3.35); bz = rng.uniform(float(zbot(bx)), float(ztop(bx)))
        r = rng.uniform(0.05, 0.20)
        disp += rng.uniform(-1, 1) * 0.085 * r * gauss(np.linalg.norm(P2 - np.array([bx, bz]), axis=1), r)
    disp *= side
    Vf = V.reshape(-1, 3) + Nrm.reshape(-1, 3) * disp[:, None]
    for (bx, by, r, amp) in ((2.30, 0.16, 0.115, 0.17), (2.03, 0.20, 0.125, 0.19), (1.74, 0.30, 0.12, 0.12),
                             (1.38, 0.42, 0.13, 0.07), (0.95, 0.40, 0.14, 0.06)):
        for sg in (-1, 1):
            c3 = np.array([bx, sg * by, float(ztop(bx))])
            w = gauss(np.linalg.norm(Vf - c3, axis=1), r)
            Vf = Vf + (Nrm.reshape(-1, 3) * 0.5 + np.array([0, 0, 0.5])) * (amp * w)[:, None]

    # ---- Attribute (Farb-/Detailmasken) -----------------------------------
    u = (P2[:, 1] - np.repeat(zb, M)) / (np.repeat(zt - zb, M) + 1e-9)
    X = P2[:, 0]
    dark = 0.95 * gauss(de, 0.30) + 0.85 * gauss(dist_poly(P2, DARKBAND), 0.17)
    dark += 0.60 * sstep(0.50, 0.9, u) * (1 - sstep(0.3, 1.0, X))            # Nacken/Rücken dunkel
    dark += 0.35 * sstep(0.80, 1.0, u) * sstep(0.3, 1.0, X)                  # Schädeldach etwas dunkler
    for (bx, bz, r) in DARKBLOB:
        dark += 0.7 * gauss(np.linalg.norm(P2 - np.array([bx, bz]), axis=1), r)
    orange = np.zeros(N * M)
    for (bx, bz, r) in ORANGE:
        orange += gauss(np.linalg.norm(P2 - np.array([bx, bz]), axis=1), r)
    fine = np.clip(gauss(de, 0.36) + gauss(dm, 0.10) * 0.8 + gauss(dn, 0.2) * 0.8, 0, 1)
    mdd = mouth_curve()
    cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(mdd, axis=0), axis=1))])
    near = np.zeros(len(P2), dtype=int)
    for i0 in range(0, len(P2), 20000):
        blk = P2[i0:i0 + 20000]
        near[i0:i0 + 20000] = np.argmin(np.linalg.norm(blk[:, None, :] - mdd[None, :, :], axis=2), axis=1)
    attrs = {
        'mouthd': np.where(inrange > 0.5, dm, 9.0) + (1 - side) * 9.0, 'mouthu': cum[near],
        'mouths': np.where(above, 1.0, 0.0),
        'dark': np.clip(dark, 0, 1), 'orange': np.clip(orange, 0, 1), 'fine': fine,
        'crease': np.clip(crease, 0, 1) * side, 'mouth': mouth_attr, 'lip': lip_attr, 'belly': sstep(0.30, 0.0, u),
        'eyed': de,
    }

    F = []
    for i in range(N - 1):
        r0 = i * M; r1 = r0 + M
        for j in range(M):
            j2 = (j + 1) % M
            F.append((r0 + j, r0 + j2, r1 + j2, r1 + j))
    c0 = len(Vf)
    Vf = np.vstack([Vf, [[xs[0] + 0.012, 0, 0.5 * (zt[0] + zb[0])]], [[xs[-1], 0, zm[-1]]]])
    for k in attrs:
        attrs[k] = np.concatenate([attrs[k], [attrs[k][0], attrs[k][-1]]])
    for j in range(M):
        j2 = (j + 1) % M
        F.append((c0, j2, j))
        F.append((c0 + 1, (N - 1) * M + j, (N - 1) * M + j2))
    grid = Vf[:N * M].reshape(N, M, 3)
    return Vf, F, attrs, {'xs': xs, 'grid': grid, 'nrm': Nrm}


class Surface:
    """Abfragen auf der fertigen (deformierten) Oberfläche."""

    def __init__(self, info):
        self.xs, self.g, self.n = info['xs'], info['grid'], info['nrm']

    def _i(self, X):
        return int(np.argmin(np.abs(self.xs - X)))

    def side(self, X, Z, sgn=-1):
        i = self._i(X)
        ring = self.g[i]
        m = (ring[:, 1] * sgn) > 0
        idx = np.where(m)[0]
        j = idx[np.argmin(np.abs(ring[idx, 2] - Z))]
        return ring[j].copy(), self.n[i, j].copy()

    def top(self, X, yoff=0.0):
        i = self._i(X)
        ring = self.g[i]
        up = ring[:, 2] > np.median(ring[:, 2])
        idx = np.where(up)[0]
        j = idx[np.argmin(np.abs(ring[idx, 1] - yoff))]
        return ring[j].copy(), self.n[i, j].copy()


def cone_geo(base, au, av, tip, nseg=10, nring=12, power=0.85, bend=(0, 0, 0), embed=0.3, tip_r=0.02):
    """Kegel/Finne mit elliptischer Basis (Halbachsen au, av), gebogen. -> verts, faces, t"""
    base, au, av, tip, bend = (np.array(v, dtype=float) for v in (base, au, av, tip, bend))
    ts = [-embed] + list(np.linspace(0, 1, nseg + 1))
    V, T = [], []
    for t in ts:
        tc = max(t, 0.0)
        cen = base + (tip - base) * t + bend * math.sin(math.pi * tc)
        sc = 1.12 if t < 0 else max((1 - tc) ** power, tip_r)
        for k in range(nring):
            a = 2 * math.pi * k / nring
            V.append(cen + (au * math.cos(a) + av * math.sin(a)) * sc)
            T.append(tc)
    F = []
    for i in range(len(ts) - 1):
        for k in range(nring):
            k2 = (k + 1) % nring
            F.append((i * nring + k, i * nring + k2, (i + 1) * nring + k2, (i + 1) * nring + k))
    c = len(V); V.append(tip); T.append(1.0)
    last = (len(ts) - 1) * nring
    for k in range(nring):
        F.append((c, last + k, last + (k + 1) % nring))
    return V, F, T


def build_horns(S, seed=4):
    rng = np.random.default_rng(seed)
    HV, HF, HT = [], [], []

    def add(*a, **k):
        v, f, t = cone_geo(*a, **k)
        o = len(HV); HV.extend(v); HF.extend([tuple(i + o for i in fc) for fc in f]); HT.extend(t)

    # Nasenhorn: seitlich abgeflachte Finne auf dem Schnauzenrücken
    b, n = S.top(2.86)
    tipp = px(1590, 272)
    add(b - np.array([0, 0, 0.03]), (0.215, 0, -0.05), (0, 0.115, 0), (tipp[0], 0, tipp[1]),
        nseg=18, nring=20, power=0.80, bend=(-0.035, 0, 0.0))
    # Rückendornen (Mittellinie + je eine seitliche Reihe)
    X = 0.37; i = 0
    while X > -7.0:
        f = min(1.0, (0.4 - X) / 5.0)
        h = (0.10 + 0.04 * (i % 2) + 0.03 * rng.random()) * (1 + 0.8 * f) * rng.uniform(0.7, 1.35)
        r = 0.085 * (1 + 0.5 * f)
        b, n = S.top(X)
        add(b - np.array([0, 0, 0.02]), (r * 1.15, 0, 0), (0, r * 0.75, 0), b + np.array([-0.04 - 0.35 * h, 0, h]),
            nseg=9, nring=12, power=0.85, bend=(0.03, 0, 0.02))
        for sg in (-1, 1):
            b2, n2 = S.top(X - 0.17, sg * (0.24 + 0.1 * f))
            d = n2 + np.array([-0.5, 0, 0.5]); d /= np.linalg.norm(d)
            hh = h * 0.55
            add(b2 - d * 0.02, (r * 0.8, 0, 0), (0, r * 0.7, 0), b2 + d * hh, nseg=7, nring=10, power=0.8)
        X -= (0.31 + 0.06 * rng.random()) * (1 + 0.5 * f); i += 1
    # Höcker an der Halsseite
    knobs = [px(530, 430), px(590, 580), px(575, 405), px(390, 600), px(330, 715), px(185, 500), px(240, 440),
             px(700, 330), px(640, 300), px(470, 520), px(300, 560), px(450, 700), px(560, 760), px(215, 640)]
    for _ in range(26):
        knobs.append((rng.uniform(-6.5, -2.2), rng.uniform(-2.5, 0.2)))
    for sg in (-1, 1):
        for (X, Z) in knobs:
            b, n = S.side(X, Z, sg)
            d = n + np.array([-0.45, 0, 0.12]); d /= np.linalg.norm(d)
            h = 0.075 + 0.04 * rng.random(); r = 0.062 + 0.02 * rng.random()
            # Basis-Achsen in der Tangentialebene
            t1 = np.cross(n, [0, 0, 1.0]); t1 /= np.linalg.norm(t1) + 1e-9
            t2 = np.cross(n, t1)
            add(b - n * 0.015, t1 * r, t2 * r, b + d * h, nseg=6, nring=10, power=0.75)
    return HV, HF, HT


if __name__ == '__main__':
    V, F, A, info = build_body()
    print(len(V), len(F))
