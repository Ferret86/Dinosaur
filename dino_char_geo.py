#!/usr/bin/env python3
"""
Ganzkörper-Erweiterung des Dinosauriers (reines numpy): Rumpf + Schwanz als
Verlängerung des vermessenen Kopf-/Halsprofils, Beine, Arme, Krallen, Dornen,
Skelett-Gelenke und Skinning-Gewichte.

Koordinaten wie in dino_geo: X vorwärts, Z oben, Y seitlich. Boden bei Z = GROUND.
"""
import math
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dino_geo as G

GROUND = -11.95
HIPX = -10.6
TAILX = -24.5


def enable_full_body(head_step=0.012):
    """Profilkurven bis zur Schwanzspitze verlängern (verändert dino_geo global)."""
    # Raubsaurier-Proportionen: Schädel ~1/8 der Länge, tiefer schmaler Brustkorb, Hüfte als
    # höchster Punkt des Rückens, Bauch steigt zum Becken an, kräftige tiefe Schwanzwurzel.
    G.TOP[-3:] = [(-3.0, 0.26), (-4.2, -0.05), (-5.5, -0.42), (-7.0, -0.50), (-9.0, -0.28), (-10.6, -0.15),
                  (-12.2, -0.42), (-14.5, -0.95), (-17.5, -1.60), (-21.0, -2.15), (-24.7, -2.50)]
    G.BOT[-4:] = [(-1.2, -1.90), (-2.2, -2.50), (-3.3, -3.05), (-4.4, -4.10), (-5.6, -5.50), (-7.0, -6.25),
                  (-8.4, -6.00), (-9.6, -5.40), (-10.6, -5.15), (-11.6, -4.60), (-12.8, -3.98), (-14.5, -3.52),
                  (-17.5, -3.15), (-21.0, -2.90), (-24.7, -2.72)]
    G.HW[-3:] = [(-3.0, 1.15), (-4.4, 1.45), (-5.6, 1.78), (-7.2, 1.98), (-9.0, 1.92), (-10.6, 1.78),
                 (-12.2, 1.52), (-14.0, 1.22), (-17.0, 0.82), (-20.5, 0.45), (-23.5, 0.15), (-24.7, 0.03)]
    G._T = G._dense(G.TOP); G._B = G._dense(G.BOT)
    G._Ts = G._T[np.argsort(G._T[:, 0])]; G._Bs = G._B[np.argsort(G._B[:, 0])]

    def stations():
        xs = [3.37 - 0.22 * t * t for t in np.linspace(0.05, 1, 34)]
        x = xs[-1]
        while x > -0.9:
            x -= head_step; xs.append(x)
        step = head_step
        while x > TAILX:
            step = min(step * 1.05, 0.20); x -= step; xs.append(x)
        return np.array(xs)
    G.stations = stations


def zmid(X):
    return 0.5 * (G.ztop(X) + G.zbot(X))


# ---- Skelett ---------------------------------------------------------------
SPINE_X = [TAILX, -22.0, -19.6, -17.2, -14.9, -12.7, HIPX, -8.4, -6.2, -4.3, -2.3, -0.2, 3.3]
SPINE_NAMES = ['tail6', 'tail5', 'tail4', 'tail3', 'tail2', 'tail1', 'spine1', 'spine2', 'chest', 'neck1',
               'neck2', 'head']


def leg_pts(sg):
    """Kontrollpunkte (x, y, z, r_vorn_hinten, r_seitlich) des Beins."""
    raw = [(-10.7, 0.95, -1.15, 1.30, 0.55), (-10.6, 1.30, -2.3, 2.55, 1.12), (-9.8, 1.62, -4.0, 2.30, 1.18),
           (-9.0, 1.78, -5.2, 1.65, 1.00), (-8.5, 1.80, -6.0, 1.20, 0.86),
           (-9.0, 1.78, -6.9, 1.25, 0.84), (-9.9, 1.72, -8.0, 0.88, 0.66),
           (-10.9, 1.68, -9.3, 0.55, 0.50), (-10.55, 1.68, -10.3, 0.46, 0.46),
           (-10.0, 1.68, -11.25, 0.56, 0.66), (-9.8, 1.68, -11.5, 0.44, 0.60)]
    return [(x, sg * y, z, a, b) for (x, y, z, a, b) in raw]


def arm_pts(sg):
    return [(-5.5, sg * 1.45, -4.3, 0.72, 0.60), (-5.95, sg * 1.70, -5.0, 0.60, 0.50),
            (-6.4, sg * 1.80, -5.75, 0.45, 0.40), (-6.0, sg * 1.78, -6.2, 0.37, 0.33),
            (-5.5, sg * 1.75, -6.6, 0.30, 0.27), (-5.2, sg * 1.73, -6.82, 0.30, 0.30)]


def joints():
    """name -> (head, tail, parent)"""
    J = {}
    P = lambda x: np.array([x, 0.0, float(zmid(x))])
    J['root'] = (P(HIPX), P(HIPX) + [0, 0, 1.2], None)
    par = 'root'
    for k in range(6, 12):                              # spine1 .. head (nach vorn)
        J[SPINE_NAMES[k]] = (P(SPINE_X[k]), P(SPINE_X[k + 1]), par); par = SPINE_NAMES[k]
    par = 'root'
    for k in range(5, -1, -1):                          # tail1 .. tail6 (nach hinten)
        J[SPINE_NAMES[k]] = (P(SPINE_X[k + 1]), P(SPINE_X[k]), par); par = SPINE_NAMES[k]
    for sg, sd in ((1, 'L'), (-1, 'R')):
        L = np.array(leg_pts(sg))[:, :3]
        hip, knee, ankle, ball = L[1] + [0, 0, -0.2], L[4], L[7], L[9]
        toe = ball + [2.3, 0, -0.35]
        J['thigh.' + sd] = (hip, knee, 'root')
        J['shin.' + sd] = (knee, ankle, 'thigh.' + sd)
        J['foot.' + sd] = (ankle, ball, 'shin.' + sd)
        J['toes.' + sd] = (ball, toe, 'foot.' + sd)
        A = np.array(arm_pts(sg))[:, :3]
        J['upperarm.' + sd] = (A[0], A[2], 'chest')
        J['forearm.' + sd] = (A[2], A[4], 'upperarm.' + sd)
        J['hand.' + sd] = (A[4], A[4] + (A[5] - A[4]) * 3.0, 'forearm.' + sd)
    return J


def spine_weights(X):
    """Gewichte entlang der Wirbelsäule -> dict name -> array (weiche Übergänge an den Gelenken)."""
    X = np.asarray(X, dtype=float)
    n = len(SPINE_NAMES)
    T = []
    for k in range(1, n):
        d = 0.38 * min(SPINE_X[k] - SPINE_X[k - 1], SPINE_X[k + 1] - SPINE_X[k])
        T.append(G.sstep(SPINE_X[k] - d, SPINE_X[k] + d, X))
    W = {}
    for k in range(n):
        lo = T[k - 1] if k > 0 else np.ones_like(X)
        hi = 1 - T[k] if k < n - 1 else np.ones_like(X)
        W[SPINE_NAMES[k]] = lo * hi
    return W


def chain_weights(t, cuts, names, blend=0.05):
    """Gewichte entlang eines Gliedmaßen-Parameters t (0..1); cuts = Gelenk-Parameter."""
    W = {}
    T = [G.sstep(c - blend, c + blend, t) for c in cuts]
    for k, nm in enumerate(names):
        lo = T[k - 1] if k > 0 else np.ones_like(t)
        hi = 1 - T[k] if k < len(names) - 1 else np.ones_like(t)
        W[nm] = lo * hi
    return W


# ---- Gliedmaßen ------------------------------------------------------------
def tube(ctrl, nring=28, dens=10, cap=True):
    """Schlauch mit elliptischem Querschnitt entlang Catmull-Rom-Pfad.
    ctrl: (x,y,z,r_sagittal,r_lateral). -> V, F, t (0..1 nach Kontrollpunkt-Index), uv (u um den Ring, v entlang)"""
    D = G._dense([tuple(c) for c in ctrl], dens)
    n = len(D)
    C, RS, RL = D[:, :3], D[:, 3], D[:, 4]
    tpar = np.linspace(0, 1, n)
    V, Tt, UV = [], [], []
    for i in range(n):
        T = C[min(i + 1, n - 1)] - C[max(i - 1, 0)]; T /= np.linalg.norm(T)
        U = np.array([0, 1.0, 0]); U = U - T * (U @ T); U /= np.linalg.norm(U)
        Wv = np.cross(T, U)
        for j in range(nring):
            a = 2 * math.pi * j / nring
            V.append(C[i] + U * RL[i] * math.cos(a) + Wv * RS[i] * math.sin(a))
            Tt.append(tpar[i])
    F, FUV = [], []
    for i in range(n - 1):
        for j in range(nring):
            j2 = (j + 1) % nring
            F.append((i * nring + j, i * nring + j2, (i + 1) * nring + j2, (i + 1) * nring + j))
            FUV.append(((j / nring, tpar[i]), ((j + 1) / nring, tpar[i]), ((j + 1) / nring, tpar[i + 1]), (j / nring, tpar[i + 1])))
    if cap:
        for end, ring0 in ((0, 0), (1, (n - 1) * nring)):
            c = len(V); V.append(C[0] if end == 0 else C[-1] + (C[-1] - C[-2]) * 1.5); Tt.append(float(end))
            for j in range(nring):
                j2 = (j + 1) % nring
                F.append((c, ring0 + j2, ring0 + j) if end == 0 else (c, ring0 + j, ring0 + j2))
                FUV.append(((0.5, float(end)),) * 3)
    return np.array(V), F, np.array(Tt), FUV


class Parts:
    """Sammelt Teilnetze mit Gewichten, UV-Inseln und Material-Index."""

    def __init__(self):
        self.V, self.F, self.FUV, self.FM, self.W, self.attr = [], [], [], [], [], {}
        self.islands = []          # (face_start, face_end, aspect)

    def add(self, V, F, FUV, W, mat, aspect=1.0, size=1.0, **attr):
        o = len(self.V); f0 = len(self.F)
        self.V.extend([tuple(v) for v in V])
        self.F.extend([tuple(i + o for i in f) for f in F])
        self.FUV.extend(FUV); self.FM.extend([mat] * len(F))
        n = len(V)
        for i in range(n):
            self.W.append({k: float(w[i]) if hasattr(w, '__len__') else float(w) for k, w in W.items()})
        for k, a in attr.items():
            self.attr.setdefault(k, [0.0] * o)
            self.attr[k].extend([float(x) for x in (a if hasattr(a, '__len__') else [a] * n)])
        for k in self.attr:
            if len(self.attr[k]) < o + n:
                self.attr[k].extend([0.0] * (o + n - len(self.attr[k])))
        self.islands.append((f0, len(self.F), aspect, size))

    def pack(self, x0=0.0, x1=1.0, pad=0.004):
        """Inseln in Regale packen: Höhe ~ aspect (Länge/Umfang)."""
        order = sorted(range(len(self.islands)), key=lambda i: -self.islands[i][2] * self.islands[i][3])
        # Skalierung iterativ so wählen, dass alles in [0,1] passt
        def layout(s):
            x, y, rowh, out = x0, 0.0, 0.0, {}
            for i in order:
                w, h = s * self.islands[i][3], s * self.islands[i][3] * self.islands[i][2]
                if x + w > x1:
                    x = x0; y += rowh + pad; rowh = 0.0
                out[i] = (x, y, w, h); x += w + pad; rowh = max(rowh, h)
            return out, y + rowh
        lo, hi = 0.001, 1.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            _, H = layout(mid)
            if H > 1.0 or mid * max(i[3] for i in self.islands) > (x1 - x0):
                hi = mid
            else:
                lo = mid
        out, _ = layout(lo)
        for i, (f0, f1, asp, _sz) in enumerate(self.islands):
            x, y, w, h = out[i]
            for f in range(f0, f1):
                self.FUV[f] = tuple((x + u * (w - pad), y + v * (h - pad)) for (u, v) in self.FUV[f])


SKIN, HORN = 0, 1


def cone(P, base, au, av, tip, W, aspect=1.0, **kw):
    size = kw.pop('size', 1.0)
    V, F, T = G.cone_geo(base, au, av, tip, **kw)
    nring = kw.get('nring', 12)
    FUV = []
    for f in F:
        if len(f) == 4:
            i = f[0] // nring; j = f[0] % nring
            nrow = (len(V) - 1) // nring
            FUV.append(((j / nring, i / nrow), ((j + 1) / nring, i / nrow), ((j + 1) / nring, (i + 1) / nrow), (j / nring, (i + 1) / nrow)))
        else:
            FUV.append(((0.5, 1.0),) * 3)
    P.add(V, F, FUV, W, HORN, aspect, size, tpos=T)


def build_limbs(P):
    skin_attr = dict(mouthd=9.0, eyed=9.0, mouthu=0.0, mouths=0.0, dark=0.0, orange=0.0, fine=0.0, crease=0.0,
                     mouth=0.0, lip=0.0, belly=0.0)
    for sg, sd in ((1, 'L'), (-1, 'R')):
        # ---- Bein
        ctrl = leg_pts(sg)
        V, F, t, FUV = tube(ctrl, nring=36, dens=12)
        n = len(ctrl) - 1
        W = chain_weights(t, [4 / n, 7 / n, 9.4 / n], ['thigh.' + sd, 'shin.' + sd, 'foot.' + sd, 'toes.' + sd], 0.06)
        a = dict(skin_attr)
        a['dark'] = np.clip(0.45 * G.sstep(0.55, 1.0, t) + 0.55 * G.sstep(0.25, 0.9, np.sin(t * 34.0 + 0.8 * np.sin(V[:, 0] * 2.0))) * G.sstep(0.05, 0.3, t), 0, 1)
        a['orange'] = 0.5 * G.gauss(t - 0.30, 0.12)
        a['fine'] = 0.5 * G.sstep(0.6, 1.0, t)
        a['belly'] = 0.0
        P.add(V, F, FUV, W, SKIN, 2.2, 9.0, **a)
        ball = np.array(ctrl[9][:3])
        # Zehen (3 nach vorn, 1 kleine Afterzehe) + Krallen
        for (yo, ln, r0, ang) in ((0.0, 2.35, 0.36, 0.0), (0.62, 1.90, 0.31, 0.42), (-0.62, 1.90, 0.31, -0.42)):
            d = np.array([math.cos(ang), sg * math.sin(ang) if False else math.sin(ang), 0.0])
            b0 = ball + [0.05, yo * 0.6, -0.12]
            pts = [tuple(b0) + (r0 * 1.05, r0 * 1.1),
                   tuple(b0 + d * ln * 0.38 + [0, 0, 0.10]) + (r0 * 0.95, r0 * 1.0),
                   tuple(b0 + d * ln * 0.72 + [0, 0, -0.02]) + (r0 * 0.80, r0 * 0.85),
                   tuple(b0 + d * ln + [0, 0, -0.16]) + (r0 * 0.62, r0 * 0.66)]
            V, F, t, FUV = tube(pts, nring=16, dens=6)
            P.add(V, F, FUV, {'toes.' + sd: 1.0}, SKIN, 1.2, 2.6, **dict(skin_attr, dark=0.45, fine=0.6))
            tipb = b0 + d * ln + [0, 0, -0.16]
            cone(P, tipb - d * 0.05, (0, 0, r0 * 0.60), np.cross(d, [0, 0, 1.0]) * r0 * 0.50,
                 tipb + d * 0.80 + [0, 0, -0.26], {'toes.' + sd: 1.0}, 1.6, size=1.6, nseg=8, nring=12, power=0.8,
                 bend=(0, 0, 0.14), embed=0.4)
        # Afterzehe (innen, hinten)
        hb = np.array(ctrl[8][:3]) + [-0.15, -sg * 0.30, -0.2]
        d = np.array([-0.55, -sg * 0.55, -0.62]); d /= np.linalg.norm(d)
        pts = [tuple(hb) + (0.24, 0.24), tuple(hb + d * 0.45) + (0.19, 0.19)]
        V, F, t, FUV = tube(pts, nring=10, dens=4)
        P.add(V, F, FUV, {'foot.' + sd: 1.0}, SKIN, 0.8, **dict(skin_attr, dark=0.45))
        cone(P, hb + d * 0.42, np.cross(d, [0, 1.0, 0]) * 0.15, np.cross(d, np.cross(d, [0, 1.0, 0])) * 0.13,
             hb + d * 0.95, {'foot.' + sd: 1.0}, 1.4, nseg=6, nring=10, power=0.8, embed=0.4)
        # ---- Arm
        ctrl = arm_pts(sg)
        V, F, t, FUV = tube(ctrl, nring=22, dens=8)
        n = len(ctrl) - 1
        W = chain_weights(t, [2 / n, 4 / n], ['upperarm.' + sd, 'forearm.' + sd, 'hand.' + sd], 0.07)
        P.add(V, F, FUV, W, SKIN, 2.2, 3.5, **skin_attr)
        hand = np.array(ctrl[-1][:3])
        hd = np.array(ctrl[-1][:3]) - np.array(ctrl[-2][:3]); hd /= np.linalg.norm(hd)
        for yo in (-0.20, 0.0, 0.20):
            d = hd + np.array([0, yo * 1.4, 0]); d /= np.linalg.norm(d)
            b0 = hand + [0, yo, 0] - hd * 0.05
            pts = [tuple(b0) + (0.14, 0.13), tuple(b0 + d * 0.38) + (0.11, 0.10)]
            V, F, t, FUV = tube(pts, nring=10, dens=4)
            P.add(V, F, FUV, {'hand.' + sd: 1.0}, SKIN, 0.8, **dict(skin_attr, dark=0.3))
            cone(P, b0 + d * 0.36, np.cross(d, [0, 1.0, 0]) * 0.095, np.array([0, 0.08, 0]),
                 b0 + d * 0.78 + [0.02, 0, -0.14], {'hand.' + sd: 1.0}, 1.4, nseg=6, nring=10, power=0.8,
                 bend=(0.04, 0, 0.03), embed=0.4)


def build_spikes(P, S, seed=4):
    """Nasenhorn, Rückendornen bis zur Schwanzspitze, Höcker an Hals und Flanken."""
    rng = np.random.default_rng(seed)

    def Wx(x):
        return {k: float(v[0]) for k, v in spine_weights(np.array([x])).items() if float(v[0]) > 1e-4}

    b, n = S.top(2.86)
    tipp = G.px(1590, 272)
    cone(P, b - np.array([0, 0, 0.03]), (0.215, 0, -0.05), (0, 0.115, 0), (tipp[0], 0, tipp[1]), {'head': 1.0}, 2.2, size=3.0,
         nseg=18, nring=20, power=0.80, bend=(-0.035, 0, 0.0))
    X = 0.37; i = 0
    while X > TAILX + 1.5:
        f = min(1.0, (0.4 - X) / 5.0) * (1 - 0.72 * G.sstep(-9.0, -24.0, X))
        h = (0.10 + 0.04 * (i % 2) + 0.03 * rng.random()) * (1 + 1.3 * f) * rng.uniform(0.7, 1.35)
        r = 0.085 * (1 + 0.7 * f)
        b, n = S.top(X)
        w = Wx(X)
        cone(P, b - np.array([0, 0, 0.02]), (r * 1.15, 0, 0), (0, r * 0.75, 0), b + np.array([-0.04 - 0.35 * h, 0, h]),
             w, 1.3, nseg=9, nring=12, power=0.85, bend=(0.03, 0, 0.02))
        if X > -11.5:
            for sg in (-1, 1):
                b2, n2 = S.top(X - 0.17, sg * (0.24 + 0.1 * f))
                d = n2 + np.array([-0.5, 0, 0.5]); d /= np.linalg.norm(d)
                cone(P, b2 - d * 0.02, (r * 0.8, 0, 0), (0, r * 0.7, 0), b2 + d * h * 0.55, w, 0.9,
                     nseg=7, nring=10, power=0.8)
        X -= (0.31 + 0.06 * rng.random()) * (1 + 0.9 * f); i += 1
    knobs = [G.px(530, 430), G.px(590, 580), G.px(575, 405), G.px(390, 600), G.px(330, 715), G.px(185, 500),
             G.px(240, 440), G.px(700, 330), G.px(640, 300), G.px(470, 520), G.px(300, 560)]
    for _ in range(55):
        x = rng.uniform(-16.0, -2.0)
        zt, zb = float(G.ztop(x)), float(G.zbot(x))
        knobs.append((x, zt - rng.uniform(0.08, 0.55) * (zt - zb)))
    for sg in (-1, 1):
        for (X, Z) in knobs:
            b, n = S.side(X, Z, sg)
            d = n + np.array([-0.45, 0, 0.12]); d /= np.linalg.norm(d)
            sc = 1.0 + 0.6 * G.sstep(-3.0, -9.0, X)
            h = (0.075 + 0.04 * rng.random()) * sc; r = (0.062 + 0.02 * rng.random()) * sc
            t1 = np.cross(n, [0, 0, 1.0]); t1 /= np.linalg.norm(t1) + 1e-9
            t2 = np.cross(n, t1)
            cone(P, b - n * 0.015, t1 * r, t2 * r, b + d * h, Wx(X), 0.9, nseg=6, nring=10, power=0.75)


def build_all(M=320):
    enable_full_body()
    V, F, A, info = G.build_body(M=M, sym=True)
    # Körperzeichnung: dunkle Querbänder über Rücken und Schwanz, rostfarbene Flanken
    X, Z = V[:, 0], V[:, 2]
    zt, zb = G.ztop(X), G.zbot(X)
    u = np.clip((Z - zb) / (zt - zb + 1e-9), 0, 1)
    fb = G.sstep(-1.5, -4.5, X)
    wob = 0.6 * np.sin(Z * 1.3 + X * 0.35) + 0.35 * np.sin(Z * 3.1 + 1.7)
    band = G.sstep(0.15, 0.85, np.sin(X * 1.55 + wob))
    reach = G.sstep(0.22, 0.75, u + 0.12 * np.sin(X * 2.3)) * (1 + 0.6 * G.sstep(-11.0, -18.0, X))
    A['dark'] = np.clip(A['dark'] + fb * 0.85 * band * np.clip(reach, 0, 1), 0, 1)
    A['orange'] = np.clip(A['orange'] + fb * 0.55 * G.gauss(u - 0.42, 0.16) * (0.5 + 0.5 * np.sin(X * 0.9 + 1.0)) * (1 - band), 0, 1)
    S = G.Surface(info)
    P = Parts()
    build_limbs(P)
    build_spikes(P, S)
    P.pack()
    return V, F, A, info, S, P


if __name__ == '__main__':
    V, F, A, info, S, P = build_all()
    print('body', len(V), 'parts', len(P.V), len(P.F), 'islands', len(P.islands))
    uv = np.array([u for f in P.FUV for u in f])
    print('uv range', uv.min(0), uv.max(0))
