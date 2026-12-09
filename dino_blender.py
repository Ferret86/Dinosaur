#!/usr/bin/env python3
"""
Dinosaurier-Kopf in Blender (bpy) – prozedural, ohne heruntergeladene Modelle.

Nachbau des Referenzbilds (gehörnter Theropode im Profil, hexagonale Schuppenhaut,
grünes Auge) und Anwendung der 8 Schritte aus dem Reel – OHNE die Gasse nachzubauen:

  1 model        2 base colour   3 texture     4 shading
  5 lighting     6 fog           7 rain        8 post-processing (post.py)

Aufruf:  python dino_blender.py --stage 8 --out renders/dino_stage8_raw.png
"""
import sys, math, argparse, os
import numpy as np
import bpy, bmesh
from mathutils import Vector, Euler, Quaternion

# --------------------------------------------------------------------------
# Hilfsfunktionen
# --------------------------------------------------------------------------
def lin(h, a=1.0):
    """sRGB-Hex -> lineare RGBA"""
    h = h.lstrip('#')
    r, g, b = (int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    f = lambda c: ((c + 0.055) / 1.055) ** 2.4 if c > 0.04045 else c / 12.92
    return (f(r), f(g), f(b), a)


def smoothstep(a, b, x):
    t = min(max((x - a) / (b - a), 0.0), 1.0)
    return t * t * (3 - 2 * t)


# --------------------------------------------------------------------------
# Geometrie: Kopf + Hals als „Loft" elliptischer (super-elliptischer) Querschnitte
# --------------------------------------------------------------------------
# x = vorwärts (Schnauze bei +x), z = oben, y = seitlich (Kamera sieht die -y Seite)
STATIONS = np.array([
    # x      zc     hw     hh     p
    [3.37,  0.00,  0.035, 0.05,  2.0],
    [3.34,  0.00,  0.17,  0.22,  2.1],
    [3.22,  0.02,  0.30,  0.36,  2.3],
    [3.00,  0.10,  0.41,  0.52,  2.4],
    [2.70,  0.22,  0.51,  0.68,  2.5],
    [2.30,  0.35,  0.63,  0.86,  2.5],
    [1.70,  0.42,  0.77,  1.03,  2.6],
    [1.30,  0.47,  0.83,  1.07,  2.6],
    [0.60,  0.55,  0.86,  1.15,  2.6],
    [-0.30, 0.38,  0.90,  1.30,  2.6],
    [-1.20, 0.00,  0.98,  1.50,  2.6],
    [-2.00, -0.50, 1.08,  1.62,  2.6],
    [-3.00, -1.10, 1.25,  1.90,  2.6],
    [-5.00, -2.00, 1.65,  2.50,  2.6],
    [-8.00, -3.40, 2.20,  3.30,  2.6],
])


def catmull(arr, n):
    P = np.vstack([2 * arr[0] - arr[1], arr, 2 * arr[-1] - arr[-2]])
    out = []
    for i in range(n):
        t = i * (len(arr) - 1) / (n - 1)
        k = min(int(t), len(arr) - 2)
        u = t - k
        p0, p1, p2, p3 = P[k], P[k + 1], P[k + 2], P[k + 3]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u ** 2
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3))
    return np.array(out)


DENSE = catmull(STATIONS, 600)          # x absteigend
_XS = DENSE[::-1, 0]


def params(x):
    return np.array([np.interp(x, _XS, DENSE[::-1, c]) for c in range(5)])


def ring_pt(prm, a):
    x, zc, hw, hh, p = prm
    c, s = math.cos(a), math.sin(a)
    e = 2.0 / p
    return np.array([x, hw * math.copysign(abs(c) ** e, c), zc + hh * math.copysign(abs(s) ** e, s)])


def surf(x, alpha, side=-1):
    """Punkt + äußere Normale auf der Oberfläche. alpha: Höhenwinkel (0 = seitlich, +pi/2 = oben)."""
    prm = params(x)
    a = math.pi - alpha if side < 0 else alpha
    p = ring_pt(prm, a)
    p1 = ring_pt(params(x + 0.01), a)
    p2 = ring_pt(prm, a + 0.01)
    n = np.cross(p1 - p, p2 - p)
    n = n / (np.linalg.norm(n) + 1e-9)
    if np.dot(n, p - np.array([prm[0], 0, prm[1]])) < 0:
        n = -n
    return Vector(p), Vector(n)


EYE_X, EYE_ALPHA = 1.30, 0.30


def eye_point():
    return surf(EYE_X, EYE_ALPHA, -1)


def _bumps():
    pe, ne = eye_point()
    ey, ez = abs(pe.y), pe.z
    return [
        # (x, |y|, z, Radius, Amplitude)
        (EYE_X, ey, ez, 0.33, -0.12),                       # Augenhöhle
        (EYE_X + 0.15, ey * 0.80, ez + 0.52, 0.42, 0.12),   # Brauenwulst
        (EYE_X + 0.95, ey * 0.55, ez + 0.52, 0.34, 0.07),
        (0.55, 0.84, 0.15, 0.60, 0.075),                    # Jochbein / Wange
        (-0.05, 0.84, -0.50, 0.55, 0.085),                  # Kieferwinkel
        (2.60, 0.34, 0.90, 0.32, 0.05),                     # Nasenbein
        (3.05, 0.40, 0.18, 0.22, 0.035),                    # Nasenrand
        (3.15, 0.33, -0.12, 0.28, 0.04),                    # Oberlippe
    ]


def displace_points(V):
    """Lokale Auswölbungen/Vertiefungen (beidseitig) auf beliebige Oberflächenpunkte anwenden."""
    V = np.array(V, dtype=float).reshape(-1, 3)
    prm = np.array([params(v[0]) for v in V])
    out = V.copy(); out[:, 0] = 0; out[:, 2] = V[:, 2] - prm[:, 1]
    out /= (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)
    V0 = V.copy()
    for (bx, by, bz, r, amp) in _bumps():
        for sgn in (-1, 1):
            c = np.array([bx, sgn * by, bz])
            d = np.linalg.norm(V0 - c, axis=1)
            V = V + out * (amp * np.exp(-(d / r) ** 2))[:, None]
    for bx in (2.1, 2.4, 2.7):
        c = np.array([bx, 0, params(bx)[1] + params(bx)[3]])
        d = np.linalg.norm(V0 - c, axis=1)
        V = V + out * (0.045 * np.exp(-(d / 0.22) ** 2))[:, None]
    return V


def surf2(x, alpha, side=-1):
    """Wie surf(), aber auf der deformierten Oberfläche."""
    p, n = surf(x, alpha, side)
    q = displace_points([p])[0]
    return Vector(q), n


def build_loft(M=72, N=170):
    S = catmull(STATIONS, N)
    V = []
    for st in S:
        for j in range(M):
            V.append(ring_pt(st, 2 * math.pi * j / M))
    V = np.array(V)
    F = []
    for i in range(N - 1):
        for j in range(M):
            a = i * M + j
            b = i * M + (j + 1) % M
            F.append([a, b, b + M, a + M])
    # Kappen
    c0 = len(V); V = np.vstack([V, [S[0][0] + 0.015, 0, S[0][1]]])
    c1 = len(V); V = np.vstack([V, [S[-1][0], 0, S[-1][1]]])
    for j in range(M):
        F.append([c0, (j + 1) % M, j])
        F.append([c1, (N - 1) * M + j, (N - 1) * M + (j + 1) % M])

    V = displace_points(V)
    return V, F


def tube_mesh(path, radii, nring=8):
    path = [Vector(p) for p in path]
    n = len(path)
    T = [(path[min(i + 1, n - 1)] - path[max(i - 1, 0)]).normalized() for i in range(n)]
    ref = Vector((0, 0, 1)) if abs(T[0].z) < 0.9 else Vector((1, 0, 0))
    U = T[0].cross(ref).normalized()
    verts, faces = [], []
    for i in range(n):
        U = (U - T[i] * U.dot(T[i])).normalized()
        V = T[i].cross(U)
        for j in range(nring):
            ang = 2 * math.pi * j / nring
            verts.append(path[i] + (U * math.cos(ang) + V * math.sin(ang)) * radii[i])
    for i in range(n - 1):
        for j in range(nring):
            a = i * nring + j
            b = i * nring + (j + 1) % nring
            faces.append([a, b, b + nring, a + nring])
    c0 = len(verts); verts.append(path[0])
    c1 = len(verts); verts.append(path[-1])
    for j in range(nring):
        faces.append([c0, (j + 1) % nring, j])
        faces.append([c1, (n - 1) * nring + j, (n - 1) * nring + (j + 1) % nring])
    return verts, faces


def horn_geo(P, D, L, R, bend=(0, 0, 0), nseg=12, nring=10, embed=0.22, tip=0.004):
    """Gebogener, verjüngter Dorn. Liefert (verts, faces, t-Attribut)."""
    P = Vector(P); D = Vector(D).normalized(); bend = Vector(bend)
    ts = [-embed] + [i / nseg for i in range(nseg + 1)]
    path, rad, tt = [], [], []
    for t in ts:
        tc = max(t, 0.0)
        path.append(P + D * (t * L) + bend * (tc ** 2))
        rad.append(R * 1.05 if t < 0 else max(R * (1 - tc) ** 0.8, tip))
        tt.append(tc)
    v, f = tube_mesh(path, rad, nring)
    tattr = []
    for i in range(len(path)):
        tattr += [tt[i]] * nring
    tattr += [tt[0], tt[-1]]
    return v, f, tattr


def torus_geo(center, normal, R, r, flat=0.55, Mu=48, Mv=12):
    n = Vector(normal).normalized()
    ref = Vector((0, 0, 1)) if abs(n.z) < 0.9 else Vector((1, 0, 0))
    t1 = n.cross(ref).normalized(); t2 = n.cross(t1)
    verts, faces = [], []
    for i in range(Mu):
        u = 2 * math.pi * i / Mu
        radial = t1 * math.cos(u) + t2 * math.sin(u)
        for j in range(Mv):
            v = 2 * math.pi * j / Mv
            rr = R + r * math.cos(v)
            verts.append(Vector(center) + radial * rr + n * (r * flat * math.sin(v)))
    for i in range(Mu):
        for j in range(Mv):
            a = i * Mv + j; b = i * Mv + (j + 1) % Mv
            c = ((i + 1) % Mu) * Mv + (j + 1) % Mv; d = ((i + 1) % Mu) * Mv + j
            faces.append([a, b, c, d])
    return verts, faces


def new_object(name, verts, faces, mat=None, subsurf=(1, 2), attr=None, smooth=True):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in verts], [], faces)
    me.update()
    bm = bmesh.new(); bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me); bm.free()
    if smooth:
        for p in me.polygons:
            p.use_smooth = True
    if attr is not None:
        for nm, arr in attr.items():
            a = me.attributes.new(nm, 'FLOAT', 'POINT')
            a.data.foreach_set('value', [float(x) for x in arr])
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    if subsurf:
        m = ob.modifiers.new('Sub', 'SUBSURF')
        m.levels, m.render_levels = subsurf
    if mat:
        ob.data.materials.append(mat)
    return ob


# --------------------------------------------------------------------------
# Node-Helfer
# --------------------------------------------------------------------------
class NB:
    def __init__(self, mat):
        mat.use_nodes = True
        self.nt = mat.node_tree
        self.nt.nodes.clear()

    def node(self, t, **kw):
        n = self.nt.nodes.new(t)
        for k, v in kw.items():
            setattr(n, k, v)
        return n

    def put(self, sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.nt.links.new(v, sock)
        elif v is not None:
            sock.default_value = v

    def ins(self, node, **vals):
        for k, v in vals.items():
            self.put(node.inputs[k.replace('_', ' ')], v)
        return node

    def math(self, op, a, b=None, clamp=False):
        n = self.node('ShaderNodeMath', operation=op, use_clamp=clamp)
        self.put(n.inputs[0], a)
        if b is not None:
            self.put(n.inputs[1], b)
        return n.outputs[0]

    def vmath(self, op, a, b=None, s=None):
        n = self.node('ShaderNodeVectorMath', operation=op)
        self.put(n.inputs[0], a)
        if b is not None:
            self.put(n.inputs[1], b)
        if s is not None:
            n.inputs['Scale'].default_value = s
        return n

    def maprange(self, v, a, b, c=0.0, d=1.0, smooth=True):
        n = self.node('ShaderNodeMapRange', clamp=True,
                      interpolation_type='SMOOTHSTEP' if smooth else 'LINEAR')
        for i, x in enumerate((v, a, b, c, d)):
            self.put(n.inputs[i], x)
        return n.outputs[0]

    def lerp(self, fac, a, b):
        n = self.node('ShaderNodeMix', data_type='FLOAT')
        self.put(n.inputs[0], fac); self.put(n.inputs[2], a); self.put(n.inputs[3], b)
        return n.outputs[0]

    def mixc(self, fac, a, b, blend='MIX'):
        n = self.node('ShaderNodeMix', data_type='RGBA', blend_type=blend)
        self.put(n.inputs[0], fac); self.put(n.inputs[6], a); self.put(n.inputs[7], b)
        return n.outputs[2]

    def ramp(self, v, stops, interp='LINEAR'):
        n = self.node('ShaderNodeValToRGB')
        n.color_ramp.interpolation = interp
        el = n.color_ramp.elements
        while len(el) > 2:
            el.remove(el[-1])
        el[0].position, el[0].color = stops[0]
        el[1].position, el[1].color = stops[1]
        for pos, col in stops[2:]:
            e = el.new(pos); e.color = col
        self.put(n.inputs['Fac'], v)
        return n

    def noise(self, vec, scale, detail=3.0, rough=0.55, dist=0.0):
        n = self.node('ShaderNodeTexNoise', noise_dimensions='3D')
        self.put(n.inputs['Vector'], vec)
        n.inputs['Scale'].default_value = scale
        n.inputs['Detail'].default_value = detail
        n.inputs['Roughness'].default_value = rough
        n.inputs['Distortion'].default_value = dist
        return n

    def voronoi(self, vec, scale, feature='F1', rand=1.0):
        n = self.node('ShaderNodeTexVoronoi', voronoi_dimensions='3D', feature=feature)
        self.put(n.inputs['Vector'], vec)
        n.inputs['Scale'].default_value = scale
        n.inputs['Randomness'].default_value = rand
        return n

    def _sep(self, vec):
        n = self.node('ShaderNodeSeparateXYZ')
        self.put(n.inputs[0], vec)
        return n


# --------------------------------------------------------------------------
# Materialien
# --------------------------------------------------------------------------
def mat_simple(name, color, rough=0.6, emit=None, emit_s=0.0, metallic=0.0):
    m = bpy.data.materials.new(name)
    nb = NB(m)
    out = nb.node('ShaderNodeOutputMaterial')
    bs = nb.node('ShaderNodeBsdfPrincipled')
    nb.ins(bs, Base_Color=color, Roughness=rough, Metallic=metallic)
    if emit is not None:
        nb.ins(bs, Emission_Color=emit, Emission_Strength=emit_s)
    nb.nt.links.new(bs.outputs['BSDF'], out.inputs['Surface'])
    return m


def mat_skin(stage, eye):
    m = bpy.data.materials.new('Skin')
    nb = NB(m)
    out = nb.node('ShaderNodeOutputMaterial')
    bs = nb.node('ShaderNodeBsdfPrincipled')
    nb.nt.links.new(bs.outputs['BSDF'], out.inputs['Surface'])
    if stage == 1:
        nb.ins(bs, Base_Color=(0.55, 0.55, 0.55, 1), Roughness=0.7)
        return m
    if stage == 2:
        nb.ins(bs, Base_Color=lin('#8a7658'), Roughness=0.65)
        return m

    tc = nb.node('ShaderNodeTexCoord')
    P = tc.outputs['Object']
    # leichte Verzerrung, damit die Schuppen nicht zu gleichmäßig sind
    nz0 = nb.noise(P, 7.0, 2.0, 0.5)
    off = nb.vmath('SUBTRACT', nz0.outputs['Color'], (0.5, 0.5, 0.5))
    off = nb.vmath('SCALE', off.outputs[0], s=0.035)
    pw = nb.vmath('ADD', P, off.outputs[0]).outputs[0]

    X = nb._sep(P)
    # Schuppengröße: fein am Kopf, grob am Hals
    neck_mask = nb.maprange(X.outputs['X'], 1.2, -1.4, 0.0, 1.0)
    edgeA = nb.voronoi(pw, 21.0, 'DISTANCE_TO_EDGE', 0.9).outputs['Distance']
    edgeB = nb.voronoi(pw, 10.0, 'DISTANCE_TO_EDGE', 0.9).outputs['Distance']
    cellA = nb.voronoi(pw, 21.0, 'F1', 0.9).outputs['Color']
    cellB = nb.voronoi(pw, 10.0, 'F1', 0.9).outputs['Color']
    edge = nb.lerp(neck_mask, edgeA, edgeB)
    cell = nb.lerp(neck_mask, nb._sep(cellA).outputs['X'], nb._sep(cellB).outputs['X'])
    # zusätzlich eine winzige Schuppenebene (Körnung)
    edgeC = nb.voronoi(pw, 70.0, 'DISTANCE_TO_EDGE', 1.0).outputs['Distance']

    plate = nb.ramp(edge, [(0.0, (0, 0, 0, 1)), (0.05, (0.62, 0.62, 0.62, 1)), (0.17, (1, 1, 1, 1))])
    plate_h = nb.math('MULTIPLY', nb._sep(plate.outputs['Color']).outputs['X'],
                      nb.math('ADD', 0.8, nb.math('MULTIPLY', cell, 0.4)))
    micro = nb.ramp(edgeC, [(0.0, (0, 0, 0, 1)), (0.12, (1, 1, 1, 1))])
    micro_h = nb._sep(micro.outputs['Color']).outputs['X']
    height = nb.math('ADD', plate_h, nb.math('MULTIPLY', micro_h, 0.22))

    # ---- Farbe -------------------------------------------------------------
    low = nb.noise(P, 1.25, 4.0, 0.55).outputs['Fac']
    base = nb.ramp(low, [(0.30, lin('#4d463f')), (0.47, lin('#7a6a52')), (0.66, lin('#a38d68'))]).outputs['Color']
    patchn = nb.noise(nb.vmath('ADD', P, (3.1, 1.7, 0.4)).outputs[0], 2.4, 3.0, 0.5).outputs['Fac']
    patch = nb.maprange(patchn, 0.52, 0.72, 0.0, 0.65)
    base = nb.mixc(patch, base, lin('#8a5f3a'))
    nzv = nb._sep(nb.node('ShaderNodeNewGeometry').outputs['Normal']).outputs['Z']
    dors = nb.maprange(nzv, 0.15, 0.85, 0.0, 0.75)
    base = nb.mixc(dors, base, lin('#37332f'))
    belly = nb.maprange(nzv, -0.05, -0.65, 0.0, 0.8)
    base = nb.mixc(belly, base, lin('#bdae8d'))
    # dunkle Augenpartie
    eyeabs = nb.vmath('ABSOLUTE', P)
    sy = nb._sep(eyeabs.outputs[0])
    pabs = nb.node('ShaderNodeCombineXYZ')
    nb.put(pabs.inputs['X'], nb._sep(P).outputs['X'])
    nb.put(pabs.inputs['Y'], sy.outputs['Y'])
    nb.put(pabs.inputs['Z'], nb._sep(P).outputs['Z'])
    dist = nb.vmath('DISTANCE', pabs.outputs[0], (eye.x, abs(eye.y), eye.z)).outputs['Value']
    dwob = nb.noise(P, 6.0, 3.0, 0.6).outputs['Fac']
    dist = nb.math('ADD', dist, nb.math('MULTIPLY', nb.math('SUBTRACT', dwob, 0.5), 0.35))
    ring = nb.maprange(dist, 0.62, 0.15, 0.0, 0.85)
    base = nb.mixc(ring, base, lin('#2b2926'))
    # Nasenpartie leicht dunkler
    nose = nb.maprange(nb.vmath('DISTANCE', P, (3.2, 0.0, 0.0)).outputs['Value'], 0.9, 0.2, 0.0, 0.35)
    base = nb.mixc(nose, base, lin('#5a4b3b'))
    # Variation pro Schuppe + Spalten verdunkeln
    var = nb.math('ADD', 0.78, nb.math('MULTIPLY', cell, 0.42))
    gray = nb.node('ShaderNodeCombineColor')
    for ch in ('Red', 'Green', 'Blue'):
        nb.put(gray.inputs[ch], var)
    base = nb.mixc(1.0, base, gray.outputs[0], 'MULTIPLY')
    crev = nb.ramp(edge, [(0.0, (0.28, 0.28, 0.28, 1)), (0.09, (1, 1, 1, 1))]).outputs['Color']
    base = nb.mixc(1.0, base, crev, 'MULTIPLY')

    rough = 0.62
    drop = None
    if stage >= 4:
        # ---- nasse Haut: Tropfen + Rinnsale ------------------------------
        dv = nb.voronoi(P, 38.0, 'F1', 1.0)
        pick = nb.maprange(nb._sep(dv.outputs['Color']).outputs['X'], 0.86, 0.9, 0.0, 1.0, smooth=False)
        dome = nb.maprange(dv.outputs['Distance'], 0.34, 0.0, 0.0, 1.0)
        drop = nb.math('MULTIPLY', pick, dome)
        height = nb.math('ADD', height, nb.math('MULTIPLY', drop, 1.6))
        mp = nb.node('ShaderNodeMapping')
        nb.put(mp.inputs['Scale'], (26.0, 26.0, 2.6))
        nb.put(mp.inputs['Vector'], P)
        streak = nb.noise(mp.outputs[0], 1.0, 3.0, 0.5).outputs['Fac']
        wet = nb.maprange(streak, 0.46, 0.62, 0.0, 1.0)
        r_top = nb.lerp(nb.maprange(edge, 0.02, 0.15, 0.0, 1.0), 0.66, 0.34)
        rough = nb.math('MULTIPLY', r_top, nb.lerp(wet, 1.0, 0.45))
        rough = nb.math('MULTIPLY', rough, nb.lerp(drop, 1.0, 0.1))

    bump = nb.node('ShaderNodeBump')
    nb.put(bump.inputs['Height'], height)
    bump.inputs['Distance'].default_value = 0.020
    bump.inputs['Strength'].default_value = 1.0
    nb.ins(bs, Base_Color=base, Roughness=rough)
    nb.nt.links.new(bump.outputs['Normal'], bs.inputs['Normal'])
    if stage >= 4:
        nb.ins(bs, Subsurface_Weight=0.07, Subsurface_Scale=0.05,
               Specular_IOR_Level=0.55, Coat_Weight=0.22, Coat_Roughness=0.07)
        bs.inputs['Subsurface Radius'].default_value = (1.0, 0.45, 0.25)
    return m


def mat_horn(stage):
    m = bpy.data.materials.new('Horn')
    nb = NB(m)
    out = nb.node('ShaderNodeOutputMaterial')
    bs = nb.node('ShaderNodeBsdfPrincipled')
    nb.nt.links.new(bs.outputs['BSDF'], out.inputs['Surface'])
    if stage == 1:
        nb.ins(bs, Base_Color=(0.55, 0.55, 0.55, 1), Roughness=0.7)
        return m
    if stage == 2:
        nb.ins(bs, Base_Color=lin('#b09a74'), Roughness=0.55)
        return m
    at = nb.node('ShaderNodeAttribute', attribute_name='tpos')
    tc = nb.node('ShaderNodeTexCoord')
    base = nb.ramp(at.outputs['Fac'], [(0.0, lin('#2f2923')), (0.35, lin('#7d6c52')), (0.8, lin('#c4b490')),
                                       (1.0, lin('#e2d6b8'))]).outputs['Color']
    mp = nb.node('ShaderNodeMapping')
    nb.put(mp.inputs['Scale'], (60.0, 60.0, 9.0)); nb.put(mp.inputs['Vector'], tc.outputs['Object'])
    rid = nb.noise(mp.outputs[0], 1.0, 4.0, 0.6).outputs['Fac']
    var = nb.math('ADD', 0.72, nb.math('MULTIPLY', rid, 0.55))
    g = nb.node('ShaderNodeCombineColor')
    for ch in ('Red', 'Green', 'Blue'):
        nb.put(g.inputs[ch], var)
    base = nb.mixc(1.0, base, g.outputs[0], 'MULTIPLY')
    bump = nb.node('ShaderNodeBump')
    nb.put(bump.inputs['Height'], rid)
    bump.inputs['Distance'].default_value = 0.02
    nb.ins(bs, Base_Color=base, Roughness=0.5 if stage < 4 else 0.38)
    nb.nt.links.new(bump.outputs['Normal'], bs.inputs['Normal'])
    if stage >= 4:
        nb.ins(bs, Coat_Weight=0.2, Coat_Roughness=0.08)
    return m


def mat_eye(stage):
    m = bpy.data.materials.new('Eye')
    nb = NB(m)
    out = nb.node('ShaderNodeOutputMaterial')
    bs = nb.node('ShaderNodeBsdfPrincipled')
    nb.nt.links.new(bs.outputs['BSDF'], out.inputs['Surface'])
    if stage == 1:
        nb.ins(bs, Base_Color=(0.55, 0.55, 0.55, 1), Roughness=0.7)
        return m
    if stage == 2:
        nb.ins(bs, Base_Color=lin('#0f6b3c'), Roughness=0.4)
        return m
    tc = nb.node('ShaderNodeTexCoord')
    nrm = nb.vmath('NORMALIZE', tc.outputs['Object'])
    s = nb._sep(nrm.outputs[0])
    u, w, v = s.outputs['X'], nb.math('MULTIPLY', s.outputs['Y'], -1.0), s.outputs['Z']
    rr = nb.math('DIVIDE', nb.math('SQRT', nb.math('ADD', nb.math('MULTIPLY', u, u), nb.math('MULTIPLY', v, v))), 0.80)
    iris = nb.ramp(rr, [(0.0, lin('#16a867')), (0.28, lin('#0e8a52')), (0.55, lin('#066b3a')),
                        (0.82, lin('#023f22')), (0.98, lin('#010d08'))]).outputs['Color']
    fib = nb.noise(nb.vmath('MULTIPLY', tc.outputs['Object'], (1.0, 0.25, 1.0)).outputs[0], 38.0, 3.0, 0.6).outputs['Fac']
    fibc = nb.math('ADD', 0.6, nb.math('MULTIPLY', fib, 0.9))
    g = nb.node('ShaderNodeCombineColor')
    for ch in ('Red', 'Green', 'Blue'):
        nb.put(g.inputs[ch], fibc)
    iris = nb.mixc(1.0, iris, g.outputs[0], 'MULTIPLY')
    in_iris = nb.maprange(w, 0.60, 0.66, 0.0, 1.0)
    sclera = lin('#0b0d09')
    col = nb.mixc(in_iris, sclera, iris)
    pupil = nb.math('MULTIPLY', nb.maprange(nb.math('ABSOLUTE', u), 0.115, 0.07, 0.0, 1.0),
                    nb.maprange(w, 0.45, 0.55, 0.0, 1.0))
    col = nb.mixc(pupil, col, (0, 0, 0, 1))
    nb.ins(bs, Base_Color=col, Roughness=0.12 if stage >= 4 else 0.4)
    emit_amt = nb.math('MULTIPLY', in_iris, nb.math('SUBTRACT', 1.0, pupil))
    nb.put(bs.inputs['Emission Color'], iris)
    nb.put(bs.inputs['Emission Strength'], nb.math('MULTIPLY', emit_amt, 0.55))
    nb.ins(bs, Coat_Weight=1.0 if stage >= 4 else 0.0, Coat_Roughness=0.01)
    return m


# --------------------------------------------------------------------------
# Szene
# --------------------------------------------------------------------------
def add_light(kind, loc, energy, color, size=1.0, target=None, name='L'):
    ld = bpy.data.lights.new(name, kind)
    ld.energy = energy
    ld.color = color[:3]
    if kind == 'AREA':
        ld.shape = 'RECTANGLE'; ld.size = size; ld.size_y = size * 1.5
    elif kind == 'POINT':
        ld.shadow_soft_size = size
    ob = bpy.data.objects.new(name, ld)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = loc
    if target is not None:
        d = Vector(target) - Vector(loc)
        ob.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    return ob


def build_rain(count, seed, lamp_pos, strength):
    rng = np.random.default_rng(seed)
    verts, faces, rnd = [], [], []
    slant = Vector((0.16, 0.0, -1.0)).normalized()
    for i in range(count):
        x = rng.uniform(-9.5, 6.5)
        y = rng.uniform(-22.0, 7.0)
        z = rng.uniform(-5.5, 7.5)
        near = (y < -12)
        L = rng.uniform(0.7, 1.5) * (1.3 if near else 1.0)
        r = rng.uniform(0.004, 0.009) * (1.6 if near else 1.0)
        c = Vector((x, y, z))
        a = c - slant * (L / 2); b = c + slant * (L / 2)
        base = len(verts)
        side1 = Vector((1, 0, 0)); side2 = slant.cross(side1).normalized(); side1 = side2.cross(slant).normalized()
        for k in range(3):
            ang = 2 * math.pi * k / 3
            off = (side1 * math.cos(ang) + side2 * math.sin(ang)) * r
            verts.append(a + off * 0.3)
        for k in range(3):
            ang = 2 * math.pi * k / 3
            off = (side1 * math.cos(ang) + side2 * math.sin(ang)) * r
            verts.append(b + off)
        for k in range(3):
            k2 = (k + 1) % 3
            faces.append([base + k, base + k2, base + 3 + k2, base + 3 + k])
        rr = rng.uniform(0.25, 1.0)
        rnd += [rr] * 6
    mat = bpy.data.materials.new('Rain')
    nb = NB(mat)
    out = nb.node('ShaderNodeOutputMaterial')
    em = nb.node('ShaderNodeEmission')
    tr = nb.node('ShaderNodeBsdfTransparent')
    mx = nb.node('ShaderNodeMixShader')
    at = nb.node('ShaderNodeAttribute', attribute_name='rnd')
    tc = nb.node('ShaderNodeTexCoord')
    d = nb.vmath('DISTANCE', tc.outputs['Object'], tuple(lamp_pos)).outputs['Value']
    near_lamp = nb.maprange(d, 14.0, 1.0, 0.0, 1.0)
    glow = nb.math('ADD', 0.35, nb.math('MULTIPLY', near_lamp, 5.0))
    nb.put(em.inputs['Strength'], nb.math('MULTIPLY', nb.math('MULTIPLY', at.outputs['Fac'], glow), strength))
    nb.put(em.inputs['Color'], nb.mixc(near_lamp, lin('#a9bfe6'), lin('#ffd9a0')))
    nb.put(mx.inputs[0], nb.math('MULTIPLY', at.outputs['Fac'], 0.75))
    nb.nt.links.new(tr.outputs[0], mx.inputs[1])
    nb.nt.links.new(em.outputs[0], mx.inputs[2])
    nb.nt.links.new(mx.outputs[0], out.inputs['Surface'])
    ob = new_object('Rain', verts, faces, mat, subsurf=None, attr={'rnd': rnd}, smooth=False)
    ob.visible_shadow = False
    return ob


def setup_world(stage, fog_density):
    w = bpy.data.worlds.new('W')
    bpy.context.scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputWorld')
    bg = nt.nodes.new('ShaderNodeBackground')
    nt.links.new(bg.outputs[0], out.inputs['Surface'])
    if stage < 5:
        bg.inputs['Color'].default_value = (0.20, 0.20, 0.21, 1)
        bg.inputs['Strength'].default_value = 1.0
    else:
        bg.inputs['Color'].default_value = (0.0, 0.0, 0.0, 1)
        bg.inputs['Strength'].default_value = 1.0
    if stage >= 6 and fog_density > 0:
        vs = nt.nodes.new('ShaderNodeVolumeScatter')
        vs.inputs['Color'].default_value = lin('#c9d3e6')
        vs.inputs['Density'].default_value = fog_density
        vs.inputs['Anisotropy'].default_value = 0.55
        nt.links.new(vs.outputs[0], out.inputs['Volume'])


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', type=int, default=8)
    ap.add_argument('--out', default='renders/dino_raw.png')
    ap.add_argument('--res', type=int, default=1280, help='Breite in px (16:9)')
    ap.add_argument('--samples', type=int, default=64)
    ap.add_argument('--fog', type=float, default=0.035)
    ap.add_argument('--rain', type=int, default=5500)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--blend', default='')
    a = ap.parse_args(argv)
    stage = a.stage

    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene

    pe, ne = eye_point()
    # ---- Materialien
    skin = mat_skin(stage, pe)
    horn = mat_horn(stage)
    eyem = mat_eye(stage)
    lipm = mat_simple('Lip', lin('#3a1c1a') if stage >= 2 else (0.55, 0.55, 0.55, 1), 0.45)
    nosem = mat_simple('Nostril', lin('#0c0807') if stage >= 2 else (0.55, 0.55, 0.55, 1), 0.5)

    # ---- Körper
    V, F = build_loft()
    body = new_object('Body', V, F, skin, subsurf=(1, 3))

    # ---- Hörner & Dornen
    HV, HF, HT = [], [], []

    def add_horn(P, D, L, R, bend=(0, 0, 0), nseg=12, nring=10):
        v, f, t = horn_geo(P, D, L, R, bend, nseg, nring)
        o = len(HV)
        HV.extend(v); HF.extend([[i + o for i in fc] for fc in f]); HT.extend(t)

    # Nasenhorn (auf der Schnauze über dem Nasenloch, nach vorn/oben)
    p, n = surf2(2.88, math.pi / 2, -1)
    p = p + Vector((0, 0, 0.0))
    add_horn(p, Vector((0.62, 0, 1.0)), 0.55, 0.19, bend=(0.14, 0, -0.06), nseg=16, nring=14)
    # Brauen-Höcker über dem Auge / davor (breite, flache Kegel)
    for sg in (-1, 1):
        for (bx, al, L, R) in ((1.62, 1.12, 0.30, 0.15), (2.18, 1.08, 0.22, 0.13), (1.10, 1.15, 0.2, 0.12)):
            pp, nn = surf2(bx, al, sg)
            add_horn(pp, (nn + Vector((-0.25, 0, 0.45))).normalized(), L, R, bend=(-0.04, 0, 0.0))
    # Rückendornen
    xs = np.arange(0.95, -7.0, -0.46)
    for i, x in enumerate(xs):
        f = i / len(xs)
        L = 0.36 - 0.10 * f + (0.02 if i % 2 else 0)
        R = 0.105
        pp, nn = surf2(float(x), math.pi / 2, -1)
        add_horn(pp, Vector((-0.42, 0, 1.0)), L, R, bend=(-0.13, 0, -0.02), nseg=10, nring=8)
        for sg in (-1, 1):
            pp, nn = surf2(float(x) - 0.12, math.pi / 2 - 0.55, sg)
            add_horn(pp, (nn + Vector((-0.45, 0, 0.0))).normalized(), L * 0.6, R * 0.8, bend=(-0.07, 0, -0.03), nseg=8, nring=8)
    # Höcker seitlich am Hals
    for sg in (-1, 1):
        for i, x in enumerate(np.arange(0.15, -4.2, -0.50)):
            pp, nn = surf2(float(x), 0.62 - 0.05 * i, sg)
            add_horn(pp, (nn + Vector((-0.5, 0, 0.1))).normalized(), 0.14 + 0.03 * (i % 2), 0.075,
                     bend=(-0.04, 0, 0), nseg=7, nring=8)
    horns = new_object('Horns', HV, HF, horn, subsurf=(1, 2), attr={'tpos': HT})

    # ---- Augen + Lider
    LV, LF = [], []
    for sg in (-1, 1):
        pp, nn = surf2(EYE_X, EYE_ALPHA, sg)
        dirv = (nn + Vector((0.42, 0, 0.05))).normalized()
        eye = bpy.data.objects.new('Eye%d' % sg, bpy.data.meshes.new('EyeM%d' % sg))
        bm = bmesh.new(); bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=32, radius=0.165)
        bm.to_mesh(eye.data); bm.free()
        for p_ in eye.data.polygons:
            p_.use_smooth = True
        eye.data.materials.append(eyem)
        sc.collection.objects.link(eye)
        eye.location = pp - nn * 0.035
        eye.rotation_euler = dirv.to_track_quat('-Y', 'Z').to_euler()
        # Lidring (gequetschter Torus)
        v, f = torus_geo(pp - nn * 0.012, nn, 0.205, 0.055, 0.8)
        o = len(LV); LV.extend(v); LF.extend([[i + o for i in fc] for fc in f])
    lids = new_object('Lids', LV, LF, skin, subsurf=(1, 2))

    # ---- Mundlinie
    for sg in (-1, 1):
        path, rad = [], []
        for x in np.linspace(3.30, 0.65, 40):
            t = (3.30 - x) / (3.30 - 0.65)
            al = -0.02 - 0.40 * smoothstep(0.0, 1.0, t) - 0.045 * math.sin(t * 9.0) * (1 - t)
            p, n = surf2(float(x), al, sg)
            path.append(p + n * 0.006)
            rad.append(0.020 * (0.45 + 0.55 * math.sin(math.pi * min(t * 1.15, 1.0)) ** 0.5))
        v, f = tube_mesh(path, rad, 6)
        new_object('Mouth%d' % sg, v, f, lipm, subsurf=(0, 1))
    # Nasenlöcher
    for sg in (-1, 1):
        p, n = surf2(2.98, 0.45, sg)
        bm = bmesh.new(); bmesh.ops.create_uvsphere(bm, u_segments=20, v_segments=12, radius=0.055)
        me = bpy.data.meshes.new('Nos'); bm.to_mesh(me); bm.free()
        ob = bpy.data.objects.new('Nostril%d' % sg, me)
        sc.collection.objects.link(ob)
        ob.location = p - n * 0.01
        ob.scale = (1.5, 0.5, 0.55)
        ob.rotation_euler = n.to_track_quat('Y', 'Z').to_euler()
        ob.data.materials.append(nosem)

    # ---- Welt, Licht, Nebel
    setup_world(stage, a.fog)
    lamp = (-3.2, -5.0, 5.6)
    if stage < 5:
        add_light('AREA', (-4, -9, 7), 900, (1, 1, 1), 5.0, target=(0, 0, 0.5), name='Key')
        add_light('AREA', (7, -8, 3), 350, (0.9, 0.95, 1.0), 5.0, target=(0, 0, 0.5), name='Fill')
        add_light('AREA', (3, 6, 6), 500, (1, 1, 1), 4.0, target=(0, 0, 0.5), name='Rim')
    else:
        add_light('POINT', lamp, 5200, (1.0, 0.60, 0.28), 0.35, name='StreetLamp')
        add_light('AREA', (6.5, -3.5, 2.8), 2400, (0.32, 0.52, 1.0), 2.4, target=(1.0, 0, 0.6), name='BlueWindow')
        add_light('AREA', (-7.5, 3.0, 2.0), 260, (0.35, 0.5, 0.9), 4.0, target=(0, 0, 0.4), name='Fill')
        add_light('POINT', (4.5, -6.5, 0.2), 90, (1.0, 0.65, 0.35), 0.8, name='BounceLow')

    if stage >= 7 and a.rain > 0:
        build_rain(a.rain, a.seed, lamp, 1.5)

    # ---- Kamera
    cam = bpy.data.cameras.new('Cam')
    cam.lens = 120
    cam.sensor_width = 36
    cam.dof.use_dof = stage >= 5
    cam.dof.focus_distance = 29.0
    cam.dof.aperture_fstop = 2.8
    co = bpy.data.objects.new('Cam', cam)
    sc.collection.objects.link(co)
    target = Vector((0.81, 0.0, 0.40))
    co.location = target + Vector((-3.4, -19.0, 0.9))
    co.rotation_euler = (target - co.location).to_track_quat('-Z', 'Y').to_euler()
    sc.camera = co
    cam.dof.focus_distance = (Vector(pe) - co.location).length

    # ---- Render
    r = sc.render
    r.engine = 'CYCLES'
    r.resolution_x = a.res
    r.resolution_y = int(a.res * 9 / 16)
    r.resolution_percentage = 100
    r.image_settings.file_format = 'PNG'
    r.image_settings.color_depth = '16'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = a.samples
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.02
    sc.cycles.use_denoising = True
    try:
        sc.cycles.denoiser = 'OPENIMAGEDENOISE'
    except Exception:
        pass
    sc.cycles.max_bounces = 8
    sc.cycles.glossy_bounces = 5
    sc.cycles.volume_bounces = 2
    sc.cycles.volume_step_rate = 1.5
    sc.cycles.volume_max_steps = 256
    sc.cycles.sample_clamp_indirect = 8.0
    sc.view_settings.view_transform = 'AgX'
    for look in ('AgX - Medium High Contrast', 'Medium High Contrast', 'High Contrast'):
        try:
            sc.view_settings.look = look
            break
        except Exception:
            continue
    sc.view_settings.exposure = 0.0
    sc.render.film_transparent = False

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    if a.blend:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.blend))
    sc.render.filepath = os.path.abspath(a.out)
    bpy.ops.render.render(write_still=True)
    print('RENDER OK', a.out)


if __name__ == '__main__':
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
    main(argv)
