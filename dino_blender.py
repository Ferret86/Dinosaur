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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dino_geo as G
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
# Mesh-Helfer (die eigentliche Form steckt in dino_geo.py)
# --------------------------------------------------------------------------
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


def mat_skin(stage):
    """Schuppenhaut: Farbmasken kommen als Vertex-Attribute aus dino_geo, Schuppen als echte Displacement."""
    m = bpy.data.materials.new('Skin')
    nb = NB(m)
    out = nb.node('ShaderNodeOutputMaterial')
    bs = nb.node('ShaderNodeBsdfPrincipled')
    nb.nt.links.new(bs.outputs['BSDF'], out.inputs['Surface'])
    if stage == 1:
        nb.ins(bs, Base_Color=(0.55, 0.55, 0.55, 1), Roughness=0.7)
        return m
    if stage == 2:
        nb.ins(bs, Base_Color=lin('#9a8562'), Roughness=0.65)
        return m

    def attr(name):
        return nb.node('ShaderNodeAttribute', attribute_name=name).outputs['Fac']

    tc = nb.node('ShaderNodeTexCoord')
    P = tc.outputs['Object']
    nz0 = nb.noise(P, 5.0, 2.0, 0.5)
    off = nb.vmath('SUBTRACT', nz0.outputs['Color'], (0.5, 0.5, 0.5))
    off = nb.vmath('SCALE', off.outputs[0], s=0.03)
    pw = nb.vmath('ADD', P, off.outputs[0]).outputs[0]
    X = nb._sep(P).outputs['X']
    neck = nb.maprange(X, 0.9, -1.3, 0.0, 1.0)
    fine = attr('fine')

    def layer(scale):
        e = nb.voronoi(pw, scale, 'DISTANCE_TO_EDGE', 0.72).outputs['Distance']
        c = nb._sep(nb.voronoi(pw, scale, 'F1', 0.72).outputs['Color']).outputs['X']
        return e, c
    eF, cF = layer(60.0)
    eM1, cM1 = layer(27.0)
    eM2, cM2 = layer(41.0)
    szn = nb.maprange(nb.noise(P, 2.2, 2.0, 0.5).outputs['Fac'], 0.42, 0.60, 0.0, 1.0)
    eM = nb.lerp(szn, eM1, eM2); cM = nb.lerp(szn, cM1, cM2)
    eB, cB = layer(16.0)
    edge = nb.lerp(fine, nb.lerp(neck, eM, eB), eF)
    cell = nb.lerp(fine, nb.lerp(neck, cM, cB), cF)
    dome = nb._sep(nb.ramp(edge, [(0.0, (0, 0, 0, 1)), (0.05, (0.33, 0.33, 0.33, 1)), (0.14, (0.80, 0.80, 0.80, 1)),
                                  (0.30, (1, 1, 1, 1))], 'EASE').outputs['Color']).outputs['X']
    # Mikrostruktur: winzige Körnung/Poren auf jeder Schuppe
    pore = nb.voronoi(pw, 150.0, 'DISTANCE_TO_EDGE', 1.0).outputs['Distance']
    pore_h = nb.maprange(pore, 0.0, 0.20, 0.0, 1.0)
    # größere Höcker-Schuppen (Tuberkel) zwischen den kleinen
    tv = nb.voronoi(pw, 5.5, 'F1', 1.0)
    tpick = nb.maprange(nb._sep(tv.outputs['Color']).outputs['X'], 0.50, 0.56, 0.0, 1.0, smooth=False)
    tub = nb.math('MULTIPLY', nb.math('MULTIPLY', tpick, nb.maprange(tv.outputs['Distance'], 0.40, 0.04, 0.0, 1.0)),
                  nb.math('MULTIPLY', nb.lerp(neck, 0.35, 1.0), nb.math('SUBTRACT', 1.0, fine)))
    micro = nb.noise(P, 160.0, 3.0, 0.6).outputs['Fac']
    h = nb.math('MULTIPLY', dome, nb.math('ADD', 0.72, nb.math('MULTIPLY', cell, 0.5)))
    amp = nb.lerp(fine, nb.lerp(neck, 0.015, 0.026), 0.006)
    hw = nb.math('ADD', nb.math('MULTIPLY', h, amp), nb.math('MULTIPLY', tub, 0.030))
    hw = nb.math('ADD', hw, nb.math('MULTIPLY', micro, 0.0016))
    hw = nb.math('ADD', hw, nb.math('MULTIPLY', pore_h, 0.0016))
    # --- Lippenschuppen: zwei Reihen rechteckiger Schilde entlang des Maulspalts
    md, mu = attr('mouthd'), attr('mouthu')
    jn = nb.noise(P, 16.0, 2.0, 0.5)
    jc = nb._sep(jn.outputs['Color'])
    mu = nb.math('ADD', mu, nb.math('MULTIPLY', nb.math('SUBTRACT', jc.outputs['X'], 0.5), 0.07))
    md = nb.math('ADD', md, nb.math('MULTIPLY', nb.math('SUBTRACT', jc.outputs['Y'], 0.5), 0.030))

    def lab_row(d0, d1, pitch, shift):
        band = nb.math('MULTIPLY', nb.maprange(md, d0, d0 + 0.014, 0.0, 1.0), nb.maprange(md, d1, d1 - 0.014, 0.0, 1.0))
        f = nb.math('FRACT', nb.math('ADD', nb.math('DIVIDE', mu, pitch), shift))
        g = nb.math('MINIMUM', f, nb.math('SUBTRACT', 1.0, f))
        return nb.math('MULTIPLY', band, nb.maprange(g, 0.0, 0.30, 0.0, 1.0))
    lab = nb.math('MAXIMUM', lab_row(0.014, 0.075, 0.060, 0.0), lab_row(0.077, 0.125, 0.048, 0.37))
    labmask = nb.maprange(md, 0.150, 0.110, 0.0, 0.75)
    hw = nb.lerp(labmask, hw, nb.math('MULTIPLY', lab, 0.012))
    # --- feine konzentrische Fältchen ums Auge
    ed = attr('eyed')
    ringm = nb.math('MULTIPLY', nb.maprange(ed, 0.50, 0.24, 0.0, 1.0), nb.maprange(ed, 0.10, 0.15, 0.0, 1.0))
    rings = nb.math('MULTIPLY', nb.math('ADD', 0.5, nb.math('MULTIPLY', nb.math('SINE', nb.math('MULTIPLY',
                    nb.math('ADD', ed, nb.math('MULTIPLY', nb.noise(P, 9.0, 2.0, 0.5).outputs['Fac'], 0.05)), 120.0)), 0.5)), ringm)
    hw = nb.math('ADD', hw, nb.math('MULTIPLY', rings, 0.0055))
    # --- mittlere Frequenzen: unruhige, „lebendige" Haut statt glatter Flächen
    mid1 = nb.math('SUBTRACT', nb.noise(P, 3.5, 4.0, 0.6).outputs['Fac'], 0.5)
    mid2 = nb.math('SUBTRACT', nb.noise(P, 11.0, 3.0, 0.6).outputs['Fac'], 0.5)
    hw = nb.math('ADD', hw, nb.math('ADD', nb.math('MULTIPLY', mid1, 0.035), nb.math('MULTIPLY', mid2, 0.012)))

    # ---- Farbe -------------------------------------------------------------
    low = nb.noise(P, 1.6, 4.0, 0.6).outputs['Fac']
    base = nb.ramp(low, [(0.30, lin('#857560')), (0.50, lin('#9c8b6e')), (0.72, lin('#b0a182'))]).outputs['Color']
    n1 = nb.noise(P, 3.2, 4.0, 0.6).outputs['Fac']
    n2 = nb.noise(nb.vmath('ADD', P, (4.1, 2.3, 1.7)).outputs[0], 2.6, 4.0, 0.6).outputs['Fac']
    jit = nb.math('MULTIPLY', nb.math('SUBTRACT', cell, 0.5), 0.45)
    om = nb.math('ADD', nb.math('MULTIPLY', attr('orange'), nb.math('ADD', 0.45, nb.math('MULTIPLY', n2, 1.1))), jit)
    base = nb.mixc(nb.maprange(om, 0.30, 0.80, 0.0, 0.62), base, lin('#855f40'))
    dm = nb.math('ADD', nb.math('MULTIPLY', attr('dark'), nb.math('ADD', 0.35, nb.math('MULTIPLY', n1, 1.3))), jit)
    darkc = nb.mixc(n2, lin('#434140'), lin('#625e57'))
    base = nb.mixc(nb.maprange(dm, 0.28, 0.75, 0.0, 0.88), base, darkc)
    base = nb.mixc(nb.math('MULTIPLY', attr('belly'), 0.45), base, lin('#c4b490'))
    gray = nb.node('ShaderNodeCombineColor')
    var = nb.math('ADD', 0.80, nb.math('MULTIPLY', cell, 0.40))
    for ch in ('Red', 'Green', 'Blue'):
        nb.put(gray.inputs[ch], var)
    base = nb.mixc(1.0, base, gray.outputs[0], 'MULTIPLY')
    crev = nb.ramp(edge, [(0.0, (0.30, 0.28, 0.26, 1)), (0.075, (1, 1, 1, 1))]).outputs['Color']
    base = nb.mixc(1.0, base, crev, 'MULTIPLY')
    # abgewetzte, hellere Schuppenkuppen + Schmutz in den Fugen + Lippenschuppen-Fugen
    worn = nb.math('MULTIPLY', nb.math('MULTIPLY', dome, nb.noise(P, 14.0, 3.0, 0.6).outputs['Fac']), 0.30)
    base = nb.mixc(worn, base, lin('#c9bd9f'))
    labc = nb.lerp(labmask, 1.0, nb.math('ADD', 0.50, nb.math('MULTIPLY', lab, 0.42)))
    gl = nb.node('ShaderNodeCombineColor')
    for ch in ('Red', 'Green', 'Blue'):
        nb.put(gl.inputs[ch], labc)
    base = nb.mixc(1.0, base, gl.outputs[0], 'MULTIPLY')
    base = nb.mixc(nb.math('MULTIPLY', rings, 0.25), base, lin('#15120f'))
    base = nb.mixc(nb.math('MULTIPLY', attr('crease'), 0.55), base, lin('#1c1815'))
    spk = nb.noise(P, 70.0, 2.0, 0.6).outputs['Fac']
    base = nb.mixc(nb.maprange(spk, 0.62, 0.72, 0.0, 0.28), base, lin('#2e2a26'))        # feine Sprenkel
    base = nb.mixc(nb.math('MULTIPLY', nb.math('SUBTRACT', 1.0, pore_h), 0.30), base, lin('#3a332c'))
    lipn = nb.noise(P, 30.0, 2.0, 0.5).outputs['Fac']
    lipf = nb.math('MULTIPLY', attr('lip'), nb.math('ADD', 0.45, nb.math('MULTIPLY', lipn, 0.6)))
    base = nb.mixc(nb.maprange(lipf, 0.15, 0.6, 0.0, 0.80), base, lin('#8b5f58'))         # fleischiger Lippensaum
    base = nb.mixc(attr('mouth'), base, lin('#3a1a1c'))

    rough = 0.62
    if stage >= 4:
        dv = nb.voronoi(P, 34.0, 'F1', 1.0)
        pick = nb.maprange(nb._sep(dv.outputs['Color']).outputs['X'], 0.88, 0.92, 0.0, 1.0, smooth=False)
        drop = nb.math('MULTIPLY', pick, nb.maprange(dv.outputs['Distance'], 0.30, 0.0, 0.0, 1.0))
        hw = nb.math('ADD', hw, nb.math('MULTIPLY', drop, 0.006))
        mp = nb.node('ShaderNodeMapping')
        nb.put(mp.inputs['Scale'], (22.0, 22.0, 2.4)); nb.put(mp.inputs['Vector'], P)
        wet = nb.maprange(nb.noise(mp.outputs[0], 1.0, 3.0, 0.5).outputs['Fac'], 0.45, 0.62, 0.0, 1.0)
        r_top = nb.lerp(nb.maprange(edge, 0.02, 0.16, 0.0, 1.0), 0.80, 0.46)
        rough = nb.math('MULTIPLY', r_top, nb.lerp(wet, 1.0, 0.5))
        rough = nb.math('MULTIPLY', rough, nb.lerp(drop, 1.0, 0.1))
        rough = nb.math('MULTIPLY', rough, nb.lerp(attr('lip'), 1.0, 0.45))             # feuchte Lippen
        nb.ins(bs, Subsurface_Weight=0.06, Subsurface_Scale=0.05, Specular_IOR_Level=0.5,
               Coat_Weight=0.06, Coat_Roughness=0.12)
        bs.inputs['Subsurface Radius'].default_value = (1.0, 0.45, 0.25)
    nb.ins(bs, Base_Color=base, Roughness=rough)
    dn = nb.node('ShaderNodeDisplacement')
    nb.put(dn.inputs['Height'], hw)
    dn.inputs['Midlevel'].default_value = 0.0
    dn.inputs['Scale'].default_value = 1.0
    nb.nt.links.new(dn.outputs[0], out.inputs['Displacement'])
    try:
        m.displacement_method = 'BOTH'
    except Exception:
        m.cycles.displacement_method = 'BOTH'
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
    base = nb.ramp(at.outputs['Fac'], [(0.0, lin('#2a2622')), (0.30, lin('#5e5446')), (0.75, lin('#a3957a')),
                                       (1.0, lin('#cfc4a8'))]).outputs['Color']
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
    dn = nb.node('ShaderNodeDisplacement')
    nb.put(dn.inputs['Height'], nb.math('MULTIPLY', nb.math('SUBTRACT', rid, 0.5), nb.lerp(at.outputs['Fac'], 0.030, 0.004)))
    dn.inputs['Midlevel'].default_value = 0.0
    nb.nt.links.new(dn.outputs[0], out.inputs['Displacement'])
    try:
        m.displacement_method = 'BOTH'
    except Exception:
        pass
    nb.ins(bs, Base_Color=base, Roughness=0.62 if stage < 4 else 0.5)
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
    iris = nb.ramp(rr, [(0.0, lin('#2f9a62')), (0.22, lin('#177a4a')), (0.50, lin('#0a5a34')),
                        (0.80, lin('#04301c')), (0.97, lin('#010805'))]).outputs['Color']
    radial = nb.vmath('NORMALIZE', nb.vmath('MULTIPLY', tc.outputs['Object'], (1.0, 0.0, 1.0)).outputs[0]).outputs[0]
    fib = nb.noise(radial, 11.0, 4.0, 0.7).outputs['Fac']                       # radiale Iris-Fasern
    fibc = nb.math('ADD', 0.25, nb.math('MULTIPLY', fib, 1.5))
    g = nb.node('ShaderNodeCombineColor')
    for ch in ('Red', 'Green', 'Blue'):
        nb.put(g.inputs[ch], fibc)
    iris = nb.mixc(1.0, iris, g.outputs[0], 'MULTIPLY')
    in_iris = nb.maprange(w, 0.60, 0.66, 0.0, 1.0)
    sclera = lin('#0b0d09')
    col = nb.mixc(in_iris, sclera, iris)
    pe_ = nb.math('SQRT', nb.math('ADD', nb.math('DIVIDE', nb.math('MULTIPLY', u, u), 0.060),
                                  nb.math('DIVIDE', nb.math('MULTIPLY', v, v), 0.150)))
    pupil = nb.math('MULTIPLY', nb.maprange(pe_, 1.06, 0.88, 0.0, 1.0), nb.maprange(w, 0.45, 0.55, 0.0, 1.0))  # ovale Pupille
    col = nb.mixc(pupil, col, (0, 0, 0, 1))
    nb.ins(bs, Base_Color=col, Roughness=0.12 if stage >= 4 else 0.4)
    emit_amt = nb.math('MULTIPLY', in_iris, nb.math('SUBTRACT', 1.0, pupil))
    nb.put(bs.inputs['Emission Color'], iris)
    nb.put(bs.inputs['Emission Strength'], nb.math('MULTIPLY', emit_amt, 0.07))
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


def build_rain(count, seed, lamp_pos, strength, cam_loc=(-0.38, -19.3, 0.93), cam_target=(0.82, 0.0, 0.43)):
    """Regen im Sichtkegel der Kamera: Streifenlänge/-breite skalieren mit der Tiefe,
    wenige weiche im Vordergrund, viele feine weiter hinten."""
    rng = np.random.default_rng(seed)
    verts, faces, rnd = [], [], []
    slant = Vector((0.14, 0.0, -1.0)).normalized()
    cl = Vector(cam_loc)
    fwd = (Vector(cam_target) - cl).normalized()
    rgt = fwd.cross(Vector((0, 0, 1))).normalized()
    upv = rgt.cross(fwd).normalized()
    tanx, tany = 0.158 * 1.25, 0.089 * 1.4   # Halb-FOV (120mm) + Rand
    for i in range(count):
        u = rng.uniform()
        if u < 0.02:
            t = rng.uniform(5.0, 11.0)           # Vordergrund (selten, unscharf)
        elif u < 0.20:
            t = rng.uniform(11.0, 18.6)
        else:
            t = rng.uniform(20.2, 48.0)          # hinten, viele feine
        c = cl + fwd * t + rgt * (rng.uniform(-1, 1) * tanx * t) + upv * (rng.uniform(-1, 1) * tany * t)
        L = t * rng.uniform(0.010, 0.018)
        r = 0.0023 * (t / 19.0) * rng.uniform(0.8, 1.3)
        if t < 11.0:
            r *= 0.7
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
        rr = rng.uniform(0.3, 1.0) * (0.45 if t < 11.0 else 1.0)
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
    near_lamp = nb.maprange(d, 16.0, 3.0, 0.0, 1.0)
    glow = nb.math('ADD', 0.45, nb.math('MULTIPLY', near_lamp, 2.6))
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
    ap.add_argument('--fog', type=float, default=0.0028)
    ap.add_argument('--rain', type=int, default=1500)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--blend', default='')
    ap.add_argument('--subdiv', type=int, default=2)
    ap.add_argument('--border', type=float, nargs=4, default=None, help='Ausschnitt x0 y0 x1 y1 (0..1, y von unten)')
    a = ap.parse_args(argv)
    stage = a.stage

    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene

    # ---- Materialien
    skin = mat_skin(stage)
    horn = mat_horn(stage)
    eyem = mat_eye(stage)
    lipm = mat_simple('Lip', lin('#3a1517') if stage >= 2 else (0.55, 0.55, 0.55, 1), 0.4)
    nosem = mat_simple('Nostril', lin('#070505') if stage >= 2 else (0.55, 0.55, 0.55, 1), 0.5)

    # ---- Körper (Silhouette + Skulptur aus dino_geo, an der Referenz vermessen)
    V, F, A, info = G.build_body()
    S = G.Surface(info)
    body = new_object('Body', V, F, skin, subsurf=(0, a.subdiv if stage >= 3 else 1), attr=A)

    # ---- Hörner, Brauen-Höcker, Rückendornen, Hals-Höcker
    HV, HF, HT = G.build_horns(S)
    horns = new_object('Horns', HV, HF, horn, subsurf=(1, 3), attr={'tpos': HT})

    # ---- Augen
    pe = None
    for sg in (-1, 1):
        pp, nn = S.side(G.EYE[0], G.EYE[1], sg)
        pp, nn = Vector(pp), Vector(nn)
        if sg < 0:
            pe = pp
        dirv = (nn + Vector((0.10, 0, 0.0))).normalized()
        eye = bpy.data.objects.new('Eye%d' % sg, bpy.data.meshes.new('EyeM%d' % sg))
        bm = bmesh.new(); bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=32, radius=0.150)
        bm.to_mesh(eye.data); bm.free()
        for p_ in eye.data.polygons:
            p_.use_smooth = True
        eye.data.materials.append(eyem)
        sc.collection.objects.link(eye)
        eye.location = pp - nn * 0.085
        eye.rotation_euler = dirv.to_track_quat('-Y', 'Z').to_euler()

    # ---- Maulspalt (dunkle Linie in der modellierten Rille) + Nasenlöcher
    md = G.mouth_curve()
    for sg in (-1, 1):
        path = []
        for (mx, mz) in md:
            p, n = S.side(float(mx), float(mz), sg)
            path.append(Vector(p) + Vector(n) * 0.004)
        rad = [0.008 * (0.5 + 0.5 * math.sin(math.pi * i / (len(path) - 1)) ** 0.4) for i in range(len(path))]
        v, f = tube_mesh(path, rad, 6)
        new_object('Mouth%d' % sg, v, f, lipm, subsurf=(0, 1))
        p, n = S.side(G.NOSTRIL[0], G.NOSTRIL[1], sg)
        p, n = Vector(p), Vector(n)
        bm = bmesh.new(); bmesh.ops.create_uvsphere(bm, u_segments=20, v_segments=12, radius=0.05)
        me = bpy.data.meshes.new('Nos'); bm.to_mesh(me); bm.free()
        ob = bpy.data.objects.new('Nostril%d' % sg, me)
        sc.collection.objects.link(ob)
        ob.location = p - n * 0.012
        ob.scale = (0.75, 0.35, 1.25)
        ob.rotation_euler = n.to_track_quat('Y', 'Z').to_euler()
        ob.data.materials.append(nosem)

    # ---- Welt, Licht, Nebel
    setup_world(stage, a.fog)
    lamp = (-5.2, -3.6, 6.2)
    if stage < 5:
        add_light('AREA', (-4, -9, 7), 900, (1, 1, 1), 5.0, target=(0, 0, 0.5), name='Key')
        add_light('AREA', (7, -8, 3), 350, (0.9, 0.95, 1.0), 5.0, target=(0, 0, 0.5), name='Fill')
        add_light('AREA', (3, 6, 6), 500, (1, 1, 1), 4.0, target=(0, 0, 0.5), name='Rim')
    else:
        add_light('POINT', lamp, 5200, (1.0, 0.58, 0.24), 0.25, name='StreetLamp')
        add_light('AREA', (7.5, -1.0, 2.4), 1100, (0.28, 0.48, 1.0), 2.0, target=(1.2, 0, 0.8), name='BlueWindow')
        add_light('AREA', (3.5, 5.5, 4.5), 1500, (0.30, 0.50, 1.0), 2.5, target=(0.5, 0, 0.8), name='BlueRim')
        add_light('AREA', (3.0, -9.0, 1.6), 260, (1.0, 0.82, 0.62), 3.0, target=(1.3, 0, 0.8), name='FaceFill')
        add_light('AREA', (-7.5, 3.0, 2.0), 120, (0.35, 0.5, 0.9), 4.0, target=(0, 0, 0.4), name='Fill')

    # Augen: grosse Flaechenlichter spiegeln sich sonst als Rechteck in der
    # Pupille -> per Light Linking durch kleine runde Glanzlichter ersetzen.
    eyes = [o for o in sc.objects if o.name.startswith('Eye')]
    for nm in (('Key', 'Fill') if stage < 5 else ('FaceFill',)):
        big = sc.objects.get(nm)
        if big is None or not eyes:
            continue
        exc = bpy.data.collections.new('NoEye_' + nm)
        inc = bpy.data.collections.new('OnlyEye_' + nm)
        for e in eyes:
            exc.objects.link(e); inc.objects.link(e)
        for co_ in exc.collection_objects:
            co_.light_linking.link_state = 'EXCLUDE'
        big.light_linking.receiver_collection = exc
        ld = bpy.data.lights.new(nm + 'Eye', 'AREA')
        ld.shape = 'DISK'; ld.size = 0.9
        ld.energy = big.data.energy; ld.color = big.data.color
        sm = bpy.data.objects.new(nm + 'Eye', ld)
        sc.collection.objects.link(sm)
        sm.location = big.location; sm.rotation_euler = big.rotation_euler
        sm.light_linking.receiver_collection = inc

    if stage >= 7 and a.rain > 0:
        build_rain(a.rain, a.seed, lamp, 0.8)

    # ---- Kamera
    cam = bpy.data.cameras.new('Cam')
    cam.lens = 120
    cam.sensor_width = 36
    cam.dof.use_dof = stage >= 5
    cam.dof.focus_distance = 29.0
    cam.dof.aperture_fstop = 2.8
    co = bpy.data.objects.new('Cam', cam)
    sc.collection.objects.link(co)
    target = Vector((0.82, 0.0, 0.43))
    co.location = target + Vector((-1.2, -19.3, 0.5))
    co.rotation_euler = (target - co.location).to_track_quat('-Z', 'Y').to_euler()
    sc.camera = co
    cam.dof.focus_distance = (Vector(pe) - co.location).length

    # ---- Render
    r = sc.render
    r.engine = 'CYCLES'
    r.resolution_x = a.res
    r.resolution_y = int(a.res * 9 / 16)
    r.resolution_percentage = 100
    if a.border:
        r.use_border = True; r.use_crop_to_border = True
        r.border_min_x, r.border_min_y, r.border_max_x, r.border_max_y = a.border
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
