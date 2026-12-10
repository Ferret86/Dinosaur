#!/usr/bin/env python3
"""
Dinosaurier als vollständiger 3D-Charakter (bpy): Ganzkörper-Netz, Skelett mit
Skinning, Idle- und Lauf-Animation, Studio-Render, gebackene Texturen und GLB-Export.

  python dino_character.py --render side --out renders/char_side.png
  python dino_character.py --blend dino_character.blend
  python dino_character.py --glb dino_character.glb --tex 4096
"""
import sys, os, math, argparse
import numpy as np
import bpy, bmesh
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dino_geo as G
import dino_char_geo as C
import dino_blender as B
from mathutils import Vector, Matrix, Quaternion

lin = B.lin


# --------------------------------------------------------------------------
# Netz-Helfer
# --------------------------------------------------------------------------
def make_mesh(name, V, F, mats, attrs=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in V], [], [tuple(f) for f in F])
    me.update()
    bm = bmesh.new(); bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me); bm.free()
    me.polygons.foreach_set('use_smooth', [True] * len(me.polygons))
    for nm, arr in (attrs or {}).items():
        a = me.attributes.new(nm, 'FLOAT', 'POINT')
        a.data.foreach_set('value', np.asarray(arr, dtype=np.float32))
    rest = me.attributes.new('rest', 'FLOAT_VECTOR', 'POINT')
    co = np.zeros(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get('co', co)
    rest.data.foreach_set('vector', co)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    for m in mats:
        me.materials.append(m)
    return ob


def set_weights(ob, W):
    """W: dict name -> array(nverts)  oder  Liste von dicts je Vertex."""
    if isinstance(W, dict):
        for nm, w in W.items():
            idx = np.nonzero(np.asarray(w) > 1e-4)[0]
            if len(idx) == 0:
                continue
            vg = ob.vertex_groups.new(name=nm)
            for i in idx:
                vg.add([int(i)], float(w[i]), 'REPLACE')
    else:
        groups = {}
        for i, d in enumerate(W):
            for nm, w in d.items():
                if w > 1e-4:
                    if nm not in groups:
                        groups[nm] = ob.vertex_groups.new(name=nm)
                    groups[nm].add([i], w, 'REPLACE')


def use_rest_coords(mat):
    """Objekt-Koordinaten durch das Attribut 'rest' ersetzen, damit die prozedurale
    Haut bei der Verformung durch das Skelett nicht „schwimmt"."""
    nt = mat.node_tree
    at = None
    for l in list(nt.links):
        if l.from_node.type == 'TEX_COORD' and l.from_socket.name == 'Object':
            if at is None:
                at = nt.nodes.new('ShaderNodeAttribute'); at.attribute_name = 'rest'
            to = l.to_socket
            nt.links.remove(l)
            nt.links.new(at.outputs['Vector'], to)


# --------------------------------------------------------------------------
# Aufbau
# --------------------------------------------------------------------------
def build(subdiv=1):
    sc = bpy.context.scene
    skin, horn, eyem = B.mat_skin(4), B.mat_horn(4), B.mat_eye(4)
    lipm = B.mat_simple('Lip', lin('#3a1517'), 0.4)
    nosem = B.mat_simple('Nostril', lin('#070505'), 0.5)
    for m in (skin, horn):
        use_rest_coords(m)

    V, F, A, info, S, P = C.build_all()
    N, M = info['grid'].shape[:2]

    # ---- Rumpf
    body = make_mesh('Body', V, F, [skin], A)
    me = body.data
    xs = info['xs']
    du = np.abs(np.diff(xs)) ** 0.45
    ucum = np.concatenate([[0], np.cumsum(du)]); ucum /= ucum[-1]
    nl = len(me.loops)
    vi = np.zeros(nl, dtype=np.int32); me.loops.foreach_get('vertex_index', vi)
    ls = np.zeros(len(me.polygons), dtype=np.int32); me.polygons.foreach_get('loop_start', ls)
    lt = np.zeros(len(me.polygons), dtype=np.int32); me.polygons.foreach_get('loop_total', lt)
    grid = vi < N * M
    ii = np.where(grid, vi // M, np.where(vi == N * M, 0, N - 1))
    jj = np.where(grid, vi % M, 0).astype(float)
    pid = np.repeat(np.arange(len(ls)), lt)
    jmax = np.zeros(len(ls)); np.maximum.at(jmax, pid, jj)
    jmean = np.zeros(len(ls)); np.add.at(jmean, pid, jj * grid); jmean /= np.maximum(np.bincount(pid, weights=grid.astype(float)), 1)
    jj = np.where(grid, jj, jmean[pid])
    jj = np.where((jmax[pid] > M * 0.75) & (jj < M * 0.25), jj + M, jj)
    uv = np.stack([0.002 + 0.996 * ucum[ii], 0.002 + 0.996 * jj / M], axis=1).astype(np.float32)
    uvl = me.uv_layers.new(name='UVMap')
    uvl.data.foreach_set('uv', uv.reshape(-1))
    Xv = np.array([v[0] for v in V])
    set_weights(body, C.spine_weights(Xv))

    # ---- Gliedmaßen, Krallen, Hörner, Dornen
    parts = make_mesh('Parts', P.V, P.F, [skin, horn], P.attr)
    me = parts.data
    me.polygons.foreach_set('material_index', P.FM)
    uvl = me.uv_layers.new(name='UVMap')
    for poly in me.polygons:
        src = dict(zip(P.F[poly.index], P.FUV[poly.index]))
        for li in poly.loop_indices:
            uvl.data[li].uv = src[me.loops[li].vertex_index]
    set_weights(parts, P.W)

    # ---- Skelett
    J = C.joints()
    ad = bpy.data.armatures.new('DinoRig')
    arm = bpy.data.objects.new('DinoRig', ad)
    sc.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode='EDIT')
    for nm, (h, t, par) in J.items():
        eb = ad.edit_bones.new(nm)
        eb.head, eb.tail = Vector(h), Vector(t)
    for nm, (h, t, par) in J.items():
        if par:
            eb = ad.edit_bones[nm]; eb.parent = ad.edit_bones[par]
            eb.use_connect = (eb.head - eb.parent.tail).length < 1e-4
    bpy.ops.object.mode_set(mode='OBJECT')
    ad.display_type = 'STICK'

    def skin_to(ob, sub):
        ob.parent = arm
        md = ob.modifiers.new('Armature', 'ARMATURE'); md.object = arm
        if sub and sub[1] > 0:
            m = ob.modifiers.new('Sub', 'SUBSURF'); m.levels, m.render_levels = sub
    skin_to(body, (0, subdiv))
    skin_to(parts, (0, subdiv + 1))

    # ---- Maulspalt (am Kopf gewichtet), Augen und Nasenlöcher (am Kopfknochen)
    md_ = G.mouth_curve()
    for sg in (-1, 1):
        path = []
        for (mx, mz) in md_:
            p, n = S.side(float(mx), float(mz), sg)
            path.append(Vector(p) + Vector(n) * 0.004)
        rad = [0.010 * (0.5 + 0.5 * math.sin(math.pi * i / (len(path) - 1)) ** 0.4) for i in range(len(path))]
        v, f = B.tube_mesh(path, rad, 6)
        mo = make_mesh('Mouth%s' % ('L' if sg > 0 else 'R'), v, f, [lipm])
        set_weights(mo, {'head': np.ones(len(v))})
        skin_to(mo, None)
    bpy.context.view_layer.update()
    eyes = []
    for sg in (-1, 1):
        sd = 'L' if sg > 0 else 'R'
        pp, nn = S.side(G.EYE[0], G.EYE[1], sg)
        pp, nn = Vector(pp), Vector(nn)
        dirv = (nn + Vector((0.10, 0, 0.0))).normalized()
        bm = bmesh.new(); bm.loops.layers.uv.new("UVMap")
        bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=32, radius=0.150, calc_uvs=True)
        me = bpy.data.meshes.new('Eye' + sd); bm.to_mesh(me); bm.free()
        me.polygons.foreach_set('use_smooth', [True] * len(me.polygons))
        eye = bpy.data.objects.new('Eye' + sd, me); sc.collection.objects.link(eye)
        me.materials.append(eyem)
        eye.location = pp - nn * 0.085
        eye.rotation_euler = dirv.to_track_quat('-Y', 'Z').to_euler()
        eyes.append(eye)
        p, n = S.side(G.NOSTRIL[0], G.NOSTRIL[1], sg)
        p, n = Vector(p), Vector(n)
        bm = bmesh.new(); bmesh.ops.create_uvsphere(bm, u_segments=20, v_segments=12, radius=0.05)
        me = bpy.data.meshes.new('Nostril' + sd); bm.to_mesh(me); bm.free()
        no = bpy.data.objects.new('Nostril' + sd, me); sc.collection.objects.link(no)
        no.location = p - n * 0.012
        no.scale = (0.75, 0.35, 1.25)
        no.rotation_euler = n.to_track_quat('Y', 'Z').to_euler()
        me.materials.append(nosem)
        eyes.append(no)
    bpy.context.view_layer.update()
    for ob in eyes:
        mw = ob.matrix_world.copy()
        ob.parent = arm; ob.parent_type = 'BONE'; ob.parent_bone = 'head'
        bpy.context.view_layer.update()
        ob.matrix_world = mw
    bpy.context.view_layer.update()
    return dict(arm=arm, body=body, parts=parts, eyes=[e for e in eyes if e.name.startswith('Eye')],
                mats=dict(skin=skin, horn=horn, eye=eyem))


# --------------------------------------------------------------------------
# Animation
# --------------------------------------------------------------------------
def animate(arm):
    ad = arm.animation_data_create()
    pbs = arm.pose.bones
    for pb in pbs:
        pb.rotation_mode = 'QUATERNION'

    def rot(name, axis, deg):
        """Drehung um eine Welt-Achse (Ruhe-Orientierung) -> lokale Quaternion."""
        R = arm.data.bones[name].matrix_local.to_quaternion()
        q = Quaternion(axis, math.radians(deg))
        return R.inverted() @ q @ R

    def key(f, pose, loc=None):
        for pb in pbs:
            pb.rotation_quaternion = Quaternion()
        for nm, q in pose.items():
            pbs[nm].rotation_quaternion = q
        for pb in pbs:
            pb.keyframe_insert('rotation_quaternion', frame=f)
        if loc is not None:
            pbs['root'].location = loc
            pbs['root'].keyframe_insert('location', frame=f)

    def mul(*qs):
        q = Quaternion()
        for x in qs:
            q = q @ x
        return q

    Y, Z, X = (0, 1, 0), (0, 0, 1), (1, 0, 0)
    actions = []

    # ---- Idle: Atmen, Schwanz pendelt, Kopf sieht sich um (96 Bilder, Schleife)
    act = bpy.data.actions.new('Idle'); ad.action = act
    for f in range(1, 98, 6):
        ph = 2 * math.pi * (f - 1) / 96
        pose = {}
        for k in range(1, 7):
            pose['tail%d' % k] = mul(rot('tail%d' % k, Z, (2.0 + 1.3 * k) * math.sin(ph - 0.55 * k)),
                                     rot('tail%d' % k, Y, 0.8 * math.sin(2 * ph - 0.4 * k)))
        pose['spine2'] = rot('spine2', Y, 0.7 * math.sin(2 * ph))
        pose['chest'] = mul(rot('chest', Z, 3.0 * math.sin(ph + 0.4)), rot('chest', Y, 1.5 * math.sin(2 * ph + 0.5)))
        pose['neck1'] = rot('neck1', Z, 3.5 * math.sin(ph + 0.8))
        pose['neck2'] = rot('neck2', Z, 3.5 * math.sin(ph + 1.1))
        pose['head'] = mul(rot('head', Z, 5.0 * math.sin(ph + 1.5)), rot('head', X, 3.0 * math.sin(ph + 0.3)))
        for sd in 'LR':
            pose['forearm.' + sd] = rot('forearm.' + sd, Y, 5.0 * math.sin(2 * ph + (0 if sd == 'L' else 1.2)))
        key(f, pose, (0, 0.05 * math.sin(2 * ph), 0))
    actions.append(act)

    # ---- Walk: Gehzyklus auf der Stelle (48 Bilder, Schleife)
    act = bpy.data.actions.new('Walk'); ad.action = act
    for f in range(1, 50, 3):
        ph = 2 * math.pi * (f - 1) / 48
        pose = {}
        for sd, off in (('L', 0.0), ('R', math.pi)):
            p = ph + off
            swing = max(0.0, math.cos(p))                   # Bein schwingt nach vorn
            pose['thigh.' + sd] = rot('thigh.' + sd, Y, -24.0 * math.sin(p) - 6.0 * swing)
            pose['shin.' + sd] = rot('shin.' + sd, Y, 34.0 * swing + 6.0 * math.sin(p))
            pose['foot.' + sd] = rot('foot.' + sd, Y, -20.0 * swing + 10.0 * max(0.0, -math.sin(p - 0.6)))
            pose['toes.' + sd] = rot('toes.' + sd, Y, 28.0 * swing - 12.0 * max(0.0, -math.sin(p - 0.9)))
            pose['upperarm.' + sd] = rot('upperarm.' + sd, Y, 7.0 * math.sin(p + math.pi))
        for k in range(1, 7):
            pose['tail%d' % k] = rot('tail%d' % k, Z, (1.5 + 1.6 * k) * math.sin(ph - 0.5 * k + math.pi))
        pose['spine1'] = rot('spine1', Z, 3.0 * math.sin(ph))
        pose['spine2'] = rot('spine2', Z, 2.0 * math.sin(ph + 0.3))
        pose['neck1'] = mul(rot('neck1', Z, -2.5 * math.sin(ph + 0.3)), rot('neck1', Y, 2.0 * math.sin(2 * ph)))
        pose['neck2'] = rot('neck2', Z, -2.0 * math.sin(ph + 0.6))
        pose['head'] = mul(rot('head', Z, -2.5 * math.sin(ph + 0.9)), rot('head', Y, -2.0 * math.sin(2 * ph)))
        key(f, pose, (0, 0.16 * math.cos(2 * ph) - 0.10, 0))
    actions.append(act)

    ad.action = None
    for pb in pbs:
        pb.rotation_quaternion = Quaternion(); pb.location = (0, 0, 0)
    for act in actions:
        act.use_fake_user = True
        tr = ad.nla_tracks.new(); tr.name = act.name
        st = tr.strips.new(act.name, 1, act)
        tr.mute = True
    return {a.name: a for a in actions}


def set_action(arm, actions, name, frame):
    ad = arm.animation_data
    for tr in ad.nla_tracks:
        tr.mute = True
    ad.action = actions[name] if name else None
    try:
        if name and ad.action.slots:
            ad.action_slot = ad.action.slots[0]
    except Exception:
        pass
    bpy.context.scene.frame_set(frame)


# --------------------------------------------------------------------------
# Studio-Szene
# --------------------------------------------------------------------------
VIEWS = {
    'side':   dict(loc=(-10.5, -68.0, -3.0), target=(-10.5, 0, -5.4), lens=75),
    'front':  dict(loc=(30.0, -44.0, 0.0), target=(-8.0, 0, -5.2), lens=70),
    'back':   dict(loc=(-50.0, -38.0, 3.0), target=(-11.5, 0, -5.4), lens=70),
    'head':   dict(loc=(13.0, -17.0, 1.5), target=(0.6, 0, -0.2), lens=85),
    'top':    dict(loc=(-9.0, -16.0, 55.0), target=(-9.0, 0, -4.0), lens=75),
}


def studio(view, res, samples):
    sc = bpy.context.scene
    w = bpy.data.worlds.new('W'); sc.world = w; w.use_nodes = True
    bg = w.node_tree.nodes['Background']
    bg.inputs[0].default_value = (0.16, 0.17, 0.19, 1); bg.inputs[1].default_value = 0.55
    fm = B.mat_simple('Floor', (0.10, 0.105, 0.11, 1), 0.9)
    bm = bmesh.new(); bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=400)
    me = bpy.data.meshes.new('Floor'); bm.to_mesh(me); bm.free()
    fl = bpy.data.objects.new('Floor', me); sc.collection.objects.link(fl)
    fl.location = (0, 0, C.GROUND - 0.02); me.materials.append(fm)
    v = VIEWS[view]
    tgt = Vector(v['target']); loc = Vector(v['loc'])
    side = (loc - tgt).normalized()
    right = side.cross(Vector((0, 0, 1))).normalized()
    key = tgt + side * 30 + right * 28 + Vector((0, 0, 34))
    B.add_light('AREA', key, 20000, (1.0, 0.97, 0.92), 14.0, target=tgt, name='Key')
    B.add_light('AREA', tgt + side * 30 - right * 34 + Vector((0, 0, 8)), 5000, (0.80, 0.88, 1.0), 20.0, target=tgt, name='Fill')
    B.add_light('AREA', tgt - side * 34 + right * 6 + Vector((0, 0, 26)), 2500, (0.85, 0.92, 1.0), 12.0, target=tgt, name='Rim')
    cam = bpy.data.cameras.new('Cam'); cam.lens = v['lens']; cam.sensor_width = 36
    co = bpy.data.objects.new('Cam', cam); sc.collection.objects.link(co)
    co.location = loc
    co.rotation_euler = (tgt - loc).to_track_quat('-Z', 'Y').to_euler()
    sc.camera = co
    r = sc.render
    r.engine = 'CYCLES'
    r.resolution_x = res; r.resolution_y = int(res * 9 / 16); r.resolution_percentage = 100
    r.image_settings.file_format = 'PNG'
    sc.cycles.device = 'CPU'; sc.cycles.samples = samples
    sc.cycles.use_adaptive_sampling = True; sc.cycles.adaptive_threshold = 0.03
    sc.cycles.use_denoising = True
    try:
        sc.cycles.denoiser = 'OPENIMAGEDENOISE'
    except Exception:
        pass
    sc.cycles.max_bounces = 6
    sc.view_settings.view_transform = 'AgX'
    for look in ('AgX - Medium High Contrast', 'Medium High Contrast'):
        try:
            sc.view_settings.look = look; break
        except Exception:
            continue


# --------------------------------------------------------------------------
# Backen + GLB
# --------------------------------------------------------------------------
def bake_and_export(D, path, tex, eye_tex=512):
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = 4
    sc.cycles.use_denoising = False
    sc.render.bake.margin = 8
    sc.render.bake.use_selected_to_active = False
    arm = D['arm']
    for m in D['mats'].values():
        try:
            m.displacement_method = 'BUMP'
        except Exception:
            pass
    tdir = os.path.join(os.path.dirname(os.path.abspath(path)), 'textures')
    os.makedirs(tdir, exist_ok=True)
    jobs = [(D['body'], 'body', tex, ('color', 'normal', 'rough')),
            (D['parts'], 'parts', tex // 2, ('color', 'normal', 'rough'))] + \
           [(e, 'eye', eye_tex, ('color',)) for e in D['eyes'][:1]]
    baked = {}
    for ob, tag, size, passes in jobs:
        for md in ob.modifiers:
            if md.type == 'SUBSURF':
                md.show_render = False; md.show_viewport = False
        bpy.ops.object.select_all(action='DESELECT')
        ob.select_set(True); bpy.context.view_layer.objects.active = ob
        baked[tag] = {}
        for ps in passes:
            img = bpy.data.images.new('%s_%s' % (tag, ps), size, size, alpha=False,
                                      float_buffer=False, is_data=(ps != 'color'))
            if ps != 'color':
                img.colorspace_settings.name = 'Non-Color'
            nodes = []
            for m in ob.data.materials:
                nd = m.node_tree.nodes.new('ShaderNodeTexImage'); nd.image = img
                for n2 in m.node_tree.nodes:
                    n2.select = False
                nd.select = True; m.node_tree.nodes.active = nd
                nodes.append((m, nd))
            if ps == 'color':
                bpy.ops.object.bake(type='DIFFUSE', pass_filter={'COLOR'})
            elif ps == 'normal':
                bpy.ops.object.bake(type='NORMAL')
            else:
                bpy.ops.object.bake(type='ROUGHNESS')
            for m, nd in nodes:
                m.node_tree.nodes.remove(nd)
            img.filepath_raw = os.path.join(tdir, 'dino_%s_%s.png' % (tag, ps))
            img.file_format = 'PNG'; img.save()
            baked[tag][ps] = img
            print('BAKED', tag, ps, size, flush=True)

    def baked_mat(tag):
        m = bpy.data.materials.new('Dino_' + tag)
        m.use_nodes = True
        nt = m.node_tree
        bs = nt.nodes['Principled BSDF']
        t = nt.nodes.new('ShaderNodeTexImage'); t.image = baked[tag]['color']
        nt.links.new(t.outputs['Color'], bs.inputs['Base Color'])
        if 'rough' in baked[tag]:
            t = nt.nodes.new('ShaderNodeTexImage'); t.image = baked[tag]['rough']
            sp = nt.nodes.new('ShaderNodeSeparateColor')
            nt.links.new(t.outputs['Color'], sp.inputs[0])
            nt.links.new(sp.outputs['Green'], bs.inputs['Roughness'])
        else:
            bs.inputs['Roughness'].default_value = 0.12
        if 'normal' in baked[tag]:
            t = nt.nodes.new('ShaderNodeTexImage'); t.image = baked[tag]['normal']
            nm = nt.nodes.new('ShaderNodeNormalMap')
            nt.links.new(t.outputs['Color'], nm.inputs['Color'])
            nt.links.new(nm.outputs['Normal'], bs.inputs['Normal'])
        return m
    for ob, tag in ((D['body'], 'body'), (D['parts'], 'parts')):
        bm_ = baked_mat(tag)
        for i in range(len(ob.data.materials)):
            ob.data.materials[i] = bm_
    em = baked_mat('eye')
    for e in D['eyes']:
        e.data.materials[0] = em
    # Roughness-Textur braucht G-Kanal: Graustufenbild ist in allen Kanälen gleich -> passt.
    for ob in list(sc.objects):
        if ob.type in ('LIGHT', 'CAMERA') or ob.name == 'Floor':
            bpy.data.objects.remove(ob, do_unlink=True)
    for ob in sc.objects:
        for md in list(ob.modifiers):
            if md.type == 'SUBSURF':
                ob.modifiers.remove(md)
    s = 0.22                                    # ~6,2 m Gesamtlänge, Füße auf Z = 0
    arm.scale = (s, s, s); arm.location = (-C.HIPX * s, 0, -C.GROUND * s)
    for tr in arm.animation_data.nla_tracks:
        tr.mute = False
    bpy.context.view_layer.update()
    bpy.ops.export_scene.gltf(filepath=os.path.abspath(path), export_format='GLB', export_yup=True,
                              export_animations=True, export_animation_mode='NLA_TRACKS', export_skins=True,
                              export_image_format='JPEG', export_jpeg_quality=90, export_apply=False,
                              export_tangents=False, export_force_sampling=True)
    print('GLB OK', path, os.path.getsize(path) // 1024, 'kB')


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument('--render', default='', choices=[''] + list(VIEWS))
    ap.add_argument('--out', default='renders/char.png')
    ap.add_argument('--res', type=int, default=1600)
    ap.add_argument('--samples', type=int, default=48)
    ap.add_argument('--subdiv', type=int, default=1)
    ap.add_argument('--action', default='')
    ap.add_argument('--frame', type=int, default=1)
    ap.add_argument('--blend', default='')
    ap.add_argument('--glb', default='')
    ap.add_argument('--tex', type=int, default=4096)
    a = ap.parse_args(argv)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    D = build(a.subdiv)
    actions = animate(D['arm'])
    if a.render or a.blend:
        studio(a.render or 'side', a.res, a.samples)
        set_action(D['arm'], actions, a.action, a.frame)
    if a.blend:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.blend), compress=True)
        print('BLEND OK', a.blend)
    if a.render:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        bpy.context.scene.render.filepath = os.path.abspath(a.out)
        bpy.ops.render.render(write_still=True)
        print('RENDER OK', a.out)
    if a.glb:
        set_action(D['arm'], actions, '', 1)
        bake_and_export(D, a.glb, a.tex)


if __name__ == '__main__':
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
    main(argv)
