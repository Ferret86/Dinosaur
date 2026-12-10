#!/usr/bin/env python3
"""GLB wieder importieren und rendern – prüft, dass der exportierte Charakter
(Netz, gebackene Texturen, Skelett, Animationen) eigenständig funktioniert.
  python view_glb.py dino_character.glb out.png [animation] [frame]"""
import sys, os, math
import bpy
from mathutils import Vector
argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
path, out = argv[0], argv[1]
anim = argv[2] if len(argv) > 2 else ''
frame = int(argv[3]) if len(argv) > 3 else 1
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=os.path.abspath(path))
sc = bpy.context.scene
for o in [o for o in sc.objects if o.type == 'MESH' and o.name.startswith('Icosphere')]:
    bpy.data.objects.remove(o, do_unlink=True)
meshes = [o for o in sc.objects if o.type == 'MESH']
arms = [o for o in sc.objects if o.type == 'ARMATURE']
print('OBJECTS', [(o.name, len(o.data.vertices)) for o in meshes])
print('BONES', len(arms[0].data.bones) if arms else 0, 'ACTIONS', [a.name for a in bpy.data.actions])
print('IMAGES', [(i.name, tuple(i.size)) for i in bpy.data.images])
if anim and arms:
    ad = arms[0].animation_data or arms[0].animation_data_create()
    for tr in ad.nla_tracks:
        tr.mute = True
    act = next(a for a in bpy.data.actions if a.name.startswith(anim))
    ad.action = act
    try:
        ad.action_slot = act.slots[0]
    except Exception:
        pass
    sc.frame_set(frame)
bpy.context.view_layer.update()
lo = Vector((1e9,) * 3); hi = Vector((-1e9,) * 3)
for o in meshes:
    for c in o.bound_box:
        w = o.matrix_world @ Vector(c)
        lo = Vector(map(min, lo, w)); hi = Vector(map(max, hi, w))
print('BBOX', [round(x, 2) for x in lo], [round(x, 2) for x in hi])
cen = (lo + hi) / 2; size = (hi - lo).length
w = bpy.data.worlds.new('W'); sc.world = w; w.use_nodes = True
w.node_tree.nodes['Background'].inputs[0].default_value = (0.2, 0.21, 0.23, 1)
w.node_tree.nodes['Background'].inputs[1].default_value = 0.45


def light(loc, e, sz):
    ld = bpy.data.lights.new('L', 'AREA'); ld.energy = e; ld.size = sz
    ob = bpy.data.objects.new('L', ld); sc.collection.objects.link(ob)
    ob.location = loc; ob.rotation_euler = (cen - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()


d = Vector((0.55, -0.80, 0.18)).normalized()
light(cen + Vector((6, -15, 15)), 3200, 8); light(cen + Vector((-15, -9, 6)), 900, 10); light(cen + Vector((0, 15, 12)), 1800, 8)
cam = bpy.data.cameras.new('C'); cam.lens = 70
co = bpy.data.objects.new('C', cam); sc.collection.objects.link(co)
co.location = cen + d * size * 1.25
co.rotation_euler = (cen - co.location).to_track_quat('-Z', 'Y').to_euler()
sc.camera = co
r = sc.render; r.engine = 'CYCLES'; r.resolution_x = 1600; r.resolution_y = 900
sc.cycles.device = 'CPU'; sc.cycles.samples = 32; sc.cycles.use_denoising = True
sc.view_settings.view_transform = 'AgX'
r.filepath = os.path.abspath(out)
bpy.ops.render.render(write_still=True)
print('RENDER OK', out)
