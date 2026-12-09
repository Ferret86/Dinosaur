#!/usr/bin/env python3
"""Legt die Modell-Silhouette (Profil) über das Referenzbild – schneller Formabgleich ohne Render."""
import numpy as np
from PIL import Image, ImageDraw
import dino_geo as G
im = Image.open('reference/00_dino_reference.png').convert('RGB').resize((2000, 924))
d = ImageDraw.Draw(im)
V, F, A, info = G.build_body(M=120)
S = G.Surface(info)
g = info['grid']
top = [G.w2px(r[:, 0].mean(), r[:, 2].max()) for r in g]
bot = [G.w2px(r[:, 0].mean(), r[:, 2].min()) for r in g]
d.line(top, fill=(0, 255, 0), width=2); d.line(bot, fill=(0, 255, 0), width=2)
d.line([G.w2px(*p) for p in G.MOUTH], fill=(255, 0, 255), width=2)
ex, ey = G.w2px(*G.EYE); d.ellipse([ex - 42, ey - 42, ex + 42, ey + 42], outline=(0, 255, 255), width=2)
HV, HF, HT = G.build_horns(S)
H = np.array(HV)
for fc in HF[::3]:
    pts = [G.w2px(H[i][0], H[i][2]) for i in fc if H[i][1] < 0.3]
    if len(pts) >= 3: d.line(pts + [pts[0]], fill=(255, 255, 0), width=1)
im.save('renders/_silhouette_check.png')
