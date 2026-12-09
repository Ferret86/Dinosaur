#!/usr/bin/env python3
"""Baut eine 4x2-Übersicht aller 8 Schritte (wie im Reel) aus renders/stage{1..8}.png."""
import sys, os
from PIL import Image, ImageDraw
names = ['1 model', '2 base colour', '3 texture', '4 shading', '5 lighting', '6 fog', '7 rain', '8 post-processing']
d = sys.argv[1] if len(sys.argv) > 1 else 'renders'
W = 640; H = 360
sheet = Image.new('RGB', (W * 4, H * 2), (0, 0, 0))
for i, n in enumerate(names):
    p = os.path.join(d, 'stage%d.png' % (i + 1))
    if not os.path.exists(p):
        continue
    im = Image.open(p).convert('RGB').resize((W, H), Image.LANCZOS)
    dr = ImageDraw.Draw(im); dr.rectangle([0, H - 34, W, H], fill=(0, 0, 0)); dr.text((12, H - 26), n, fill=(255, 215, 80))
    sheet.paste(im, ((i % 4) * W, (i // 4) * H))
sheet.save(os.path.join(d, 'stages_overview.png'))
print('ok')
