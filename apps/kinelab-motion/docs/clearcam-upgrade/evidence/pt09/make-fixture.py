"""Generate an invented, non-human clip and two Phase 2 manifests; no source media."""
import json
from pathlib import Path
import math
import subprocess
import sys

from PIL import Image, ImageDraw

W, H, FPS, SECONDS = 640, 480, 30, 6
S = 2


def frame(i):
    t = i / FPS
    bend = 0.5 - 0.5 * math.cos(2 * math.pi * t / 3)
    sway = math.sin(2 * math.pi * t / 6) * 5
    im = Image.new('RGB', (W * S, H * S), '#c5b8a4')
    d = ImageDraw.Draw(im)

    def pt(p):
        return tuple(round(x * S) for x in p)

    def box(b, c):
        d.rectangle(pt(b), fill=c)

    def oval(b, c):
        d.ellipse(pt(b), fill=c)

    def poly(ps, c):
        d.polygon(list(map(pt, ps)), fill=c)

    def line(a, b, w, c):
        d.line([pt(a), pt(b)], width=round(w * S), fill=c)

    def limb(a, b, r0, r1, shadow, light):
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy)
        nx, ny = dy / length, -dx / length
        def shift(p, r):
            return (p[0] + nx * r, p[1] + ny * r)
        poly([shift(a, -r0), shift(b, -r1), shift(b, r1), shift(a, r0)], shadow)
        for (x, y), r in [(a, r0), (b, r1)]:
            oval((x-r, y-r, x+r, y+r), shadow)
        poly([shift(a, -r0*0.57), shift(b, -r1*0.57), shift(b, r1*0.55), shift(a, r0*0.58)], light)

    for y in range(0, 334, 2):
        g = y // 16
        box((0, y, W, y + 1), (213 - g, 201 - g, 183 - g))
    box((0, 330, W, 339), '#9c8a7c')
    box((0, 340, W, H), '#9d8a74')
    for x in range(-320, 990, 100):
        line((320 + (x - 320) * .43, 340), (x, H), 1, '#83725e')
    for y in (357, 384, 429):
        line((0, y), (W, y), 1, '#83725e')
    box((43, 71, 169, 222), '#8a7f6f')
    box((48, 76, 164, 217), '#eee5d5')
    box((54, 82, 158, 211), '#8ba7a6')
    poly([(54, 168), (114, 113), (158, 168), (158, 211), (54, 211)], '#5e807d')
    oval((235, 405, 409, 441), '#7f705e')

    x = 321 + sway
    hip = (x - 19*bend, 258 + 46*bend)
    chest = (x + 23*bend, 144 + 52*bend)
    neck = (chest[0] + 5, chest[1] - 11)
    head = (neck[0] + 5, neck[1] - 33)
    for side, depth in [(1, True), (-1, False)]:
        hx = hip[0] + side * 20
        ky = 340 + (6 if not depth else -3) + 12*bend
        knee = (hx + side * 10 + 42*bend, ky)
        ankle = (x + side * 34, 417 + (6 if not depth else -8))
        limb((hx, hip[1]), knee, 19, 13, '#263341', '#3e5264' if depth else '#496276')
        limb(knee, ankle, 13, 8, '#24303e', '#3b5061' if depth else '#486176')
        ax, ay = ankle
        oval((ax-11, ay-3, ax+25, ay+11), '#303235')
        oval((ax-10, ay-6, ax+22, ay+8), '#47494c')
        line((ax-8, ay+8), (ax+22, ay+8), 3, '#d7d2c8')

    def arm(side):
        sx = chest[0] + side * 39
        sy = chest[1] - side * 4 + 3
        elbow = (sx + side*15 + 24*bend, sy + 52 - 15*bend)
        wrist = (elbow[0] + side*6 + 29*bend, elbow[1] + 43 - 58*bend)
        shadow = '#905740' if side == 1 else '#a46a4d'
        light = '#bf8465' if side == 1 else '#d69975'
        limb((sx, sy), elbow, 12, 9, shadow, light)
        limb(elbow, wrist, 9, 6, shadow, light)
        wx, wy = wrist
        oval((wx-7, wy-5, wx+9, wy+13), light)
        limb((sx, sy), (sx + side*7, sy+21), 15, 13, '#28484c', '#3b6768')

    arm(1)
    cx, cy = chest
    hx, hy = hip
    limb(neck, head, 12, 15, '#976349', '#ce9170')
    poly([(cx-42, cy-5), (cx-19, cy-18), (cx+22, cy-18), (cx+42, cy-5),
          (hx+29, hy), (hx+17, hy+13), (hx-27, hy+9), (hx-35, hy-6)], '#376265')
    poly([(cx-36, cy+2), (cx-20, cy-13), (cx+20, cy-14), (hx+6, hy+5), (hx-24, hy+5)], '#427374')
    line((hx-24, hy+9), (hx+23, hy+7), 3, '#2e4f56')
    arm(-1)
    px, py = head
    oval((px-22, py-27, px+19, py+28), '#34302c')
    oval((px-19, py-21, px+19, py+28), '#c98f6c')
    oval((px-20, py-2, px-12, py+12), '#bb7e62')
    oval((px-20, py-24, px+18, py-10), '#39312d')
    oval((px-6, py-4, px-2, py+1), '#3e332b')
    oval((px+8, py-4, px+12, py+1), '#3e332b')
    poly([(px+4, py), (px+11, py+8), (px+3, py+9)], '#ae7357')
    line((px+1, py+16), (px+10, py+15), 1, '#845447')
    return im.resize((W, H), Image.Resampling.LANCZOS).tobytes()


def main(root, ffmpeg):
    root.mkdir(parents=True, exist_ok=True)
    ff = [ffmpeg, '-nostdin', '-hide_banner', '-loglevel', 'error', '-y']
    with subprocess.Popen(ff + [
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', 'pipe:0',
        '-an', '-pix_fmt', 'yuv420p', '-filter_threads', '1', '-f', 'yuv4mpegpipe',
        str(root / 'avatar.y4m'),
    ], stdin=subprocess.PIPE) as p:
        with p.stdin:
            for i in range(FPS * SECONDS):
                p.stdin.write(frame(i))
        if p.wait():
            raise SystemExit(p.returncode)
    subprocess.run(ff + [
        '-i', str(root / 'avatar.y4m'), '-an', '-c:v', 'libvpx', '-threads', '1',
        '-pix_fmt', 'yuv420p', '-crf', '12', '-b:v', '0', '-deadline', 'good', '-cpu-used', '4',
        '-g', '30', '-fflags', '+bitexact', '-flags:v', '+bitexact', str(root / 'avatar.webm'),
    ], check=True)
    clip = [dict(id=f'avatar-{i+1}', file='avatar.webm', mime='video/webm',
                 sampleFps=FPS, durationSec=SECONDS, exerciseId='squat', reverseOrder=bool(i % 2))
            for i in range(4)]
    live = [dict(id='legacy-live-probe', file='avatar.webm', mime='video/webm', preset='adaptive', observeMs=6200)]
    for name, manifest in [('clip', clip), ('live', live)]:
        (root / f'{name}.json').write_bytes((json.dumps(manifest, indent=2) + '\n').encode())


if __name__ == '__main__':
    if not 2 <= len(sys.argv) <= 3:
        raise SystemExit('Usage: python make-fixture.py FIXTURE_DIR [FFMPEG]')
    main(Path(sys.argv[1]).resolve(), sys.argv[2] if len(sys.argv) == 3 else 'ffmpeg')
