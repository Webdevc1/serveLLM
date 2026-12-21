"""Turns docs/demo_trace.json (recorded by demo_record.py) into docs/demo.gif.

  python docs/render_demo.py            (needs Pillow: pip install pillow)

Every piece of text appears in the GIF at the moment it arrived in the recording (rounded to
the GIF's 40 ms frames); nothing is typed or timed by hand.
"""
import json
import sys
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H = 880, 520
FRAME = 0.04                      # seconds per frame (browsers slow down anything under 20 ms)
BG, FG, DIM, ACCENT, GOOD, PANE = (22, 24, 29), (226, 228, 233), (128, 134, 148), (110, 168, 254), (126, 211, 129), (32, 35, 42)
FONT_PATHS = ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "DejaVuSansMono.ttf", "consola.ttf"]


def font(size):
    for p in FONT_PATHS:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default()


F16, F13, F12 = font(16), font(13), font(12)


def wrap(text, width):
    lines = []
    for para in text.split("\n"):
        lines += textwrap.wrap(para, width) or [""]
    return lines


def first_lines(text, width, n):
    """The first n wrapped lines; a cut-off answer ends in an ellipsis instead of scrolling away its start."""
    lines = wrap(text, width)
    if len(lines) > n:
        lines = lines[:n]
        while len(lines) > 1 and not lines[-1].strip():          # don't end on a blank line
            lines.pop()
        lines[-1] = lines[-1][:width - 1].rstrip() + "…"
    return lines


def header(d, trace, subtitle):
    d.rectangle([0, 0, W, 34], fill=PANE)
    for i, c in enumerate([(237, 106, 94), (245, 191, 79), (98, 197, 84)]):
        d.ellipse([14 + i * 20, 12, 26 + i * 20, 24], fill=c)
    graphs = ", CUDA graphs" if trace["cuda_graphs"] else ""
    d.text((84, 9), f"ServeLLM · {trace['model']} · {trace['hardware']} · {trace['dtype']}{graphs}", font=F13, fill=DIM)
    d.text((20, 46), subtitle, font=F16, fill=ACCENT)


def scene_single(trace):
    s = trace["single"]
    pieces = s["pieces"]
    end = pieces[-1][0]
    frames = []
    t = -0.6                                                    # a moment to read the question first
    while t <= end + FRAME:
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        header(d, trace, "One user")
        d.text((20, 80), "> " + s["question"], font=F16, fill=FG)
        text = "".join(p for tt, p in pieces if tt <= t).lstrip()
        y = 114
        for line in wrap(text, 84)[-16:]:
            d.text((20, y), line, font=F16, fill=GOOD)
            y += 22
        frames.append(img)
        t += FRAME
    last = frames[-1].copy()
    d = ImageDraw.Draw(last)
    first = pieces[0][0]
    d.text((20, H - 34), f"{len(pieces)} tokens in {end:.2f} s   ·   first token after {first * 1000:.0f} ms   ·   "
                         f"{(len(pieces) - 1) / (end - first):.0f} tokens/s", font=F13, fill=ACCENT)
    return frames, last


def scene_multi(trace):
    m = trace["multi"]
    streams = m["pieces"]
    end = max(p[-1][0] for p in streams if p)
    pw, ph = (W - 60) // 2, 92
    frames = []
    t = -0.6
    while t <= end + FRAME:
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        header(d, trace, "Eight users at once (continuous batching)")
        done = 0
        for i, (q, pieces) in enumerate(zip(m["questions"], streams)):
            x, y = 20 + (i % 2) * (pw + 20), 78 + (i // 2) * (ph + 8)
            d.rectangle([x, y, x + pw, y + ph], fill=PANE)
            d.text((x + 8, y + 5), q[:50], font=F12, fill=FG)
            shown = [p for tt, p in pieces if tt <= t]
            done += len(shown)
            for j, line in enumerate(first_lines("".join(shown).lstrip(), 53, 4)):
                d.text((x + 8, y + 24 + j * 16), line, font=F12, fill=GOOD)
        if t > 0:
            d.text((20, H - 34), f"{done} tokens so far   ·   {done / max(t, 1e-9):.0f} tokens/s across all users",
                   font=F13, fill=ACCENT)
        frames.append(img)
        t += FRAME
    total = sum(len(p) for p in streams)
    last = frames[-1].copy()
    d = ImageDraw.Draw(last)
    d.rectangle([0, H - 40, W, H], fill=BG)
    d.text((20, H - 34), f"{total} tokens for 8 users in {end:.2f} s   ·   {total / end:.0f} tokens/s", font=F13, fill=ACCENT)
    return frames, last


def main(trace_path="docs/demo_trace.json", out="docs/demo.gif"):
    trace = json.loads(Path(trace_path).read_text(encoding="utf-8"))
    f1, hold1 = scene_single(trace)
    f2, hold2 = scene_multi(trace)
    frames = f1 + [hold1] + f2 + [hold2]
    durations = [int(FRAME * 1000)] * len(f1) + [2800] + [int(FRAME * 1000)] * len(f2) + [3500]
    palette = hold2.quantize(colors=128, dither=Image.Dither.NONE)     # one palette for all frames: no flicker
    gif = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    gif[0].save(out, save_all=True, append_images=gif[1:], duration=durations, loop=0, optimize=True)
    print(f"{out}: {len(frames)} frames, {Path(out).stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main(*sys.argv[1:])
