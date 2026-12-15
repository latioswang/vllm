"""Shared look of the PR 67020 figures."""
from html import escape
INK, INK2, MUTE, LINE, BG, PANEL = "#0b0b0b", "#52514e", "#898781", "#d9d8d3", "#fcfcfb", "#f1f0ec"
BLUE, SOFT, MID, ORANGE, OSOFT = "#2a78d6", "#cde2fb", "#9ec5f4", "#eb6834", "#fbdccd"
MONO = "ui-monospace,SFMono-Regular,Menlo,Consolas,monospace"
class Fig:
    def __init__(s, w, h, title, sub):
        s.w, s.h, s.title, s.o = w, h, title, []
        s.text(24, 36, title, 19, INK, weight=650); s.text(24, 58, sub, 13)
    def text(s, x, y, t, size=13, fill=INK2, anchor="start", weight=400, mono=False, halo=False):
        f = f' font-family="{MONO}"' if mono else ""
        if halo: f += f' stroke="{BG}" stroke-width="5" stroke-linejoin="round" paint-order="stroke"'
        s.o.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}"{f}>{escape(t)}</text>')
    def rect(s, x, y, w, h, fill, stroke="none", rx=4, dash="", sw=1.25):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        s.o.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')
    def line(s, x1, y1, x2, y2, c=INK2, sw=1.5, end=True, start=False, dash=""):
        m = (f' marker-end="url(#a{c[1:]})"' if end else "") + (f' marker-start="url(#a{c[1:]})"' if start else "")
        d = f' stroke-dasharray="{dash}"' if dash else ""
        s.o.append(f'<path d="M{x1:.1f} {y1:.1f}L{x2:.1f} {y2:.1f}" stroke="{c}" stroke-width="{sw}" fill="none"{m}{d}/>')
    def save(s, name):
        mk = "".join(f'<marker id="a{c[1:]}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0.5L8 4L0 7.5z" fill="{c}"/></marker>' for c in (INK2, BLUE, ORANGE, MUTE))
        open(name, "w").write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{s.w}" height="{s.h}" viewBox="0 0 {s.w} {s.h}" role="img" aria-label="{escape(s.title, quote=True)}" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif"><defs>{mk}<pattern id="w" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="6" height="6" fill="{BG}"/><path d="M0 0V6" stroke="#cfcec8" stroke-width="2"/></pattern></defs><rect width="{s.w}" height="{s.h}" rx="10" fill="{BG}"/>' + "\n".join(s.o) + "</svg>")
