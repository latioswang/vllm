"""EPLB cycle, before and after, to scale, with a zoomed hand-off. Times in ms."""
W, H = 960, 524
X0, X1 = 112, 928
INK, INK2, MUTE, LINE = "#0b0b0b", "#52514e", "#898781", "#d9d8d3"
PLAN, MOVE, SYNC, VOTE = "#9ec5f4", "#cde2fb", "#2a78d6", "#eb6834"
T_END, Z0, Z1 = 115.0, 61.4, 64.4
def top(t): return X0 + (X1 - X0) * t / T_END
def zoom(t): return X0 + (X1 - X0) * (t - Z0) / (Z1 - Z0)
def lane(vote):
    t, out = 0.0, []
    def add(k, d, n):
        nonlocal t
        out.append((k, t, t + d, n)); t += d
    add("plan", 11, "plan")
    for l in (0, 1):
        add("sync", .4, "sync"); add("move", 42.5, f"transfer layer {l}"); add("wait", 8.1, "wait")
        if vote: add("vote", .4, "vote")
    return out
o = []
def text(x, y, s, size=13, fill=INK2, anchor="start", weight=400):
    o.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>')
def rect(x, y, w, h, fill, extra=""):
    o.append(f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" fill="{fill}" {extra}/>')
FILL = dict(plan=PLAN, move=MOVE, sync=SYNC, vote=VOTE, wait="url(#w)")
def draw(lane_, f, y, h, a, b, zoomed):
    for k, s, e, n in lane_:
        s2, e2 = max(s, a), min(e, b)
        if s2 >= e2: continue
        x, w = f(s2), f(e2) - f(s2)
        gap = 2 if w > 12 else 0
        rect(x, y, w - gap, h, FILL[k], 'rx="3"' if gap else "")
        cx = x + (w - gap) / 2
        if zoomed and k in ("sync", "vote"):
            text(cx, y + h / 2 + 5, f"{n} 0.4 ms", 13, "#ffffff" if k == "sync" else INK, "middle", 600)
        elif w > 40:
            text(cx, y + h / 2 + 5, "wait for the apply" if zoomed and k == "wait" else n, 13, INK2 if k == "wait" else INK, "middle")
before, after = lane(False), lane(True)
text(24, 36, "After: one extra 0.4 ms vote per layer. The rest is unchanged.", 19, INK, weight=650)
text(24, 58, "Async EPLB worker thread, plan and first 2 of 48 layers. Qwen3-30B-A3B, 2 GPUs, NIXL. Drawn to scale.", 13)
Y1, Y2, HB = 112, 150, 30
for y, a, b in ((Y1, "before", "main"), (Y2, "after", "this PR")):
    text(24, y + 14, a, 14, INK, weight=650); text(24, y + 28, b, 11, MUTE)
draw(before, top, Y1, HB, 0, T_END, False); draw(after, top, Y2, HB, 0, T_END, False)
for t, l in ((62.0, 0), (113.0, 1)):
    x = top(t)
    text(x, Y1 - 18, f"main thread applies layer {l}", 12, INK2, "end" if l else "middle")
    o.append(f'<path d="M{x-4:.1f} {Y1-12}h8l-4 7z" fill="{INK2}"/>')
ya = Y2 + HB + 8
for t in range(0, 101, 20):
    o.append(f'<path d="M{top(t):.1f} {ya}v4" stroke="{MUTE}"/>'); text(top(t), ya + 18, "100 ms" if t == 100 else str(t), 11, MUTE, "middle")
# lens
ZT, ZB = 264, 402
xa, xb = top(Z0), top(Z1)
o.append(f'<path d="M{xa:.1f} {ya+26}L{X0-12} {ZT}H{X1+12}L{xb:.1f} {ya+26}z" fill="#f1f0ec"/>')
rect(X0 - 12, ZT, X1 - X0 + 24, ZB - ZT, "#f1f0ec")
o.append(f'<path d="M{xa:.1f} {Y2+HB+6}V{ya+26}M{xb:.1f} {Y2+HB+6}V{ya+26}" stroke="{MUTE}"/>')
o.append(f'<rect x="{xa-1:.1f}" y="{Y1-3}" width="{xb-xa+2:.1f}" height="{Y2+HB-Y1+9}" fill="none" stroke="{INK}" stroke-width="1.25" rx="3"/>')
mag = (zoom(1) - zoom(0)) / (top(1) - top(0))
text(X0, ZT + 22, f"The hand-off between two layers, {mag:.0f}x larger", 13, INK, weight=650)
ZY1, ZY2 = ZT + 36, ZT + 82
for y, a in ((ZY1, "before"), (ZY2, "after")): text(24, y + 23, a, 14, INK, weight=650)
draw(before, zoom, ZY1, 36, Z0, Z1, True); draw(after, zoom, ZY2, 36, Z0, Z1, True)
# what the vote is
vx = zoom(62.2)
o.append(f'<path d="M{vx:.1f} {ZY2+38}V{ZB+20}" stroke="{VOTE}" stroke-width="1.5"/>')
text(vx - 5, ZB + 36, "New: the workers check that every rank applied the layer, so all ranks stop together if one failed.", 13, INK)
o.append(f'<path d="M24 {ZB+56}H{X1+12}" stroke="{LINE}"/>')
text(24, ZB + 80, "Measured full cycle, 48 layers, median of 11:", 13)
text(296, ZB + 80, "before 2.46 s, after 2.51 s", 13, INK, weight=650)
text(24, ZB + 102, "Phase lengths are derived from the cycle on main; plan, sync and vote were timed separately on a laptop.", 12, MUTE)
open("eplb_timeline.svg", "w").write(
 f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="Timeline of the async EPLB worker before and after, to scale. After each apply there is one extra 0.4 ms vote." font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif">'
 f'<defs><pattern id="w" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="6" height="6" fill="#fcfcfb"/><path d="M0 0V6" stroke="#cfcec8" stroke-width="2"/></pattern></defs>'
 f'<rect width="{W}" height="{H}" rx="10" fill="#fcfcfb"/>' + "\n".join(o) + "</svg>")
