from lib import *
# ---------- 1. who touches what
f = Fig(960, 820, "Before: 11 shared fields, 4 written by both threads. After: 5, none written by both.",
        "State that both the main thread and the async EPLB worker use. An arrow points from the writer to the reader.")
L, A, B, R = 24, 330, 630, 936
def sides(y, h, tag, sub):
    f.text(L, y - 12, tag, 14, INK, weight=650); f.text(L + (52 if tag == "before" else 42), y - 12, sub, 12, MUTE)
    f.text(A - 12, y - 12, "main thread", 12, INK2, "end", 650); f.text(B + 12, y - 12, "worker thread", 12, INK2, weight=650)
    f.rect(L, y, R - L, h, PANEL, rx=6); f.rect(A, y, B - A, h, BG, LINE, 0)
def row(y, l, name, r, d):
    c = ORANGE if d == "both" else BLUE
    f.text(A - 12, y + 4, l, 12, INK2, "end"); f.text(B + 12, y + 4, r, 12, INK2)
    f.text((A + B) / 2, y - 3, name, 12, INK, "middle", 600 if d == "both" else 400, True)
    f.line(A + 10, y + 7, B - 10, y + 7, c, 1.75, d != "left", d != "right")
Y = 104; rows = [
 ("rearrange sets; step, reset, drain clear", "rebalanced", "reads; clears when it stops", "both"),
 ("step reads; step, reset, drain clear", "pending_result", "writes the layer; clears if stale", "both"),
 ("step reads; reset clears", "async_worker_recoverable_error", "writes; clears if stale", "both"),
 ("overrun warning reads; rearrange resets", "worker_progress", "writes", "both"),
 ("rearrange records", "rearrange_event, _epoch, _cpu_group", "waits for it, then reads", "right"),
 ("step, drain and FT reset record", "consumed_event", "waits for it, every layer", "right"),
 ("FT reset increments", "ft_reset_epoch", "compares it, in 10 places", "right"),
 ("stop_async_loop sets", "async_worker_stop", "checks it, in 10 places", "right"),
 ("step reads", "async_worker_fatal_error", "writes", "left")]
sides(Y, 9 * 31 + 10, "before", "main")
for i, r in enumerate(rows): row(Y + 18 + 31 * i, *r)
Y2 = Y + 9 * 31 + 58
sides(Y2, 66 + 5 * 31 + 10, "after", "this PR")
# Main-thread-only state of the runner, which the worker never sees.
f.rect(A - 290, Y2 + 8, 280, 54, SOFT, rx=4)
f.text(A - 280, Y2 + 25, "AsyncEplbRunner, main thread only", 12, INK, weight=650)
f.text(A - 280, Y2 + 41, "_state: Idle, Running, Finishing or Failed", 11.5, INK2)
f.text(A - 280, Y2 + 56, "apply_error", 11.5, INK2)
f.text((A + B) / 2, Y2 + 39, "not shared", 12, MUTE, "middle")
for i, r in enumerate([
 ("start(), poll(), shutdown() put", "_jobs (queue, locked)", "takes one job at a time", "right"),
 ("records once, before a transfer job", "main_stream_done, one per job", "waits for it before using the device", "right"),
 ("reset() sets", "_stop, one per cycle", "reads it before planning and in all-reduces", "right"),
 ("poll(), drain(), busy_ranks() read", "Future of a transfer job", "sets it once: result or exception", "left"),
 ("raise_if_failed() reads", "apply_vote, Future of a vote job", "sets it once; the next transfer reads it", "left")]): row(Y2 + 84 + 31 * i, *r)
f.text(24, Y2 + 66 + 5 * 31 + 10 + 33, "Orange: written by both threads without a lock, so correctness depends on the order of statements on both.", 12.5)
f.text(24, Y2 + 66 + 5 * 31 + 10 + 52, "Not drawn, the same in both: the worker also uses the weights, buffer, maps, load stats, communicator and policy process.", 12.5)
f.h = Y2 + 66 + 5 * 31 + 10 + 72
f.save("eplb_ownership.svg")

# ---------- 2. each step
f = Fig(960, 590, "Each step: one all-reduce instead of one per model, plus the vote",
        "What the main thread does for async EPLB in one step. The path goes straight down; a chip on the right is an early exit.")
CW, X = 440, (24, 496)
for x, t, s in zip(X, ("before", "after"), ("main, in step()", "this PR, poll()")):
    f.text(x, 92, t, 14, INK, weight=650); f.text(x + (52 if t == "before" else 42), 92, s, 12, MUTE)
steps = [
 (None, ("Read the vote on the last apply", "raise_if_failed(), also before every forward", "failed", "raise", 1)),
 (("Take the next model being rearranged", "rebalanced is set", "none left", "done", 0), ("Take the first layer left", "only in state Running", "none left", "done", 0)),
 (("Pick the error to report", "fatal, else recoverable of this epoch", None, None, 1), ("Read this rank's job", "failed? done?", None, None, 0)),
 (("All-reduce (failed, pending)", "once per model", "failed", "raise", 1), ("All-reduce (failed, busy)", "once", "failed", "raise", 0)),
 (("Every rank has the layer?", "", "no", "next model", 0), ("Every rank finished the job?", "", "no", "done", 0)),
 (("Apply the layer", "copy it out of the buffer, commit the maps", None, None, 0), ("Apply the layer", "copy it out of the buffer, commit the maps", None, None, 0)),
 (("Record consumed_event for the worker", "clear pending_result; last layer: rebalanced too", None, None, 1), ("Submit the vote and the next layer's job", "a failed apply is passed along as an error", None, None, 1)),
 (("Go back for the next model", "", None, None, 1), None)]
y0, H, P = 106, 42, 56
for k, x in enumerate(X):
    idx = [i for i, s in enumerate(steps) if s[k]]
    for a, b in zip(idx, idx[1:]): f.line(x + 24, y0 + P * a + H, x + 24, y0 + P * b - 1, INK2)
    for i in idx:
        t, sub, cond, to, hi = steps[i][k]; y = y0 + P * i
        f.rect(x, y, 290, H, OSOFT if hi else SOFT)
        f.text(x + 12, y + (18 if sub else 26), t, 13, INK, weight=600)
        if sub: f.text(x + 12, y + 34, sub, 11.5, INK2)
        if cond:
            f.line(x + 290, y + H / 2, x + 352, y + H / 2, MUTE)
            f.text(x + 321, y + H / 2 - 6 if len(cond) < 11 else y - 1, cond, 11, INK2, "middle")
            f.rect(x + 354, y + 9, 86, H - 18, BG, ORANGE if to == "raise" else LINE, 12)
            f.text(x + 397, y + H / 2 + 4, to, 12, INK, "middle")
f.text(24, 572, "Orange: where the two differ. “raise” happens on every rank; “done” means the step continues without applying a layer.", 12, INK2)
f.save("eplb_step.svg")

# ---------- 3. FT reset
f = Fig(960, 566, "FT reset: neither version waits, and the new cycle starts behind the old transfer",
        "Rank 1 failed while rank 0's worker was in a transfer with it. Only the reset itself differs (orange). Not to scale.")
xs = 150; lanes = {"rank 0 main": 104, "rank 0 worker": 144, "rank 1 worker": 196, "rank 1 main": 236}
for n, y in lanes.items(): f.text(24, y + 20, n, 13, INK, weight=600)
def bar(y, a, b, t, fill, c=INK, st="none", dash=""):
    f.rect(a, y, b - a - 2, 30, fill, st, 3, dash); f.text((a + b) / 2 - 1, y + 20, t, 12, c, "middle", halo=fill == "url(#w)")
for n in ("rank 0 main", "rank 1 main"):
    y = lanes[n]
    bar(y, 250, 310, "reset", ORANGE); bar(y, 310, 450, "rebuild groups", MID); bar(y, 450, 590, "serve", SOFT); bar(y, 590, 690, "new cycle", MID); bar(y, 690, 936, "serve", SOFT)
bar(lanes["rank 0 main"], xs, 250, "serve", SOFT); bar(lanes["rank 1 main"], xs, 250, "failed", BG, INK2, INK2)
bar(lanes["rank 0 worker"], xs, 740, "old transfer, blocked on the old group until it ends or times out", "url(#w)", INK2)
bar(lanes["rank 1 worker"], xs, 250, "failed", BG, INK2, INK2); bar(lanes["rank 1 worker"], 250, 590, "idle", BG, MUTE, LINE); bar(lanes["rank 1 worker"], 590, 740, "waits for rank 0", "url(#w)", INK2)
for n in ("rank 0 worker", "rank 1 worker"): bar(lanes[n], 740, 792, "sync", BLUE, "#ffffff"); bar(lanes[n], 792, 936, "new transfer", SOFT)
f.line(740, 138, 740, 232, INK, 1, False, dash="3 3")
f.text(740, 286, "The old result is dropped here; the new cycle runs on the new group.", 12, INK2, "middle")
T = 318; f.line(24, T - 14, 936, T - 14, LINE, 1, False)
f.text(290, T + 8, "before", 14, INK, weight=650); f.text(342, T + 8, "main", 12, MUTE)
f.text(626, T + 8, "after", 14, INK, weight=650); f.text(666, T + 8, "this PR", 12, MUTE)
for i, (q, b, a) in enumerate([
 ("What does reset write?", ["Clears rebalanced, pending_result and the", "recoverable error, increments the epoch,", "records a fake “consumed” signal"], ["Sets the cycle's stop flag and clears the", "runner's own state"]),
 ("Who ignores the old result?", ["The worker: it compares its epoch with the", "current one, in 10 places"], ["Nobody reads the old job's Future"]),
 ("Why can't old and new overlap?", ["The worker loop takes the new signal only", "after it leaves the old cycle"], ["One job at a time: the new job is queued", "behind the old one"]),
 ("Old cycle, transfer not started yet?", ["Skipped. No all-reduce once the group", "is rebuilt"], ["Same"])]):
    y = T + 34 + [0, 66, 116, 166][i]
    f.text(24, y, q, 13, INK, weight=600)
    for k, l in enumerate(b): f.text(290, y + 17 * k, l, 12.5, INK2)
    for k, l in enumerate(a): f.text(626, y + 17 * k, l, 12.5, INK)
f.save("eplb_ft_reset.svg")

# ---------- 4. drain
f = Fig(960, 330, "Elastic EP drain: stop after the transfer in flight, not after all of them",
        "Example: a scale event arrives while layer 2 of 10 is being transferred. A full rearrangement follows, so neither version applies more layers.")
cx, cw = 112, 70
for y, t, s, af in ((112, "before", "main", False), (172, "after", "this PR", True)):
    f.text(24, y + 16, t, 14, INK, weight=650); f.text(24, y + 31, s, 11, MUTE)
    for i in range(10):
        k = "done" if i < 2 else "drop" if i == 2 or not af else "skip"
        f.rect(cx + cw * i, y, cw - 4, 38, {"done": SOFT, "drop": OSOFT, "skip": BG}[k], LINE if k == "skip" else "none", 4, "4 3" if k == "skip" else "")
        f.text(cx + cw * i + 33, y + 24, f"L{i}", 13, MUTE if k == "skip" else INK, "middle", 600)
    e = cx + cw * (3 if af else 10)
    f.line(e, y - 6, e, y + 44, INK, 2, False)
    f.text(e + 6 if af else e + 4, y + (-9 if af else 16), "drain returns", 11.5, INK, weight=600) if af else [f.text(e + 6, y + 16, "drain", 11.5, INK, weight=600), f.text(e + 6, y + 31, "returns", 11.5, INK, weight=600)]
f.text(cx + cw * 2 + 33, 92, "scale event", 12, INK2, "middle"); f.line(cx + cw * 2 + 33, 96, cx + cw * 2 + 33, 108, INK2)
for x, fill, st, d, t in ((112, SOFT, "none", "", "applied before the event"), (312, OSOFT, "none", "", "transferred, then discarded"), (526, BG, LINE, "4 3", "never transferred")):
    f.rect(x, 240, 18, 14, fill, st, 3, d); f.text(x + 26, 252, t, 12.5)
f.text(24, 290, "Both poll an all-reduce every 1 ms until every rank is done. Weights and maps stay where the last normal step left them.", 12.5)
f.text(24, 309, "The full rearrangement does not read the transfer buffer.", 12.5)
f.save("eplb_drain.svg")

# ---------- 5. states
f = Fig(960, 548, "Four states, one object each, and a reset always leads back to Idle",
        "AsyncEplbRunner._state in this PR. Each state holds only the data that is valid in it. Main has no single place for this.")
def box(x, y, w, h, t, lines, fill, held="", st="none"):
    f.rect(x, y, w, h, fill, st, 8); f.text(x + 16, y + 26, t, 16, INK, weight=650)
    for i, l in enumerate(lines): f.text(x + 16, y + 46 + 17 * i, l, 12.5, INK2)
    if held: f.text(x + w - 16, y + 25, held, 11.5, INK2, "end", 400, True)
box(24, 92, 210, 416, "Idle", ["accepts the next cycle at once,", "also right after a reset"], SOFT)
box(560, 92, 376, 148, "Running", ["the first layer's job is queued, running or done here"], SOFT, "layers_left, job, apply_vote")
f.rect(576, 154, 344, 72, BG, BLUE, 6); f.text(590, 175, "Apply, inside one poll()", 13, INK, weight=650)
f.text(590, 194, "every rank is done: apply the layer, submit the vote", 12, INK2); f.text(590, 211, "and the next layer's job, if any is left", 12, INK2)
box(560, 290, 226, 88, "Finishing", ["every layer is applied; the vote", "on the last one is not read yet"], SOFT, "apply_vote")
box(560, 436, 376, 72, "Failed", ["every call raises on every rank, until a reset"], OSOFT, "cause")
def arrow(x1, y, x2, t, c=INK2, b=False): f.line(x1, y, x2, y, c); f.text((x1 + x2) / 2, y - 6, t, 12.5, INK, "middle", 600 if b else 400)
arrow(236, 122, 556, "start(): submit the first job"); arrow(558, 170, 238, "drain(): every rank's job is done"); arrow(558, 218, 238, "reset(): drop the cycle", BLUE, True)
arrow(558, 318, 238, "the vote passed, read before the next forward"); arrow(558, 360, 238, "reset(): drop the vote", BLUE, True)
arrow(558, 474, 238, "reset(): clear the error", BLUE, True)
f.line(600, 242, 600, 287, INK2); f.text(612, 269, "last layer applied", 12.5, INK)
f.line(600, 380, 600, 433, ORANGE); f.text(612, 411, "the vote failed", 12.5, INK)
f.line(812, 242, 812, 433, ORANGE)
for i, l in enumerate(("a job or an", "apply failed", "on any rank")): f.text(824, 326 + 17 * i, l, 12.5, INK)
f.text(24, 532, "An apply error on this rank is kept outside the state and survives the reset, so an FT recovery then fails: nothing restores a consistent placement.", 12)
f.save("eplb_states.svg")
