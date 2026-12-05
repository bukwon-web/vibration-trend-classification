#!/usr/bin/env python3
"""Vibration trend classification and onset estimation (make.fun, stdlib only).

Reads every *.in file in MAKEFUN_INPUT_DIR (default /input) and writes the
matching *.out JSON line in MAKEFUN_OUTPUT_DIR (default /output).

Method, in short:
  1. Split readings into active / inactive / glitch. Inactive periods log low
     floor readings (a small fraction of the live baseline) or nothing; isolated
     odd readings during active periods are sensor glitches. Detection uses a
     local median, so a rising baseline is never mistaken for floor.
  2. Apply the brief's insufficient-data rules (A: <15 active readings;
     B: active span <14 days; C: a departure only in the last few readings).
  3. Find the change with a robust CUSUM scan over a rolling-median baseline,
     walk back from the split to where the baseline first left its early level,
     and classify the post-onset shape: recovery -> spike_recovery, plateau ->
     step_stable, still rising -> sustained_rise; no real departure -> no_change.
"""
import json
import os
import statistics
import sys

LABELS = ["sustained_rise", "step_stable", "spike_recovery", "no_change", "insufficient_data"]
CHANGES = {"sustained_rise", "step_stable", "spike_recovery"}

# --- small robust helpers -------------------------------------------------

def median(xs):
    return statistics.median(xs)


def mad_sigma(xs, centre):
    """Robust noise scale from the median absolute deviation."""
    if not xs:
        return 0.0
    dev = sorted(abs(x - centre) for x in xs)
    return 1.4826 * median(dev)


def rolling_median(vals, win=7):
    """Centred rolling median; window shrinks at the ends."""
    n = len(vals)
    half = win // 2
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(median(vals[lo:hi]))
    return out


# --- step 1: active / inactive / glitch ------------------------------------

def classify_readings(t, v):
    """Return (active_mask, glitch_mask).
    active_mask: readings usable for the baseline (excludes floor runs and glitches).
    glitch_mask: isolated odd readings during active periods; they still count
    as active readings for the brief's counts, but not for the baseline.
    Inactive readings (floor runs) count for neither.
    """
    n = len(v)
    if n == 0:
        return [], []
    # A floor reading is a small fraction of the live baseline. Two signatures:
    # (a) far below its local median (catches interleaved floor and glitches
    #     even when the baseline is rising), and (b) absolutely tiny while also
    #     far below the series' high level (catches whole stretches where the
    #     sensor was off, whose local median is floor itself). The absolute cap
    #     is safe because the floor sits near 0.02-0.12 in every example while
    #     live baselines start at ~0.3; the ratio guard keeps a genuinely small
    #     baseline (whose own readings are also < 0.2) from being called floor.
    vals_sorted = sorted(v)
    q90 = vals_sorted[int(0.90 * (n - 1))]
    low = [False] * n
    keep = [True] * n
    for _ in range(2):
        for i in range(n):
            neigh = [v[j] for j in range(max(0, i - 12), min(n, i + 13))
                     if j != i and keep[j]]
            if len(neigh) < 3:
                neigh = [v[j] for j in range(n) if j != i and keep[j]]
            if not neigh:
                continue
            m = median(neigh)
            low[i] = (v[i] < 0.35 * m) or (v[i] < 0.2 and v[i] < 0.3 * q90)
        keep = [not x for x in low]
    # Runs of low readings: a run of >=3, or spanning >1 day, is an inactive
    # period; a lone low reading among active ones is a sensor glitch.
    inactive = [False] * n
    glitch = [False] * n
    i = 0
    while i < n:
        if not low[i]:
            i += 1
            continue
        j = i
        while j < n and low[j]:
            j += 1
        span = t[j - 1] - t[i]
        if (j - i) >= 3 or span > 1.0:
            for k in range(i, j):
                inactive[k] = True
        else:
            for k in range(i, j):
                glitch[k] = True
        i = j
    # Isolated high glitches: far above the local median, single reading.
    for i in range(n):
        if inactive[i] or glitch[i]:
            continue
        neigh = [v[j] for j in range(max(0, i - 6), min(n, i + 7))
                 if j != i and not inactive[j] and not glitch[j]]
        if len(neigh) >= 3:
            m = median(neigh)
            if m > 0 and v[i] > 3.0 * m:
                glitch[i] = True
    active = [not inactive[i] and not glitch[i] for i in range(n)]
    return active, glitch


# --- step 3: change scan ----------------------------------------------------

def cusum_split(b, t):
    """Best single split of the smoothed baseline by robust mean shift.
    Returns the split index (first index of the 'after' group) or None.
    Requires >=6 readings before spanning >=10 days and >=7 after spanning
    >=14 days, mirroring the brief's confirmation requirements.
    Candidates are scored on a coarse grid (prefix sums, O(n)); the exact
    onset is refined afterwards, so a grid split is enough.
    """
    n = len(b)
    if n < 13:
        return None, 0.0
    pref = [0.0]
    for x in b:
        pref.append(pref[-1] + x)
    spread = mad_sigma(b, median(b)) or 1e-9
    step = max(1, n // 200)
    best = None
    best_score = 0.0
    for k in range(6, n - 6, step):
        if t[k - 1] - t[0] < 10.0:
            continue
        if t[-1] - t[k] < 14.0:
            continue
        before = (pref[k] - pref[0]) / k
        after = (pref[n] - pref[k]) / (n - k)
        score = abs(after - before) / (spread * ((1.0 / k) ** 0.5 + (1.0 / (n - k)) ** 0.5) + 1e-12)
        if score > best_score:
            best_score = score
            best = k
    return best, best_score


# --- main classification ----------------------------------------------------

def classify(t, v):
    n = len(v)
    if n < 4:
        return "insufficient_data", None
    active, glitch = classify_readings(t, v)
    inactive = [not active[i] and not glitch[i] for i in range(n)]
    idx_count = [i for i in range(n) if not inactive[i]]
    idx_base = [i for i in range(n) if active[i]]

    # Rule A: fewer than 15 active readings.
    if len(idx_count) < 15:
        return "insufficient_data", None
    # Rule B: active span under 14 days.
    t_first = t[idx_count[0]]
    t_last = t[idx_count[-1]]
    if t_last - t_first < 14.0:
        return "insufficient_data", None
    if len(idx_base) < 6:
        return "insufficient_data", None

    tb = [t[i] for i in idx_base]
    vb = [v[i] for i in idx_base]
    base = rolling_median(vb, 7)

    # Early and late levels, from the smoothed baseline.
    span = tb[-1] - tb[0]
    early = [base[i] for i in range(len(base)) if tb[i] - tb[0] <= max(10.0, 0.2 * span)]
    late = [base[i] for i in range(len(base)) if tb[-1] - tb[i] <= max(10.0, 0.2 * span)]
    if len(early) < 3:
        early = base[:3]
    if len(late) < 3:
        late = base[-3:]
    pre = median(early)
    post_level = median(late)
    resid = [vb[i] - base[i] for i in range(len(vb))]
    sigma = mad_sigma(resid, 0.0)
    if sigma <= 0:
        sigma = 0.02 * abs(pre) if pre else 0.01

    def walk_back_from(idx, thresh):
        """First index of the run above `thresh` ending at idx (smoothed).
        Tolerates up to two below-threshold readings inside the run: a lone
        noisy dip must not cut the walk short of the true onset."""
        j = idx
        last_above = idx
        gap = 0
        while j > 0:
            j -= 1
            if base[j] > thresh:
                last_above = j
                gap = 0
            else:
                gap += 1
                if gap >= 3:
                    break
        return last_above

    def confirm(onset_idx):
        """Rules C + confirmation for a candidate onset index into tb/vb."""
        post_idx = [i for i in range(len(tb)) if i >= onset_idx]
        if len(post_idx) < 7 or (tb[-1] - tb[onset_idx]) < 14.0:
            # Rule C: a departure only at the very end, 2-5 elevated readings.
            if 2 <= len(post_idx) <= 5:
                last_pre = tb[onset_idx - 1] if onset_idx > 0 else tb[0]
                if t_last - 0.5 * (last_pre + tb[onset_idx]) < 7.0:
                    return "insufficient_data"
            if len(post_idx) < 7 or (tb[-1] - tb[onset_idx]) < 14.0:
                return "insufficient_data"
        return None

    # Rule C, checked directly: a clear upward departure confined to the
    # last few active readings, with a short tail, is insufficient data --
    # even when it is too small to move the late median (so no change would
    # otherwise be detected at all). It applies only when the head of the
    # series is itself flat: a rising series ends elevated by definition.
    for tail_n in range(2, 6):
        if len(vb) <= tail_n + 6:
            break
        tail_vals = vb[-tail_n:]
        head_vals = vb[:-tail_n]
        head_med = median(head_vals)
        q = max(3, len(head_vals) // 4)
        early_head = median(head_vals[:q])
        late_head = median(head_vals[-q:])
        if abs(late_head - early_head) > 0.20 * early_head:
            break  # an earlier departure exists; the normal path owns it
        if all(x > head_med + max(3.0 * sigma, 0.25 * head_med) for x in tail_vals):
            first_tail_t = tb[-tail_n]
            last_pre_t = tb[-tail_n - 1]
            if t_last - 0.5 * (last_pre_t + first_tail_t) < 7.0:
                return "insufficient_data", None
            break

    # --- spike first: a peak that recovers leaves late ~= pre, so a
    # late-vs-early test alone would miss it entirely. The peak must stand
    # well above BOTH the early level and the late level, and the late level
    # must sit close to the early one (recovered); a noisy plateau after a
    # step also has a "peak", but its late level stays far above early.
    peak_val = max(base)
    peak_idx = base.index(peak_val)
    peak_excess = peak_val - pre
    late_excess = peak_val - post_level
    if (peak_excess > max(2.5 * sigma, 0.25 * pre)
            and late_excess > 0.5 * peak_excess
            and post_level < pre + 0.5 * peak_excess
            and peak_idx < len(base) - 1):
        onset_idx = walk_back_from(peak_idx, pre + 0.30 * peak_excess)
        bad = confirm(onset_idx)
        if bad:
            return bad, None
        return "spike_recovery", tb[onset_idx]

    # --- step or sustained rise: a real late-vs-early departure.
    rel = abs(post_level - pre) / pre if pre > 0 else 0.0
    if rel < 0.20 and abs(post_level - pre) < 4.0 * sigma:
        return "no_change", None

    split, _score = cusum_split(base, tb)
    if split is None:
        return "no_change", None
    before_med = median(base[:split])
    after_med = median(base[split:])
    if abs(after_med - before_med) < max(0.15 * before_med, 2.0 * sigma):
        return "no_change", None

    # Provisional onset: where the baseline first left the early level.
    # Shape is judged from there, not from the split: for a gradual rise the
    # split can sit far into the rise, where "just after" already looks high.
    # The threshold is anchored on the median before the split (dominated by
    # pre-rise readings); anchoring it on the early window instead lets the
    # noisy pre-rise baseline pull the onset far too early.
    onset2 = walk_back_from(split, before_med + 2.0 * sigma)
    post = base[onset2:]
    k = max(2, len(post) // 5)
    mid_level = median(post[:k])
    end_level = median(post[-k:])
    if end_level > mid_level * 1.25 and end_level > before_med * 1.25:
        shape = "sustained_rise"
    else:
        first_half = median(post[: len(post) // 2])
        second_half = median(post[len(post) // 2:])
        shape = "sustained_rise" if second_half > first_half * 1.20 else "step_stable"

    if shape == "step_stable":
        # Onset is where the baseline crosses 60% of the jump: a slow
        # pre-drift must not pull it early, and the split itself may sit
        # before the crossing, so search forward for a sustained crossing
        # and then walk back from it.
        mid_thresh = before_med + 0.6 * (after_med - before_med)
        cross = split
        for i in range(split, max(split, len(base) - 3)):
            if all(base[j] > mid_thresh for j in range(i, min(i + 3, len(base)))):
                cross = i
                break
        onset_idx = walk_back_from(cross, mid_thresh)
    else:
        onset_idx = onset2
    bad = confirm(onset_idx)
    if bad:
        return bad, None
    return shape, tb[onset_idx]


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    t = [float(x) for x in data["timestamps"]]
    v = [float(x) for x in data["values"]]
    order = sorted(range(len(t)), key=lambda i: t[i])
    t = [t[i] for i in order]
    v = [v[i] for i in order]
    label, onset = classify(t, v)
    if label not in CHANGES:
        onset = None
    if onset is not None:
        onset = max(t[0], min(t[-1], float(onset)))
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    if not names:
        print("no .in files in %s" % in_dir, file=sys.stderr)
        return 1
    for fn in names:
        stem = fn[:-3]
        process_file(os.path.join(in_dir, fn), os.path.join(out_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
