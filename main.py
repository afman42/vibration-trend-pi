"""Deterministic vibration baseline classification using robust time summaries."""
import bisect
import json
import math
import os
from pathlib import Path
from statistics import median


def quantile(values, fraction):
    ordered = sorted(values)
    return ordered[int((len(ordered) - 1) * fraction)]


def active_series(times, values):
    logs = [math.log10(v) for v in values]
    ordered = sorted(logs)
    cutoff = -math.inf
    best = 0.0
    # A floor must be low in absolute amplitude and separated from operation.
    for i in range(1, len(ordered)):
        gap = ordered[i] - ordered[i - 1]
        if (ordered[i - 1] < math.log10(0.25) and gap > 0.36
                and i >= 2 and len(ordered) - i >= 3 and gap > best):
            cutoff = (ordered[i] + ordered[i - 1]) / 2
            best = gap
    if cutoff == -math.inf:
        # Some floors overlap restart tails: use separation of whole clusters.
        lower, upper = quantile(logs, 0.15), quantile(logs, 0.8)
        for _ in range(8):
            boundary = (lower + upper) / 2
            lo = [z for z in logs if z <= boundary]
            hi = [z for z in logs if z > boundary]
            if not lo or not hi:
                break
            lower, upper = median(lo), median(hi)
        if (lo and hi and lower < math.log10(0.15) and upper - lower > 0.48
                and median([abs(z - lower) for z in lo]) < 0.10):
            cutoff = (lower + upper) / 2
    active = [x > cutoff for x in logs]
    if cutoff == -math.inf and max(values) < 0.15:
        return [], [], []
    # An isolated floor dip inside operation is still an active timestamp.
    full = [times[i] for i in range(len(times)) if active[i] or
            (0 < i < len(times) - 1 and active[i - 1] and active[i + 1])]
    t = [a for a, ok in zip(times, active) if ok]
    v = [z for z, ok in zip(logs, active) if ok]
    good = [True] * len(t)
    for i in range(1, len(t) - 1):
        if (abs(v[i - 1] - v[i + 1]) < 0.15
                and abs(v[i] - (v[i - 1] + v[i + 1]) / 2) > 0.40):
            good[i] = False
    return ([a for a, ok in zip(t, good) if ok],
            [z for z, ok in zip(v, good) if ok], full)


def summaries(times, values):
    width = max(0.35, (times[-1] - times[0]) / 110)
    groups = {}
    for t, v in zip(times, values):
        key = int((t - times[0]) / width)
        groups.setdefault(key, [[], []])
        groups[key][0].append(t)
        groups[key][1].append(v)
    x, y = [], []
    for ts, vs in groups.values():
        x.append(median(ts))
        y.append(median(vs))
    if len(x) < 8:
        # Preserve distinct readings when a few distant bursts share bins.
        if len(times) <= 110:
            x, y = times[:], values[:]
        else:
            indices = [i * (len(times) - 1) // 109 for i in range(110)]
            x, y = [times[i] for i in indices], [values[i] for i in indices]
    # Remove single high sensor errors, while preserving sustained transitions.
    clean = y[:]
    for i in range(1, len(y) - 1):
        neighbors = [y[j] for j in range(max(0, i - 2), min(len(y), i + 3)) if j != i]
        center = median(neighbors)
        spread = median([abs(v - center) for v in neighbors])
        if abs(y[i] - center) > max(0.32, 6 * spread):
            if abs(y[i - 1] - y[i + 1]) < 0.15:
                clean[i] = center
    return x, clean


def regress(x, y):
    n = len(x)
    sx, sy = sum(x), sum(y)
    xx = sum(v * v for v in x) - sx * sx / n
    slope = ((sum(a * b for a, b in zip(x, y)) - sx * sy / n) / xx
             if xx > 1e-12 else 0.0)
    intercept = (sy - slope * sx) / n
    return intercept, slope


def classify(data):
    times, raw = data['timestamps'], data['values']
    t, v, full = active_series(times, raw)
    if len(full) < 15 or full[-1] - full[0] < 14 or len(t) < 2:
        return {'label': 'insufficient_data', 'onset_time': None}
    x, y = summaries(t, v)
    n = len(x)
    if n < 8:
        return {'label': 'no_change', 'onset_time': None}
    differences = [abs(y[i] - y[i - 1]) for i in range(1, n)
                   if x[i] - x[i - 1] < 5]
    noise = max(0.012, median(differences) / 0.954 if differences else 0.02)
    # Cap heavy-tail influence in model selection without flattening trends.
    base = median(y[:max(4, n // 5)])
    center = median(y)
    null = sum(min((z - center) ** 2, 1.0) for z in y)
    candidates = []
    abrupt_steps = []
    minimum = max(0.065, 2.5 * noise)
    for k in range(2, n - 1):
        onset = (x[k - 1] + x[k]) / 2
        pre = y[:k]
        baseline = median(pre)
        level = median(y[k:])
        step_height = level - baseline
        step_cost = sum(min((z - baseline) ** 2, 1.0) for z in pre)
        step_cost += sum(min((z - level) ** 2, 1.0) for z in y[k:])
        if step_height >= minimum:
            candidate = (step_cost + 4 * noise * noise, 'step_stable', onset)
            candidates.append(candidate)
            abrupt_steps.append(candidate)
        feature = [max(0.0, z - onset) for z in x]
        intercept, slope = regress(feature, y)
        height = slope * feature[-1]
        if slope > 0 and height >= max(0.10, minimum * 1.5):
            cost = sum(min((b - intercept - slope * a) ** 2, 1.0)
                       for a, b in zip(feature, y))
            candidates.append((cost + 6 * noise * noise, 'sustained_rise', onset))
        # A finite ramp captures the onset of a rise that later levels out.
        for j in range(k + 2, n - 2):
            if x[-1] - x[j] < 10:
                continue
            feature = [min(max(0.0, z - onset), x[j] - onset) for z in x]
            intercept, slope = regress(feature, y)
            if slope <= 0 or slope * (x[j] - onset) < minimum:
                continue
            cost = sum(min((b - intercept - slope * a) ** 2, 1.0)
                       for a, b in zip(feature, y))
            candidates.append((cost + 9 * noise * noise, 'step_stable', onset))
        # Elevated pulse, including recovery across an unsampled gap.
        for j in range(k + 2, n - 2):
            peak = median(y[k:j])
            end = median(y[j:])
            height = peak - baseline
            if height < minimum or peak - end < max(minimum * 0.65, height * 0.45):
                continue
            if end - baseline > max(0.12, height * 0.6):
                continue
            tolerance = max(3 * noise, height * 0.32)
            if sum(abs(z - peak) < tolerance for z in y[k:j]) < (j - k) * 0.75:
                continue
            if sum(abs(z - end) < tolerance for z in y[j:]) < (n - j) * 0.70:
                continue
            cost = sum(min((z - baseline) ** 2, 1.0) for z in pre)
            cost += sum(min((z - peak) ** 2, 1.0) for z in y[k:j])
            cost += sum(min((z - end) ** 2, 1.0) for z in y[j:])
            candidates.append((cost + 9 * noise * noise, 'spike_recovery', onset))
    if candidates:
        score, label, onset = min(candidates)
        improvement = null - score
        if improvement > max(0.009, 5 * noise * noise) and score < null * 0.72:
            if label != 'spike_recovery':
                # The final limb distinguishes continuing growth from a plateau.
                end_start = bisect.bisect_left(x, x[-1] - max(14, (x[-1] - x[0]) * 0.12))
                slope = median([(y[j] - y[i]) / (x[j] - x[i])
                                for i in range(end_start, n - 1) for j in range(i + 1, n)
                                if x[j] - x[i] >= (x[-1] - x[end_start]) * 0.25])
                end_gain = slope * (x[-1] - x[end_start])
                if label == 'sustained_rise' and end_gain < max(0.035, noise * 1.5):
                    steps = [c for c in candidates if c[1] == 'step_stable']
                    if steps:
                        _, label, onset = min(steps)
                elif label == 'step_stable' and end_gain > max(0.05, noise * 2):
                    label = 'sustained_rise'
                if label == 'step_stable' and abrupt_steps:
                    abrupt_cost, _, abrupt_onset = min(abrupt_steps)
                    if abrupt_cost <= score * 1.25:
                        onset = abrupt_onset
            # Intersect the fitted baseline with the rising limb. Try both
            # linear amplitude and exponential amplitude, selecting by error.
            if label != 'spike_recovery':
                height = median(y[-max(4, n // 6):]) - base
                initial = [i for i, z in enumerate(x)
                           if z <= x[0] + (onset - x[0]) * 0.85]
                rising = [i for i, z in enumerate(y)
                          if base + height * 0.20 < z < base + height * 0.75
                          and x[i] > onset]
                if len(initial) >= 5 and len(rising) >= 5:
                    fits = []
                    for linear in (False, True):
                        transform = (lambda z: 10 ** min(300, z - base)) if linear else (lambda z: z)
                        a, b = regress([x[i] for i in initial], [transform(y[i]) for i in initial])
                        c, d = regress([x[i] for i in rising], [transform(y[i]) for i in rising])
                        if d <= b:
                            continue
                        crossing = (a - c) / (d - b)
                        predictions = [c + d * x[i] for i in rising]
                        if linear and min(predictions) <= 0:
                            continue
                        residual = sum((y[i] - (math.log10(z) + base if linear else z)) ** 2
                                       for i, z in zip(rising, predictions))
                        fits.append((residual, crossing))
                    if fits:
                        _, crossing = min(fits)
                        if x[0] < crossing < x[-1]:
                            onset = crossing
            before = bisect.bisect_left(full, onset)
            after = len(full) - before
            supported = (before >= 6 and after >= 7
                         and full[before - 1] - full[0] >= 10
                         and full[-1] - full[before] >= 14)
            # A return to a previously established high operating band is not
            # a new upward change. Require several earlier high readings.
            pre_values = [z for a, z in zip(x, y) if a < onset]
            post_values = [z for a, z in zip(x, y) if a >= onset]
            if pre_values and post_values:
                target = median(post_values) if label != 'spike_recovery' else quantile(post_values, 0.85)
                band = max(0.035, 2 * noise)
                run_start, run_count = None, 0
                for a, z in zip(x, y):
                    if a >= onset:
                        break
                    if z >= target - band:
                        if run_start is None:
                            run_start = a
                        run_count += 1
                        if run_count >= 3 and a - run_start >= 5:
                            supported = False
                    else:
                        run_start, run_count = None, 0
                # Repeated high-low-high episodes belong to operating cycles.
                low = median(pre_values)
                high = quantile(post_values, 0.8)
                state = 0
                if high - low >= minimum:
                    for z in post_values:
                        if z > low + (high - low) * 0.70:
                            if state == 2:
                                supported = False
                            state = 1
                        elif z < low + (high - low) * 0.25 and state == 1:
                            state = 2
            if supported:
                return {'label': label, 'onset_time': max(times[0], min(times[-1], onset))}
    # Short, new tail: use raw active readings, not time-bin populations.
    for count in range(2, 6):
        if len(t) < count + 6:
            continue
        onset = (t[-count - 1] + t[-count]) / 2
        earlier = v[:-count]
        old = median(earlier[-min(20, len(earlier)):])
        raw_start = bisect.bisect_left(times, t[-count])
        restart = raw_start > 0 and times[raw_start - 1] > t[-count - 1]
        if v[-count - 1] > old + max(0.10, 4 * noise):
            continue
        if not restart and full[-1] - onset < 7 and min(v[-count:]) > old + max(0.10, 4 * noise):
            if min(v[-count:]) > quantile(earlier, 0.95) + max(0.06, 2 * noise):
                return {'label': 'insufficient_data', 'onset_time': None}
    return {'label': 'no_change', 'onset_time': None}


def main():
    source = Path(os.environ.get('MAKEFUN_INPUT_DIR', '/input'))
    destination = Path(os.environ.get('MAKEFUN_OUTPUT_DIR', '/output'))
    destination.mkdir(parents=True, exist_ok=True)
    for path in sorted(source.glob('*.in')):
        result = classify(json.loads(path.read_text(encoding='utf-8')))
        (destination / (path.stem + '.out')).write_text(
            json.dumps(result, separators=(',', ':'), allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
