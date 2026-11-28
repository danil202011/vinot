"""Ритм для нотного листа v2: доли по огибающей «онсеты нот + звук», выбор уровня доли по нотам,
адаптивная сетка внутри доли (1/2/3/4/6/8 делений, штраф за сложность), размер (2/3/4 доли или 6/8, 9/8, 12/8) и затакт.
  q = quantize(notes, y, sr) -> dict(bt, bpm, ts=(num, den), beat_q, ev=[(start_q, dur_q, [pitches])], pickup_q)
Позиции в четвертях от начала первого такта (для MusicXML).
"""
import numpy as np, librosa

FPS = 100
GRIDS = (1, 2, 3, 4, 6, 8)
GCOST = {1: 0.0, 2: 0.004, 3: 0.012, 4: 0.010, 6: 0.03, 8: 0.035}


def envelope(notes, y, sr, n):
    hop = sr // FPS
    a = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)[:n] if y is not None else np.zeros(n)
    a = np.pad(a, (0, max(0, n - len(a))))
    a = a / (np.percentile(a, 99) + 1e-6)
    e = np.zeros(n)
    for on, off, *_ in notes:
        i = int(round(on * FPS))
        if 0 <= i < n:
            e[i] += 1.0 + 0.5 * min(off - on, 1.0)
    e = np.convolve(e, np.exp(-0.5 * (np.arange(-6, 7) / 2.0) ** 2), 'same')
    return 0.6 * e / (e.max() + 1e-6) + 0.4 * np.clip(a, 0, 1)


def track_beats(env, bpm0):
    _, bt = librosa.beat.beat_track(onset_envelope=env, sr=FPS, hop_length=1, start_bpm=bpm0, tightness=80, units='time')
    return np.asarray(bt, np.float64)


def frac_pos(t, bt):
    """Время -> позиция в долях (дробная), с экстраполяцией за краями."""
    p0, p1 = bt[1] - bt[0], bt[-1] - bt[-2]
    pos = np.interp(t, bt, np.arange(len(bt), dtype=np.float64))
    pos = np.where(t < bt[0], (t - bt[0]) / p0, pos)
    return np.where(t > bt[-1], len(bt) - 1 + (t - bt[-1]) / p1, pos)


def grid_cost(ph):
    """ph: дробные позиции онсетов внутри доли [0,1). -> (лучшая сетка, стоимость)."""
    best = None
    for g in GRIDS:
        q = np.round(ph * g) / g
        c = float(((ph - q) ** 2).sum()) + GCOST[g] * len(ph)
        if best is None or c < best[1]:
            best = (g, c)
    return best


def choose_level(on, bt_list):
    """Из кандидатов (доли разного уровня) — тот, где ноты лучше ложатся на простую сетку."""
    best = None
    for bt in bt_list:
        if len(bt) < 4:
            continue
        pos = frac_pos(on, bt)
        b = np.floor(pos).astype(int)
        tot = 0.0
        for k in np.unique(b):
            ph = pos[b == k] - k
            tot += grid_cost(ph)[1]
        # сколько нот на долю: нотная запись тяготеет к 1–4 нотам на долю
        dens = len(on) / max(len(bt), 1)
        pen = 0.02 * len(on) * (max(0, dens - 4.0) + max(0, 0.75 - dens))
        bpm = 60 / np.median(np.diff(bt))
        pen += 0.02 * len(on) * (max(0, bpm - 160) / 40 + max(0, 50 - bpm) / 20)
        sc = tot + pen
        if best is None or sc < best[0]:
            best = (sc, bt)
    return best[1]


def levels(bt):
    out = [bt, bt[::2], bt[1::2]]
    mid = np.sort(np.concatenate([bt, (bt[:-1] + bt[1:]) / 2]))
    out.append(mid)
    tri = [bt[i] + (bt[i + 1] - bt[i]) * k / 3 for i in range(len(bt) - 1) for k in range(3)] + [bt[-1]]
    out += [np.array(tri), bt[::3]]
    return out


def meter(on, dur, pos, sub):
    """Размер по акцентам: на сильной доле чаще начинаются длинные ноты. -> (долей в такте, фаза)."""
    b = np.round(pos).astype(int)
    onb = np.abs(pos - b) < 0.12
    nb = int(b.max()) + 1 if len(b) else 1
    acc = np.zeros(max(nb, 1))
    for k, d in zip(b[onb], dur[onb]):
        if 0 <= k < nb:
            acc[k] += 0.5 + min(d, 2.0)
    best = None
    for m in (2, 3, 4):
        for ph in range(m):
            idx = np.arange(ph, nb, m)
            if len(idx) < 2:
                continue
            s = acc[idx].mean() - acc.mean()
            s *= {2: 0.9, 3: 1.0, 4: 1.06}[m]          # 4/4 чаще 2/4 при равенстве
            if best is None or s > best[0]:
                best = (s, m, ph)
    return (best[1], best[2]) if best else (4, 0)


def quantize(notes, y, sr, max_chord=3):
    notes = sorted(notes, key=lambda n: (n[0], n[2]))
    if not notes:
        return None
    T = max(n[1] for n in notes) + 1.0
    n = int(T * FPS) + 1
    env = envelope(notes, y, sr, n)
    on = np.array([x[0] for x in notes]); off = np.array([x[1] for x in notes])
    tempo = librosa.feature.tempo(onset_envelope=env, sr=FPS, hop_length=1)[0]
    bt = track_beats(env, float(tempo))
    if len(bt) < 4:
        p = 60 / (tempo if 40 < tempo < 240 else 100)
        bt = np.arange(max(0.0, on[0] - p), T + p, p)
    bt = choose_level(on, levels(bt))
    pos = frac_pos(on, bt)
    pe = frac_pos(off, bt)
    # сетка по долям
    b = np.floor(pos).astype(int)
    qpos = pos.copy()
    subs = []
    for k in np.unique(b):
        sel = b == k
        g, _ = grid_cost(pos[sel] - k)
        qpos[sel] = k + np.round((pos[sel] - k) * g) / g
        subs.append(g)
    sub3 = np.mean([g in (3, 6) for g in subs]) > 0.4
    m, ph = meter(on, off - on, qpos, sub3)
    # длительности: до следующего онсета, если пауза меньше 1/4 доли; иначе — по оффсету на сетке 1/4
    qend = np.round(pe * 4) / 4
    # доля -> четверти: составной размер (триоли преобладают) — доля = четверть с точкой
    if sub3:
        beat_q = 1.5
        ts = ({2: 6, 3: 9, 4: 12}[m], 8)
    else:
        beat_q = 1.0
        ts = (m, 4)
    start = qpos - ph                                     # первый такт начинается с сильной доли (затакт — отрицательные)
    shift = np.floor(start.min() / m) * m if start.min() < 0 else 0
    start = (start - shift) * beat_q
    end = (qend - ph - shift) * beat_q
    grp = {}
    for s, e, x in zip(start, end, notes):
        k = round(float(s), 4)
        e0, ps = grp.get(k, [k, set()])
        grp[k] = [max(e0, float(e), k + 0.125), ps | {int(x[2])}]
    ks = sorted(grp)
    ev = []
    for i, k in enumerate(ks):
        e, ps = grp[k]
        if i + 1 < len(ks):
            nx = ks[i + 1]
            if e > nx or nx - e <= 0.25 * beat_q:
                e = nx
        d = max(e - k, 0.125)
        ev.append((k, round(d * 24) / 24, sorted(ps)[-max_chord:]))
    return dict(bt=bt, bpm=60 / float(np.median(np.diff(bt))) * (1 if beat_q == 1 else 1), ts=ts, beat_q=beat_q, ev=ev,
                pickup_q=float(-shift * beat_q) if shift else 0.0, qpos=qpos, note_start_q=start)
