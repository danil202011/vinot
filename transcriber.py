"""Транскрибер на кодах VQ-VAE (decision.md §4) + постобработка в ноты/MIDI + оценка mir_eval.

Вход (10 мс): эмбеддинг P (32) + значения R (4), C (1), повторённые до 10 мс, + T_on (2).
Архитектура: conv (TCN) + локальное внимание (окно 256) на matmul, fp32, без RNN/scatter.
Выходы на 10 мс: onset (49) + смещение онсета (49), frame (49), offset (49), f0 (245 классов по 20 ц).
L = M⊙[2·BCE(on) + 0.5·L1(смещение) + BCE(frame) + 0.5·BCE(off) + 0.1·CE(f0)].
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

import features as F
from model import tcn
from prep import bce_logits, bce_pw, soften

N_F0 = F.N_PITCH * 5


class LocalAttention(nn.Module):
    def __init__(self, d, heads=4, window=256):
        super().__init__()
        self.h, self.w = heads, window
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):                                  # (B,T,d)
        B, T, d = x.shape
        y = self.norm(x)
        q, k, v = self.qkv(y).view(B, T, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        s = (q @ k.transpose(-1, -2)) / math.sqrt(d // self.h)
        i = torch.arange(T, device=x.device)
        band = ((i.view(-1, 1) - i.view(1, -1)).abs() <= self.w // 2).float()
        s = s - (1 - band) * 1e4
        a = torch.softmax(s, -1)
        out = (a @ v).transpose(1, 2).reshape(B, T, d)
        return x + self.o(out)


class Transcriber(nn.Module):
    def __init__(self, in_dim=39, d=256, n_conv=4, n_attn=2, window=256):
        super().__init__()
        self.inp = nn.Conv1d(in_dim, d, 3, padding=1)
        self.conv = tcn(d, [1, 2, 4, 8][:n_conv], norm='ln')     # LN: BN давал скачки dev_loss в eval
        self.attn = nn.ModuleList([LocalAttention(d, 4, window) for _ in range(n_attn)])
        self.ff = nn.ModuleList([nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
                                 for _ in range(n_attn)])
        self.head = nn.Linear(d, 4 * F.N_PITCH + N_F0)

    def forward(self, x):                                  # (B,T,in_dim)
        h = self.conv(self.inp(x.transpose(1, 2))).transpose(1, 2)
        for a, f in zip(self.attn, self.ff):
            h = a(h)
            h = h + f(h)
        y = self.head(h)
        P = F.N_PITCH
        return dict(on=y[..., :P], onfr=y[..., P:2 * P], frame=y[..., 2 * P:3 * P], off=y[..., 3 * P:4 * P],
                    f0=y[..., 4 * P:])


def codes_to_input(q, T):
    """Квантованные части VQ-VAE -> вход транскрибера (B,T,39). Только квантованные значения."""
    f = -(-T // q['qp'].size(1))                      # 2 для токенов 20 мс, 1 для 10 мс
    rep = lambda x: x.repeat_interleave(f, dim=1)[:, :T]
    return torch.cat([rep(q['qp']), rep(q['qr']), rep(q['qc']), q['qt'][:, :T]], -1)


PW_ON, PW_OFF, PW_FR = 30.0, 15.0, 4.0     # вес позитивов: онсетов <0.12% клеток, фреймов 2.5%
ON_HARD = 1.0      # вес онсет-лосса в «трудных» онсетах (без атаки / повтор той же высоты), правка соло 2
ACC_NEG = 1.0      # вес негативов frame/onset в ячейках (время, высота), где звучит аккомпанемент и не звучит скрипка


def tr_loss(out, L, dev):
    M = L['mask'].to(dev).unsqueeze(-1)                     # (B,T,1)
    on, fr, off = L['onset'].to(dev), L['frame'].to(dev), L['offset'].to(dev)
    n = M.sum() * F.N_PITCH + 1e-6
    Mon, Moff, Mfr = L['m_on'].to(dev), L['m_off'].to(dev), L['m_frame'].to(dev)
    wneg = None
    if ACC_NEG != 1.0 and 'acc' in L:
        wneg = 1 + (ACC_NEG - 1) * L['acc'].to(dev) * (1 - fr)
    won = 1.0
    if ON_HARD != 1.0 and 'on_hard' in L:
        h = L['on_hard'].to(dev)
        h = torch.clamp(h + torch.nn.functional.pad(h, (0, 0, 1, 0))[:, :-1] + torch.nn.functional.pad(h, (0, 0, 0, 1))[:, 1:], max=1.0)  # ±1 кадр
        won = 1 + (ON_HARD - 1) * h
    l_on = (bce_pw(out['on'], soften(on), PW_ON, wneg) * Mon * won).sum() / n
    l_fr = (bce_pw(out['frame'], fr, PW_FR, wneg) * Mfr).sum() / n
    l_off = (bce_pw(out['off'], soften(off), PW_OFF) * Moff).sum() / n
    w = on * Mon
    l_onfr = ((torch.sigmoid(out['onfr']) - L['onfr'].to(dev)).abs() * w).sum() / (w.sum() + 1e-6)
    f0 = L['f0'].to(dev)
    valid = (f0 >= 0).float() * M[..., 0]
    logp = torch.log_softmax(out['f0'], -1)
    oh = (f0.clamp_min(0).unsqueeze(-1) == torch.arange(N_F0, device=dev)).float()
    l_f0 = -((logp * oh).sum(-1) * valid).sum() / (valid.sum() + 1e-6)
    total = 2 * l_on + 0.5 * l_onfr + l_fr + 0.5 * l_off + 0.1 * l_f0
    return dict(total=total, on=l_on, onfr=l_onfr, frame=l_fr, off=l_off, f0=l_f0)


# ------------------------------------------------------------ постобработка
def decode_notes(p_on, p_onfr, p_fr, p_off, f0_logits, th_on=0.5, th_fr=0.5, min_len=3, th_off=0.5, frame_edge=True):
    """Вероятности (T,49) -> ноты (on_s, off_s, midi, cents_mean, cents_track).
    Старт ноты: пик онсета > th_on, а также передний фронт frame (> th_fr) без онсет-пика рядом (легато/смена высоты).
    Конец: frame < th_fr, или off > th_off, или следующий старт той же высоты."""
    T = p_on.shape[0]
    notes = []
    f0p = torch.softmax(torch.from_numpy(f0_logits), -1).numpy() if f0_logits is not None else None
    for p in range(F.N_PITCH):
        x = p_on[:, p]
        peaks = set(np.nonzero((x > th_on) & (x >= np.roll(x, 1)) & (x > np.roll(x, -1)))[0].tolist())
        if frame_edge:
            act = p_fr[:, p] > th_fr
            rise = np.nonzero(act & ~np.roll(act, 1))[0]
            for r in rise:
                if not any(abs(r - q) <= 3 for q in peaks):
                    peaks.add(int(r))
        starts = sorted(peaks)
        for i, t in enumerate(starts):
            nxt = starts[i + 1] if i + 1 < len(starts) else T
            e = t + 1
            while e < nxt and p_fr[e, p] > th_fr and p_off[e - 1, p] < th_off:
                e += 1
            if e - t < min_len:
                continue
            on_s = (t + p_onfr[t, p]) * 0.01
            cents = np.zeros(e - t)
            if f0p is not None:
                seg = f0p[t:e, p * 5:p * 5 + 5]
                cents = (seg * np.array([-40, -20, 0, 20, 40])).sum(1) / np.maximum(seg.sum(1), 1e-6)
            notes.append((on_s, e * 0.01, F.MIDI_LO + p, float(cents.mean()), cents))
    notes.sort(key=lambda n: n[0])
    return notes


def roll_to_notes(roll, onfr):
    """Эталонные ноты из меток (uint8 roll с битами on/off)."""
    T = roll.shape[0]
    notes = []
    for p in range(F.N_PITCH):
        r = roll[:, p]
        for t in np.nonzero(r & 2)[0]:
            e = t + 1
            while e < T and (r[e] & 1) and not (r[e] & 2) and not (r[e - 1] & 4):
                e += 1
            notes.append((t * 0.01 + onfr[t, p] / 255 * 0.01, e * 0.01, F.MIDI_LO + p))
    notes.sort()
    return notes


def to_midi(notes, path):
    """Ноты -> MIDI с питч-бендом (канал на ноту по кругу, ±2 полутона)."""
    import pretty_midi
    pm = pretty_midi.PrettyMIDI()
    insts = [pretty_midi.Instrument(40, name=f'vn{i}') for i in range(8)]
    for k, (on, off, pitch, cm, track) in enumerate(notes):
        ins = insts[k % 8]
        ins.notes.append(pretty_midi.Note(80, int(pitch), on, off))
        for j, c in enumerate(track[::2]):
            ins.pitch_bends.append(pretty_midi.PitchBend(int(np.clip(c * 4096 / 100, -8192, 8191)), on + j * 0.02))
        ins.pitch_bends.append(pretty_midi.PitchBend(0, off))
    pm.instruments = [i for i in insts if i.notes]
    pm.write(path)


# ------------------------------------------------------------ метрики
def evaluate_file(pred_notes, ref_notes, p_fr, ref_frame, cents_pred=None, cents_ref=None, th_fr=0.5):
    import mir_eval
    hz = lambda m: 440.0 * 2 ** ((np.asarray(m, float) - 69) / 12)
    ri = np.array([[n[0], max(n[1], n[0] + 0.01)] for n in ref_notes]).reshape(-1, 2)
    rp = hz([n[2] for n in ref_notes])
    ei = np.array([[n[0], max(n[1], n[0] + 0.01)] for n in pred_notes]).reshape(-1, 2)
    ep = hz([n[2] for n in pred_notes])
    res = {}
    if len(ri) and len(ei):
        P, R, F1, _ = mir_eval.transcription.precision_recall_f1_overlap(ri, rp, ei, ep, offset_ratio=None)
        res.update(note_P=P, note_R=R, note_F1=F1)
        res['onset20_F1'] = mir_eval.transcription.precision_recall_f1_overlap(ri, rp, ei, ep, onset_tolerance=0.02,
                                                                               offset_ratio=None)[2]
        Po, Ro, Fo, _ = mir_eval.transcription.precision_recall_f1_overlap(ri, rp, ei, ep)
        res.update(note_off_P=Po, note_off_R=Ro, note_off_F1=Fo)
    else:
        res.update(note_P=0.0, note_R=0.0, note_F1=0.0, onset20_F1=0.0, note_off_F1=0.0, note_off_P=0.0, note_off_R=0.0)
    pf = p_fr > th_fr
    rf = ref_frame > 0
    tp, fp, fn = (pf & rf).sum(), (pf & ~rf).sum(), (~pf & rf).sum()
    res['frame_F1'] = 2 * tp / max(2 * tp + fp + fn, 1)
    dy = rf.sum(1) >= 2
    tp, fp, fn = (pf & rf)[dy].sum(), (pf & ~rf)[dy].sum(), (~pf & rf)[dy].sum()
    res['dyad_frame_F1'] = 2 * tp / max(2 * tp + fp + fn, 1) if dy.any() else float('nan')
    res['n_dyad_frames'] = int(dy.sum())
    if cents_pred is not None:
        ok = ~np.isnan(cents_ref) & (rf.sum(1) == 1)
        res['cents_rmse'] = float(np.sqrt(np.mean((cents_pred[ok] - cents_ref[ok]) ** 2))) if ok.any() else float('nan')
    res['n_ref'] = len(ref_notes)
    res['n_est'] = len(pred_notes)
    return res
