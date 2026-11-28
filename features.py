"""Признаки: быстрый VQT через FFT-ядра (Brown–Puckette) + log-mel; метки из MIDI.

VQT: 16 кГц, hop 160, 48 бин/окт, gamma=3.3, 274 бина (180 Гц..7.4 кГц и ±8 бинов запаса).
Длины окон как в librosa.vqt: N_k = Q*sr/(f_k + gamma/alpha), окно Ханна.
Бины, чьё окно выходит за Найквист (верхние ~4), заполняются полом лог-амплитуды.
Всё на CPU (FFT на DirectML не поддерживается).
"""
import numpy as np
import torch

SR, HOP = 16000, 160
BPO, GAMMA = 48, 3.3
N_BINS, MARGIN = 274, 8
FMIN = 180.0 * 2 ** (-MARGIN / BPO)          # нижний бин с запасом
N_FFT = 4096                                 # самое длинное окно ~0.18 с = 2.8k отсчётов
LOG_EPS = 1e-5
LOG_FLOOR = float(np.log(LOG_EPS))
N_MELS, MEL_FFT = 64, 512
MIDI_LO, MIDI_HI = 55, 103                   # 49 высот
N_PITCH = MIDI_HI - MIDI_LO + 1
HARM_SHIFTS = (-48, 0, 48, 76, 96)          # HCQT h=0.5/1/2/3/4 сдвигом бинов

_KERNEL = None
_MELFB = None


def vqt_freqs():
    return FMIN * 2.0 ** (np.arange(N_BINS) / BPO)


def _kernel():
    """Спектральные ядра (N_BINS, N_FFT//2+1) complex64 и маска валидных бинов."""
    global _KERNEL
    if _KERNEL is not None:
        return _KERNEL
    f = vqt_freqs()
    r = 2 ** (1 / BPO)
    alpha = (r ** 2 - 1) / (r ** 2 + 1)
    Q = 1.0 / alpha
    lengths = Q * SR / (f + GAMMA / alpha)
    bw = f * alpha + GAMMA                      # полоса бина
    valid = (f + bw / 2) < SR / 2
    K = np.zeros((N_BINS, N_FFT), np.complex128)
    for k in range(N_BINS):
        n = int(np.ceil(lengths[k]))
        t = (np.arange(n) - (n - 1) / 2) / SR
        w = np.hanning(n)
        ker = w * np.exp(2j * np.pi * f[k] * t) / w.sum()
        s = N_FFT // 2 - n // 2                 # центр ядра = центр кадра STFT
        K[k, s:s + n] = ker
    KF = np.fft.fft(K, axis=1)[:, :N_FFT // 2 + 1]
    KF[np.abs(KF) < 1e-4 * np.abs(KF).max(axis=1, keepdims=True)] = 0  # разреживание
    # CQT_k = sum_n x[n] conj(ker[n]) = (1/N) sum_f X[f] conj(KF[f]); ядро аналитическое -> половина спектра
    _KERNEL = (torch.from_numpy(np.conj(KF).T.astype(np.complex64)) / N_FFT * 2, torch.from_numpy(valid))
    return _KERNEL


def vqt(y):
    """y: float32 моно 16 кГц -> log|VQT| (T, 274) float32."""
    KF, valid = _kernel()
    x = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))
    out = []
    # кусками по ~60 с, чтобы не держать огромный комплексный STFT в памяти
    chunk = 6000 * HOP
    pad = N_FFT // 2
    xp = torch.nn.functional.pad(x, (pad, pad))
    n_frames = len(x) // HOP + 1
    for f0 in range(0, n_frames, 6000):
        f1 = min(n_frames, f0 + 6000)
        seg = xp[f0 * HOP: (f1 - 1) * HOP + N_FFT]
        S = torch.stft(seg, N_FFT, HOP, window=torch.ones(N_FFT), center=False, return_complex=True)  # (F, t)
        V = (S.T @ KF).abs()
        out.append(V)
    V = torch.cat(out)[:n_frames]
    L = torch.log(V + LOG_EPS)
    L[:, ~valid] = LOG_FLOOR
    return L.numpy()


def logmel(y):
    """(T, 64) log-mel, n_fft 512, hop 160."""
    global _MELFB
    if _MELFB is None:
        import librosa
        _MELFB = torch.from_numpy(librosa.filters.mel(sr=SR, n_fft=MEL_FFT, n_mels=N_MELS).astype(np.float32))
    x = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))
    S = torch.stft(x, MEL_FFT, HOP, window=torch.hann_window(MEL_FFT), center=True, return_complex=True).abs() ** 2
    M = _MELFB @ S
    return torch.log(M + 1e-6).T.numpy()


def hcqt(v, fill=LOG_FLOOR):
    """v: (..., T, F=274) log-VQT тензор -> (..., 5, T, F) сдвигом бинов; вне диапазона = пол."""
    outs = []
    F_ = v.shape[-1]
    for s in HARM_SHIFTS:
        if s == 0:
            outs.append(v)
        elif s > 0:
            pad = torch.full_like(v[..., :s], fill)
            outs.append(torch.cat([v[..., s:], pad], -1))
        else:
            pad = torch.full_like(v[..., :(-s)], fill)
            outs.append(torch.cat([pad, v[..., :F_ + s]], -1))
    return torch.stack(outs, -3)


# ---------------------------------------------------------------- метки
def midi_labels(path, n_frames, bend_cents_per_unit=100 / 4096):
    """MIDI -> покадровые метки на 10 мс.
    roll  (T,49) uint8: бит0 активна, бит1 онсет в кадре, бит2 оффсет в кадре
    onfr  (T,49) uint8: положение онсета внутри кадра * 255
    cents (T,)  float16: отклонение (центы) самой высокой активной ноты от темперации, NaN если тишина
    notes (N,4) float32: on, off, pitch, mean_cents
    Питч-бенды MTG: отдельный канал на ноту, ±2 полутона (4096 ед. = 100 ц)."""
    import pretty_midi
    m = pretty_midi.PrettyMIDI(path)
    roll = np.zeros((n_frames, N_PITCH), np.uint8)
    onfr = np.zeros((n_frames, N_PITCH), np.uint8)
    top = np.full(n_frames, -1, np.int16)
    cents = np.full(n_frames, np.nan, np.float32)
    notes = []
    for ins in m.instruments:
        if ins.is_drum:
            continue
        bt = np.array([b.time for b in ins.pitch_bends]) if ins.pitch_bends else np.zeros(0)
        bv = np.array([b.pitch for b in ins.pitch_bends], np.float32) * bend_cents_per_unit if ins.pitch_bends else np.zeros(0)
        for n in ins.notes:
            if n.end <= n.start:
                continue
            p = n.pitch - MIDI_LO
            a = int(np.floor(n.start * 100))
            b = int(np.ceil(n.end * 100))
            a, b = max(0, a), min(n_frames, b)
            if a >= n_frames or b <= a:
                continue
            fr = np.arange(a, b)
            if len(bt):
                # бенд на кадр: последнее значение до времени кадра
                j = np.searchsorted(bt, fr / 100.0, side='right') - 1
                c = np.where(j >= 0, bv[np.clip(j, 0, None)], 0.0)
            else:
                c = np.zeros(len(fr), np.float32)
            notes.append((n.start, n.end, n.pitch, float(np.mean(c))))
            if not (0 <= p < N_PITCH):
                continue
            roll[a:b, p] |= 1
            roll[a, p] |= 2
            onfr[a, p] = int(round((n.start * 100 - a) * 255)) if a == int(np.floor(n.start * 100)) else 0
            roll[b - 1, p] |= 4
            sel = (top[fr] < 0) | (p >= top[fr])
            top[fr[sel]] = p
            cents[fr[sel]] = c[sel]
    notes = np.array(sorted(notes), np.float32).reshape(-1, 4)
    return roll, onfr, cents.astype(np.float16), notes
