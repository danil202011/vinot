"""Подготовка батча: нормировка, HCQT, аугментации (на устройстве), метки в float."""
import math
import numpy as np
import torch
import torch.nn.functional as Fn

import features as F
from model import CORE


class Prep:
    def __init__(self, st, dev):
        self.st, self.dev = st, dev
        self.floor_n = (F.LOG_FLOOR - st['vqt_mu']) / st['vqt_sd']

    # ---------------- вход
    def inputs(self, vqt_log, mel_log, shift=0):
        """vqt_log (B,T,274) лог-амплитуда на устройстве -> h (B,5,T,258), target (B,T,258), melflux (B,128,T), mel_n."""
        st = self.st
        v = (vqt_log - st['vqt_mu']) / st['vqt_sd']
        hc = F.hcqt(v, self.floor_n)                               # (B,5,T,274), пол за краем
        a = F.MARGIN + shift
        h = hc[..., a:a + CORE]
        m = (mel_log - st['mel_mu']) / st['mel_sd']
        flux = torch.relu(m - torch.cat([m[:, :1], m[:, :-1]], 1))
        melflux = torch.cat([m, flux], -1).transpose(1, 2)
        return h, h[:, 1], melflux, m

    # ---------------- аугментации, сохраняющие высоту (для инвариантности P)
    def augment(self, vqt_log, gen=None):
        """В линейной амплитуде: усиление ±12 дБ, EQ (гладкая кривая), реверб (экспоненциальный хвост), шум."""
        B, T, Fb = vqt_log.shape
        dev = vqt_log.device
        A = torch.exp(vqt_log)
        g = torch.empty(B, 1, 1).uniform_(-12, 12) / 20 * math.log(10)          # ±12 дБ
        # EQ: сумма 3 косинусов по лог-частоте, ±6 дБ
        f = torch.linspace(0, 1, Fb)
        eq = sum(torch.empty(B, 1, 1).uniform_(-1, 1) * torch.cos(math.pi * (k + 1) * f + torch.empty(B, 1, 1).uniform_(0, 6.3))
                 for k in range(3)) * (6 / 3 / 20 * math.log(10))
        A = A * torch.exp(g + eq).to(dev)
        # реверб: свёртка по времени с exp-хвостом (RT60 0.2..1.2 с), с вероятностью 0.5
        rt = torch.empty(B).uniform_(0.2, 1.2)
        L = 64
        t = torch.arange(L).float() * 0.01
        ker = torch.exp(-6.9 * t.unsqueeze(0) / rt.unsqueeze(1))                # (B,L)
        wet = torch.empty(B).uniform_(0, 0.6) * (torch.rand(B) < 0.5).float()
        ker = ker / ker.sum(1, keepdim=True) * wet.unsqueeze(1)
        ker[:, 0] += 1.0
        # причинная свёртка как матрица Тёплица (B,T,T) @ (B,T,F) — matmul вместо grouped conv
        i = torch.arange(T)
        lag = i.view(-1, 1) - i.view(1, -1)                                       # t - s
        toe = torch.where((lag >= 0) & (lag < L), ker[:, lag.clamp(0, L - 1)], torch.zeros(()))
        A = torch.bmm(toe.to(dev), A)
        # белый шум в амплитуде (SNR ~ 20..40 дБ к среднему)
        lvl = A.mean((1, 2), keepdim=True) * torch.pow(10, -torch.empty(B, 1, 1).uniform_(1, 2)).to(dev)
        A = A + lvl * torch.rand_like(A)
        return torch.log(A + F.LOG_EPS)


def labels(b, shift_semi=0):
    """CPU-метки -> float тензоры (B,T,49) и др. Сдвиг по высоте в полутонах (питч-аугментация)."""
    roll = b['roll'].long()
    frame = (roll & 1).float()
    onset = ((roll & 2) > 0).float()
    offset = ((roll & 4) > 0).float()
    onfr = b['onfr'].float() / 255.0
    cents = b['cents'].float()
    if shift_semi:
        def sh(x):
            y = torch.zeros_like(x)
            if shift_semi > 0:
                y[..., shift_semi:] = x[..., :-shift_semi]
            else:
                y[..., :shift_semi] = x[..., -shift_semi:]
            return y
        frame, onset, offset, onfr = sh(frame), sh(onset), sh(offset), sh(onfr)
    # f0-класс (20 ц) верхней ноты: 49 полутонов x 5 = 245 классов, -1 если нет ноты
    top = torch.where(frame.sum(-1) > 0, 48 - frame.flip(-1).argmax(-1), torch.full(frame.shape[:2], -1))
    c = torch.nan_to_num(cents, 0.0).clamp(-50, 49.9)
    f0 = torch.where(top >= 0, top * 5 + torch.round(c / 20).long() + 2, torch.full_like(top, -1)).clamp(-1, 244)
    has_c = (top >= 0) & ~torch.isnan(cents)
    lab = b['labeled'].view(-1, 1)
    mask = lab.expand(frame.shape[:2]).float()
    if 'fmask' in b:                                   # окна с плохим EM-выравниванием (mask_em1) не учим
        mask = mask * b['fmask'].float()
    # маски по головам: онсет/оффсет выключены у файлов без надёжного lag; хвост долгих нот MTG (бит 8):
    # frame-единицы после конца метки и оффсет там не штрафуются
    tail = ((roll & 8) > 0).float()
    if shift_semi:
        tail = sh(tail)
    oo = b.get('onoff', torch.ones(roll.shape[0])).view(-1, 1, 1).float()
    # ноты аккомпанемента (известные: MusicNet-партии, MIDI синтеза) — для повышенного веса негативов
    acc = (b['accroll'] > 0).float() if 'accroll' in b else torch.zeros_like(frame)
    if shift_semi and 'accroll' in b:
        acc = sh(acc)
    m3 = mask.unsqueeze(-1)
    # «трудные» онсеты (правка соло 2): без атаки (рост энергии чистой записи за 30 мс < 0.3) или повтор той же высоты
    # без паузы (в предыдущем кадре та же высота звучала/кончалась). Используется в tr_loss при transcriber.ON_HARD != 1.
    on_hard = torch.zeros_like(onset)
    if 'mel' in b:
        e = torch.logsumexp(b['mel'].float(), -1)                      # (B,T)
        ep = torch.nn.functional.pad(e, (3, 2), mode='replicate')
        rise = ep[:, 5:] - ep[:, :-5]                                  # e[t+2] - e[t-3]
        weak = (rise < 0.3).float().unsqueeze(-1)
        prev = torch.nn.functional.pad(frame, (0, 0, 1, 0))[:, :-1]      # та же высота в кадре t-1
        on_hard = onset * torch.clamp(weak + prev, max=1.0)
    return dict(frame=frame, onset=onset, offset=offset, onfr=onfr, cents=c, has_c=has_c.float(), f0=f0, mask=mask,
                m_on=m3 * oo, m_off=m3 * oo * (1 - tail), m_frame=m3 * (1 - tail * (1 - frame)), acc=acc, on_hard=on_hard)


def token_frame(frame, g=2):
    """(B,T,49) 10 мс -> (B,T/2,49) 20 мс: активна, если активна в любом из подкадров; + флаг перехода.
    g=1: токены 10 мс (P10) — без группировки, переходов нет."""
    B, T, P = frame.shape
    if g == 1:
        return frame, torch.zeros(frame.shape[:2], dtype=torch.bool)
    f = frame[:, :T // 2 * 2].reshape(B, T // 2, 2, P)
    tok = f.max(2).values
    trans = (f[:, :, 0] != f[:, :, 1]).any(-1)
    return tok, trans


def bce_logits(x, y):
    """BCE с логитами без log_sigmoid (на DML он уходит на CPU): max(x,0) - x*y + log(1+exp(-|x|))."""
    return torch.relu(x) - x * y + torch.log(1 + torch.exp(-x.abs()))



def softplus(x):
    return torch.relu(x) + torch.log(1 + torch.exp(-x.abs()))


def bce_pw(x, y, pw=1.0, wneg=None):
    """BCE с весом позитивов только на самих кадрах-событиях (y==1), мягкие соседи (0.5) — без веса:
    w·y·softplus(−x) + wneg·(1−y)·softplus(x), w = pw при y==1, иначе 1; wneg — вес негативов (по умолчанию 1)."""
    w = 1 + (pw - 1) * (y >= 0.999).float()
    neg = (1 - y) * softplus(x)
    return w * y * softplus(-x) + (neg * wneg if wneg is not None else neg)


def soften(y, side=0.5):
    """Мягкие метки по времени: 1 на кадре, side на соседних ±1 (для онсетов/оффсетов, только в лоссе)."""
    nb = torch.zeros_like(y)
    nb[:, 1:] = torch.maximum(nb[:, 1:], y[:, :-1])
    nb[:, :-1] = torch.maximum(nb[:, :-1], y[:, 1:])
    return torch.maximum(y, side * nb)
