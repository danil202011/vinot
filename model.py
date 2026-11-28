"""VQ-VAE с параллельной факторизацией P/R/C/T_on (decision.md §2).

 P  (20 мс): косинусный VQ K=1536, d=32, EMA через one-hot·matmul, β=0.25, сброс мёртвых.
 R  (20 мс): FSQ [8,5,5,5]  — тембр/струна/громкость.
 C  (20 мс): FSQ 11 уровней на ±50 ц (шаг 10 ц) + вспомогательная регрессия центов.
 T_on (10 мс): FSQ [7,5] из mel-ветки (mel + поток) — только в этот кодировщик.
Декодер получает только квантованные значения (никаких непрерывных обходов).
Всё fp32, без RNN/scatter/FFT (DirectML).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as Fn

import features as F

CORE = F.N_BINS - 2 * F.MARGIN          # 258
BIG = 1e4


# ============================================================ квантователи
def round_ste(x):
    return x + (torch.round(x) - x).detach()


class FSQ(nn.Module):
    """Finite Scalar Quantization (Mentzer et al. 2023). Вход (..., len(levels)) -> квантованные значения в [-1,1]."""

    def __init__(self, levels):
        super().__init__()
        self.levels = list(levels)
        L = torch.tensor(self.levels, dtype=torch.float32)
        self.register_buffer('half_l', (L - 1) * (1 - 1e-3) / 2)
        self.register_buffer('offset', torch.where(L % 2 == 0, 0.5, 0.0))
        self.register_buffer('shift', torch.atanh(self.offset / self.half_l))
        self.register_buffer('half_w', torch.floor(L / 2))

    def bound(self, z):
        return torch.tanh(z + self.shift) * self.half_l - self.offset

    def forward(self, z):
        b = self.bound(z)
        q = round_ste(b)
        return q / self.half_w, b                # нормированные значения, непрерывная граница (для aux-лосса)

    def codes(self, qn):
        """Квантованные значения -> целые индексы уровней (для статистики)."""
        q = torch.round(qn * self.half_w) + self.half_w
        idx = torch.zeros(qn.shape[:-1], dtype=torch.long, device=qn.device)
        base = 1
        for i, L in enumerate(self.levels):
            idx = idx + q[..., i].long().clamp(0, L - 1) * base
            base *= L
        return idx


class CosineVQ(nn.Module):
    """Косинусный VQ с EMA (one-hot·matmul), маской активных кодов и сбросом мёртвых."""

    def __init__(self, k=1536, dim=32, decay=0.99, beta=0.25, dead_frac=1e-4, dead_window=2000):
        super().__init__()
        self.k, self.dim, self.decay, self.beta = k, dim, decay, beta
        self.dead_frac, self.dead_window = dead_frac, dead_window
        e = Fn.normalize(torch.randn(k, dim), dim=1)
        self.register_buffer('embedding', e)
        self.register_buffer('ema_sum', e.clone())
        self.register_buffer('ema_size', torch.ones(k))
        self.register_buffer('active', torch.ones(k))      # float 0/1 — DML-дружелюбно
        self.register_buffer('usage', torch.zeros(k))      # счётчик использования за окно
        self.register_buffer('usage_n', torch.zeros(()))
        self.register_buffer('ar', torch.arange(k))
        self.recent = None                                  # буфер свежих векторов энкодера (для сброса)

    @property
    def n_active(self):
        return int(self.active.sum().item())

    def onehot(self, idx):
        return (idx.unsqueeze(1) == self.ar.unsqueeze(0)).float()

    def assign(self, flat):
        """flat: нормированные (N,d) -> индексы ближайших активных (по косинусу)."""
        sim = flat @ self.embedding.t() - (1.0 - self.active).unsqueeze(0) * BIG
        return sim.argmax(1)

    def lookup(self, idx):
        return self.onehot(idx) @ self.embedding          # matmul вместо embedding — дружелюбно к DML

    def forward(self, z):
        """z: (B,T,d) -> q_st (нормированный), idx (B,T), commitment loss."""
        B, T, d = z.shape
        flat = Fn.normalize(z.reshape(-1, d), dim=1)
        idx = self.assign(flat.detach())
        oh = self.onehot(idx)
        q = oh @ self.embedding
        loss = self.beta * Fn.mse_loss(flat, q.detach())
        if self.training:
            with torch.no_grad():
                self._ema(flat.detach(), oh)
                self.recent = flat.detach()[torch.randperm(flat.size(0), device=flat.device)[:2048]]
        q_st = flat + (q - flat).detach()
        return q_st.view(B, T, d), idx.view(B, T), loss

    @torch.no_grad()
    def _ema(self, flat, oh):
        cnt = oh.sum(0)
        self.usage.add_(cnt)
        self.usage_n.add_(flat.size(0))
        self.ema_size.mul_(self.decay).add_(cnt, alpha=1 - self.decay)
        self.ema_sum.mul_(self.decay).add_(oh.t() @ flat, alpha=1 - self.decay)
        upd = Fn.normalize(self.ema_sum, dim=1)
        # коды без данных не трогаем (иначе нормировка шума); неактивные тоже
        m = ((self.ema_size > 1e-6).float() * self.active).unsqueeze(1)
        self.embedding.copy_(m * upd + (1 - m) * self.embedding)

    @torch.no_grad()
    def reset_dead(self):
        """Вызывать каждые dead_window шагов: активный код с долей < dead_frac -> свежий вектор энкодера."""
        if self.recent is None or self.usage_n.item() == 0:
            return 0
        frac = (self.usage / self.usage_n).cpu()
        act = self.active.cpu() > 0
        dead = torch.nonzero(act & (frac < self.dead_frac)).squeeze(1)
        self.usage.zero_(); self.usage_n.zero_()
        if dead.numel() == 0:
            return 0
        src = self.recent.cpu()
        pick = src[torch.randint(0, src.size(0), (dead.numel(),))]
        pick = Fn.normalize(pick + 0.01 * torch.randn_like(pick), dim=1)
        mean = float(self.ema_size.cpu()[act].mean())
        self.set_codes(dead.tolist(), pick, torch.full((dead.numel(),), mean))
        return int(dead.numel())

    # --- операции для адаптивного сокращения (на CPU-копиях, затем обратно)
    @torch.no_grad()
    def set_codes(self, slots, vecs, sizes, activate=True):
        dev = self.embedding.device
        e, s, es, a = (x.cpu().clone() for x in (self.embedding, self.ema_size, self.ema_sum, self.active))
        e[slots] = Fn.normalize(vecs.float(), dim=1)
        s[slots] = sizes.float()
        es[slots] = e[slots] * sizes.float().unsqueeze(1)
        if activate:
            a[slots] = 1.0
        for buf, v in ((self.embedding, e), (self.ema_size, s), (self.ema_sum, es), (self.active, a)):
            buf.copy_(v.to(dev))

    @torch.no_grad()
    def remove(self, codes):
        a, s = self.active.cpu().clone(), self.ema_size.cpu().clone()
        a[codes] = 0.0
        s[codes] = 0.0
        self.active.copy_(a.to(self.active.device))
        self.ema_size.copy_(s.to(self.ema_size.device))

    def perplexity(self, idx):
        cnt = torch.bincount(idx.reshape(-1).cpu(), minlength=self.k).float()
        p = cnt / cnt.sum()
        h = -(p[p > 0] * p[p > 0].log()).sum()
        return float(h.exp()), int((cnt > 0).sum())


class EuclidVQ(nn.Module):
    """Обычный (евклидов) VQ с EMA через one-hot·matmul — второй уровень residual VQ для P."""

    def __init__(self, k=384, dim=32, decay=0.99, beta=0.25, dead_frac=1e-4):
        super().__init__()
        self.k, self.dim, self.decay, self.beta, self.dead_frac = k, dim, decay, beta, dead_frac
        e = torch.randn(k, dim) * 0.01
        self.register_buffer('embedding', e)
        self.register_buffer('ema_sum', e.clone())
        self.register_buffer('ema_size', torch.ones(k))
        self.register_buffer('usage', torch.zeros(k))
        self.register_buffer('usage_n', torch.zeros(()))
        self.register_buffer('ar', torch.arange(k))
        self.register_buffer('inited', torch.zeros(()))
        self.recent = None

    def onehot(self, idx):
        return (idx.unsqueeze(1) == self.ar.unsqueeze(0)).float()

    def forward(self, r):
        B, T, d = r.shape
        flat = r.reshape(-1, d)
        if self.training and self.inited.item() == 0:      # инициализация остатками первого батча
            with torch.no_grad():
                pick = flat.detach()[torch.randint(0, flat.size(0), (self.k,), device=flat.device)]
                self.embedding.copy_(pick); self.ema_sum.copy_(pick); self.ema_size.fill_(1.0); self.inited.fill_(1.0)
        dist = (flat.detach() ** 2).sum(1, keepdim=True) - 2 * flat.detach() @ self.embedding.t() + (self.embedding ** 2).sum(1)
        idx = dist.argmin(1)
        oh = self.onehot(idx)
        q = oh @ self.embedding
        loss = self.beta * Fn.mse_loss(flat, q.detach())
        if self.training:
            with torch.no_grad():
                cnt = oh.sum(0)
                self.usage.add_(cnt); self.usage_n.add_(flat.size(0))
                self.ema_size.mul_(self.decay).add_(cnt, alpha=1 - self.decay)
                self.ema_sum.mul_(self.decay).add_(oh.t() @ flat.detach(), alpha=1 - self.decay)
                n = self.ema_size.sum()
                sm = (self.ema_size + 1e-5) / (n + self.k * 1e-5) * n
                self.embedding.copy_(self.ema_sum / sm.unsqueeze(1))
                self.recent = flat.detach()[torch.randperm(flat.size(0), device=flat.device)[:2048]]
        q_st = flat + (q - flat).detach()
        return q_st.view(B, T, d), idx.view(B, T), loss

    @torch.no_grad()
    def reset_dead(self):
        if self.recent is None or self.usage_n.item() == 0:
            return 0
        frac = (self.usage / self.usage_n).cpu()
        dead = torch.nonzero(frac < self.dead_frac).squeeze(1)
        self.usage.zero_(); self.usage_n.zero_()
        if dead.numel() == 0:
            return 0
        src = self.recent.cpu()
        pick = src[torch.randint(0, src.size(0), (dead.numel(),))]
        e, s, es = self.embedding.cpu().clone(), self.ema_size.cpu().clone(), self.ema_sum.cpu().clone()
        mean = float(s.mean())
        e[dead] = pick; s[dead] = mean; es[dead] = pick * mean
        dev = self.embedding.device
        self.embedding.copy_(e.to(dev)); self.ema_size.copy_(s.to(dev)); self.ema_sum.copy_(es.to(dev))
        return int(dead.numel())


# ============================================================ блоки
class ChanLN(nn.Module):
    """LayerNorm по каналам для (B,C,T) — без накопленных статистик (в отличие от BatchNorm)."""

    def __init__(self, c):
        super().__init__()
        self.ln = nn.LayerNorm(c)

    def forward(self, x):
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class TCNBlock(nn.Module):
    def __init__(self, c, dil, k=3, norm='bn'):
        super().__init__()
        N = nn.BatchNorm1d if norm == 'bn' else ChanLN
        self.c1 = nn.Conv1d(c, c, k, padding=dil * (k - 1) // 2, dilation=dil)
        self.n1 = N(c)
        self.c2 = nn.Conv1d(c, c, 1)
        self.n2 = N(c)

    def forward(self, x):                      # (B,C,T)
        h = Fn.gelu(self.n1(self.c1(x)))
        return x + self.n2(self.c2(h))


def tcn(c, dils, norm='bn'):
    return nn.Sequential(*[TCNBlock(c, d, norm=norm) for d in dils])


# ============================================================ VQ-VAE
class VQVAE(nn.Module):
    def __init__(self, width=192, n_blocks=4, k=1536, p_dim=32, ch2d=(16, 32, 32), tw=64,
                 r_levels=(8, 5, 5, 5), c_levels=(11,), t_levels=(7, 5), p_only_drop=0.3, onset_probe=False,
                 p_rate=20, p_levels=1, k2=384, jb_dim=0):
        super().__init__()
        W = width
        c1, c2, c3 = ch2d
        # HCQT (B,5,T,258) -> частота сжимается stride-2 сразу, время /2 -> 20 мс (p_rate=10: без сжатия времени)
        self.p_rate, self.p_levels = p_rate, p_levels
        ts = 2 if p_rate == 20 else 1
        self.front = nn.Sequential(
            nn.Conv2d(5, c1, 3, stride=(1, 2), padding=1), nn.BatchNorm2d(c1), nn.GELU(),     # F 129
            nn.Conv2d(c1, c2, 3, stride=(ts, 2), padding=1), nn.BatchNorm2d(c2), nn.GELU(),   # T/ts, F 65
            nn.Conv2d(c2, c3, 3, stride=(1, 2), padding=1), nn.BatchNorm2d(c3), nn.GELU())    # F 33
        self.proj = nn.Conv1d(c3 * 33, W, 1)
        # ens-JB: признаки Jukebox (PCA, 100 Гц) — доп. вход энкодера до VQ; нулевая инициализация (старт = исходная модель)
        self.jb_dim = jb_dim
        if jb_dim:
            self.jb_in = nn.Sequential(nn.LayerNorm(jb_dim), nn.Linear(jb_dim, W), nn.GELU(), nn.Linear(W, W))
            nn.init.zeros_(self.jb_in[-1].weight); nn.init.zeros_(self.jb_in[-1].bias)
        dils = [1, 2, 4, 8, 1, 2, 4, 8][:n_blocks]
        self.enc = tcn(W, dils)
        self.to_p = nn.Conv1d(W, p_dim, 1)
        self.to_r = nn.Conv1d(W, len(r_levels), 1)
        self.to_c = nn.Conv1d(W, 1, 1)
        # mel-ветка (mel+поток, 10 мс) -> T_on
        self.t_enc = nn.Sequential(nn.Conv1d(2 * F.N_MELS, tw, 5, padding=2), nn.GELU(), tcn(tw, [1, 2, 4]),
                                   nn.Conv1d(tw, len(t_levels), 1))
        self.vq = CosineVQ(k, p_dim)
        self.vq2 = EuclidVQ(k2, p_dim) if p_levels == 2 else None    # RVQ-P: второй уровень уточняет первый
        self.fsq_r, self.fsq_c, self.fsq_t = FSQ(r_levels), FSQ(c_levels), FSQ(t_levels)
        self.c_levels = c_levels[0]
        # декодер: [P|R|C|флаг] на 20 мс -> x2 по времени -> + T_on -> TCN -> VQT 258 + mel 64
        din = p_dim + len(r_levels) + 1 + 1
        self.dec_in = nn.Conv1d(din, W, 1)
        self.up = nn.ConvTranspose1d(W, W, 4, stride=2, padding=1) if p_rate == 20 else nn.Conv1d(W, W, 3, padding=1)
        self.dec_t = nn.Conv1d(len(t_levels), W, 1)
        self.dec = tcn(W, dils)
        self.out = nn.Conv1d(W, CORE + F.N_MELS, 1)
        # нотная проба только из P (вес 0.3), 20 мс
        self.probe = nn.Sequential(nn.Conv1d(p_dim, 128, 3, padding=1), nn.GELU(), nn.Conv1d(128, F.N_PITCH, 1))
        # онсетная проба на 10 мс: квантованные T_on + P (повторённый до 10 мс) -> онсеты 49 высот.
        # Высоту даёт P, время — T_on; проба учит T_on нести атаки (включая повторные ноты)
        self.on_probe = nn.Sequential(nn.Conv1d(len(t_levels) + p_dim, 128, 5, padding=2), nn.GELU(),
                                      nn.Conv1d(128, F.N_PITCH, 1)) if onset_probe else None
        self.p_only_drop = p_only_drop

    # ---- кодировщики
    def encode_main(self, h, jb=None):
        """h: (B,5,T,258) -> непрерывные z_p (B,T2,32), z_r (B,T2,4), z_c (B,T2,1). jb: (B,T,Dj) или None (нет признаков)."""
        x = self.front(h)                                  # (B,c3,T2,33)
        B, C, T2, Fq = x.shape
        x = x.permute(0, 1, 3, 2).reshape(B, C * Fq, T2)
        x = self.proj(x)
        if self.jb_dim and jb is not None:
            j = self.jb_in(jb[:, :T2].to(x.dtype)).transpose(1, 2)
            x = x + j if j.shape[2] == T2 else x + Fn.pad(j, (0, T2 - j.shape[2]))
        x = self.enc(x)
        return self.to_p(x).transpose(1, 2), self.to_r(x).transpose(1, 2), self.to_c(x).transpose(1, 2)

    def encode_t(self, melflux):
        return self.t_enc(melflux).transpose(1, 2)        # (B,T,2)

    def quantize(self, zp, zr, zc, zt):
        qp, idx, commit = self.vq(zp)
        idx2 = None
        if self.vq2 is not None:
            # остаток после первого (косинусного) уровня; итоговый P = q1 + q2 (оба через STE)
            r = Fn.normalize(zp, dim=-1) - qp.detach()
            q2, idx2, c2 = self.vq2(r)
            qp = qp + q2
            commit = commit + c2
        qr, _ = self.fsq_r(zr)
        qc, bc = self.fsq_c(zc)
        qt, _ = self.fsq_t(zt)
        return dict(qp=qp, idx=idx, idx2=idx2, commit=commit, qr=qr, qc=qc, bc=bc, qt=qt)

    def decode(self, qp, qr, qc, qt, p_only=None):
        """p_only: (B,) float 0/1 — у этих примеров R/C/T обнулены (декодер только из P)."""
        if p_only is None:
            p_only = torch.zeros(qp.size(0), device=qp.device)
        keep = (1 - p_only).view(-1, 1, 1)
        flag = p_only.view(-1, 1, 1).expand(-1, qp.size(1), 1)
        x = torch.cat([qp, qr * keep, qc * keep, flag], -1).transpose(1, 2)
        x = self.up(Fn.gelu(self.dec_in(x)))              # (B,W,T)
        T = qt.size(1)
        x = x[..., :T] + self.dec_t((qt * keep).transpose(1, 2))
        y = self.out(self.dec(x))                          # (B,258+64,T)
        return y[:, :CORE].transpose(1, 2), y[:, CORE:].transpose(1, 2)

    def cents_of(self, bc):
        """непрерывная граница FSQ C -> центы (±50)."""
        return bc[..., 0] * (100.0 / (self.c_levels - 1))

    def forward(self, h, melflux, drop=True):
        zp, zr, zc = self.encode_main(h)
        zt = self.encode_t(melflux)
        q = self.quantize(zp, zr, zc, zt)
        p_only = None
        if drop and self.training:
            p_only = (torch.rand(h.size(0), device=h.device) < self.p_only_drop).float()
        rv, rm = self.decode(q['qp'], q['qr'], q['qc'], q['qt'], p_only)
        q.update(rec_vqt=rv, rec_mel=rm, zp=zp, probe=self.probe(q['qp'].transpose(1, 2)).transpose(1, 2))
        if self.on_probe is not None:
            T = q['qt'].size(1)
            f = -(-T // q['qp'].size(1))
            x = torch.cat([q['qt'], q['qp'].repeat_interleave(f, dim=1)[:, :T]], -1)
            q['on_probe'] = self.on_probe(x.transpose(1, 2)).transpose(1, 2)
        return q


# ============================================================ эталон без квантования (B)
class NoQuant(nn.Module):
    """Та же архитектура, но P/R/C/T не квантуются (только для эталона B)."""

    def __init__(self, base: VQVAE):
        super().__init__()
        self.m = base

    def forward(self, h, melflux, drop=True):
        m = self.m
        zp, zr, zc = m.encode_main(h)
        zt = m.encode_t(melflux)
        qp = Fn.normalize(zp, dim=-1)
        qr, qc, qt = m.fsq_r.bound(zr) / m.fsq_r.half_w, m.fsq_c.bound(zc) / m.fsq_c.half_w, m.fsq_t.bound(zt) / m.fsq_t.half_w
        p_only = (torch.rand(h.size(0), device=h.device) < m.p_only_drop).float() if (drop and self.training) else None
        rv, rm = m.decode(qp, qr, qc, qt, p_only)
        return dict(qp=qp, qr=qr, qc=qc, bc=m.fsq_c.bound(zc), qt=qt, idx=None, commit=torch.zeros((), device=h.device),
                    rec_vqt=rv, rec_mel=rm, zp=zp, probe=m.probe(qp.transpose(1, 2)).transpose(1, 2))


def n_params(m):
    return sum(p.numel() for p in m.parameters())
