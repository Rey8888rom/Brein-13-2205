# -*- coding: utf-8 -*-
"""
ЛАБОРАТОРИЯ МОЗГА 2: живой кусок мозга со связями, карта памяти, бесконечные блоки,
зрение + язык + слух (звук превращается в картинку).

Окна:
  «Мозг»  - сверху живой мозг (нейроны, связи, сигналы), ниже такой же мозг-КАРТА памяти:
            где лежит каждая картинка, текст, звук и сколько места осталось.
            Мышкой: выделить, двигать, копировать, удалить, связать ветки, отменить.
  «Пульт» - вкладки: Учить, Звук, Блоки, Память, Авторежим. Внизу журнал.

Как работает память (упрощённо):
  * у образа (картинки, текста, звука) есть свой «участок» - компактная группа нейронов;
  * связи внутри участка усиливаются (правило Хебба);
  * чтобы узнать, мозгу показывают образ (или кусок образа), он «договаривает» остальное;
  * когда новый образ нельзя запомнить, не испортив старые, блок ЗАПОЛНЕН: его сохраняют
    и начинают новый. Блоков может быть сколько угодно, к любому можно вернуться.

Это учебная модель, а не настоящий мозг.

Запуск:   pip install numpy pillow
          (по желанию)  pip install sounddevice soundfile
          python brain_lab2.py
"""
import os
import re
import io
import sys
import json
import time
import math
import wave
import zlib
import shutil
import threading
from collections import OrderedDict
import logging

logging.basicConfig(
    level=os.environ.get("BRAIN_LAB2_LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("brain_lab2")

import numpy as np
from PIL import Image, ImageDraw, ImageOps

try:
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    from PIL import ImageTk
except Exception:                      # tkinter не установлен
    tk = None

try:
    import sounddevice as sd           # запись с микрофона и воспроизведение
except Exception:                      # нет библиотеки или нет PortAudio
    sd = None

try:
    import soundfile as sf             # чтение flac / ogg / mp3
except Exception:
    sf = None

# ============================== НАСТРОЙКИ ==============================
SIDE = 20                          # вход каждой зоны: картинка 20 x 20
D = SIDE * SIDE                    # 400 нейронов в зоне
VIS, TXT, AUD = 0, 1, 2            # зоны: зрение, язык, слух
AREA_TITLE = ["ЗРЕНИЕ", "ЯЗЫК", "СЛУХ"]
AREA_WORD = ["картинка", "текст", "звук"]
AREA_WORD_PL = ["картинок", "текстов", "звуков"]
AREA_X0 = [0.0, 1.15, 2.30]        # где зона начинается в «мировых» координатах
WORLD_W, WORLD_H = 3.3, 1.5
NMAX = 1800                        # максимум нейронов в блоке (с копиями)
R_LINK = 0.70                      # дальность связи между соседями
Z_SCALE = 0.15                     # насколько глубина влияет на расстояние
CABLES = 3                         # длинных связей на нейрон
ASSEMBLY = 0.30                    # какую долю зоны занимает один участок образа
CAP_NOMINAL = 16                   # ожидаемая ёмкость зоны (для шкалы заполнения)
PROBE = 0.5                        # какую долю образа показываем при проверке здоровья памяти
Q_NEW = 0.80                       # новый образ должен вспоминаться не хуже
Q_OLD = 0.70                       # старые образы не должны упасть ниже этого
SEEN_BY_AREA = [0.60, 0.58, 0.85]   # выше этого при проверке = «видел» (картинка, текст, звук)
RECALL_FRACS = (1.0,)
CONS_TOL = 0.75                    # сколько не совпадает с показанным, допускаем (пропавшее слово)
DUP = 0.85                         # выше этого образ считается уже выученным
UNDO_MAX = 10
MAX_PICS_PER_SOUND = 4             # сколько «картинок» максимум на один звук
THUMB = 48


# ============================== КОДИРОВАНИЕ ==============================
_rcache = {}


def feat_vec(f):
    v = _rcache.get(f)
    if v is None:
        rng = np.random.default_rng(zlib.crc32(f.encode("utf-8")))
        v = rng.integers(0, 2, D) * 2.0 - 1.0
        _rcache[f] = v
    return v


def tokens(text):
    return re.findall(r"\w+", text.lower())


def encode_text(text):
    """Текст -> D значений +1/-1. Каждое слово и каждая тройка букв вносят свой «отпечаток»."""
    t = " " + re.sub(r"\s+", " ", text.lower().strip()) + " "
    feats = [t[i:i + 3] for i in range(len(t) - 2)] + ["#" + w for w in t.split()]
    s = np.zeros(D)
    for f in feats:
        s += feat_vec(f)
    x = np.where(s > 0, 1.0, -1.0)
    tie = s == 0
    x[tie] = feat_vec("#tie")[tie]
    return x.astype(np.float32)


def encode_image_pil(img):
    img = ImageOps.exif_transpose(img).convert("L")
    a = np.asarray(img.resize((SIDE + 1, SIDE), Image.LANCZOS), dtype=np.float32)
    x = np.where(a[:, :-1] > a[:, 1:], 1.0, -1.0).reshape(-1).astype(np.float32)
    thumb = np.asarray(img.resize((THUMB, THUMB), Image.LANCZOS), dtype=np.uint8)
    return x, thumb


def encode_image(path):
    with Image.open(path) as im:
        im.load()
        return encode_image_pil(im)


def kappa(po, p1a, p1b):
    """Совпадение сверх случайного. po - доля совпавших клеток, p1a и p1b - доли «горящих» в каждом образе.
    Если почти всё «не горит» (как в звуке), обычное совпадение завышено; это учитывает фон."""
    pe = p1a * p1b + (1.0 - p1a) * (1.0 - p1b)
    return (po - pe) / np.maximum(1.0 - pe, 1e-3)


# ============================== ТКАНЬ МОЗГА (ОДИН БЛОК) ==============================
class Tissue:
    """Один блок мозга: нейроны в пространстве, связи, участки образов."""

    def __init__(self, seed=None, fresh=True):
        self.rng = np.random.default_rng(seed)
        self.pos = np.zeros((NMAX, 2), np.float32)
        self.z = np.zeros(NMAX, np.float32)
        self.area = -np.ones(NMAX, np.int8)
        self.feat = np.zeros(NMAX, np.int16)
        self.alive = np.zeros(NMAX, bool)
        self.W = np.zeros((NMAX, NMAX), np.float32)        # сила связей (синапсы)
        self.cable = np.zeros((NMAX, NMAX), bool)          # длинные связи
        self.M = np.zeros((NMAX, NMAX), bool)              # кто с кем сейчас в контакте
        self.n = 0
        self.eng = OrderedDict()                           # eid -> {"x","area","mask","item"}
        self.items = []                                    # образы (картинка/текст/звук)
        self.next_eid = 1
        self.next_iid = 1
        self.cap_est = [CAP_NOMINAL] * 3
        self.full = [False] * 3
        self.load = np.zeros(NMAX, np.int16)               # сколько участков использует нейрон
        self._We = None
        self.created = time.time()
        if fresh:
            self._build()

    # ---------- построение ----------
    def _build(self):
        r = self.rng
        k = 0
        perm = np.random.default_rng(777).permutation(D)       # какой нейрон «слушает» какой пиксель образа
        for a in range(3):
            for f in range(D):
                row, col = divmod(f, SIDE)
                jx, jy = r.uniform(-0.38, 0.38, 2)
                self.pos[k] = (AREA_X0[a] + (col + 0.5 + jx) / SIDE, (row + 0.5 + jy) / SIDE * WORLD_H)
                self.z[k] = r.random()
                self.area[k] = a
                self.feat[k] = perm[f]
                self.alive[k] = True
                k += 1
        self.n = k
        for a in range(3):
            ids = np.where(self.area[:self.n] == a)[0]
            for i in ids:
                for j in r.choice(ids, CABLES, replace=False):
                    if i != j:
                        self.cable[i, j] = self.cable[j, i] = True
        self.update_geometry(noise=False)

    # ---------- геометрия и связи ----------
    def update_geometry(self, noise=True):
        """Пересчитать, кто с кем в контакте. Возвращает число НОВЫХ контактов."""
        n = self.n
        P = self.pos[:n]
        Z = self.z[:n] * Z_SCALE
        dx = P[:, 0:1] - P[:, 0][None, :]
        d2 = dx * dx
        dy = P[:, 1:2] - P[:, 1][None, :]
        d2 += dy * dy
        dz = Z[:, None] - Z[None, :]
        d2 += dz * dz
        Mn = (d2 < R_LINK ** 2) | self.cable[:n, :n]
        al = self.alive[:n]
        Mn &= al[:, None] & al[None, :]
        np.fill_diagonal(Mn, False)
        new = Mn & ~self.M[:n, :n] & (self.W[:n, :n] == 0)
        cnt = int(np.triu(new, 1).sum())
        if noise and cnt:
            sig = 0.3 * math.sqrt(max(1.0, len(self.eng) / 2.0))
            nz = self.rng.normal(0, sig, (n, n)).astype(np.float32)
            nz = np.triu(nz, 1)
            nz = nz + nz.T
            view = self.W[:n, :n]
            view[new] = nz[new]
        self.M[:n, :n] = Mn
        self._We = None
        return cnt

    def We(self):
        if self._We is None:
            n = self.n
            self._We = (self.W[:n, :n] * self.M[:n, :n]).astype(np.float32)
        return self._We

    def touch(self):
        self._We = None

    def recompute_load(self):
        self.load[:] = 0
        for en in self.eng.values():
            self.load += (en["mask"] & self.alive).astype(np.int16)

    # ---------- сигналы ----------
    def stim(self, x, area, frac=1.0):
        """Какие нейроны зоны получают сигнал от образа x (frac - какую долю образа показываем)."""
        n = self.n
        s = np.zeros(n, np.float32)
        idx = np.nonzero(self.alive[:n] & (self.area[:n] == area))[0]
        v = np.asarray(x, np.float32)[self.feat[idx]]
        if frac < 0.999:
            keep = ((self.feat[idx].astype(np.int64) * 2654435761) % 100) < frac * 100
            v = np.where(keep, v, 0.0)
        s[idx] = v
        return s

    def settle_batch(self, S0, T=14, traj=False):
        """Нейроны «переговариваются», пока картина не устоится (сразу для нескольких образов)."""
        We = self.We()
        S = np.array(S0, np.float32)
        tr = [S[:, 0].copy()] if traj else None
        for _ in range(T):
            Sn = np.sign(We @ S)
            if np.array_equal(Sn, S):
                break
            S = Sn
            if traj:
                tr.append(S[:, 0].copy())
        return S, tr

    # ---------- узнавание ----------
    def area_eids(self, area):
        return [e for e, en in self.eng.items() if en["area"] == area]

    def _recall_once(self, xs, area, frac, traj, ids):
        E = len(xs)
        n = self.n
        C = np.stack([self.stim(x, area, frac) for x in xs], axis=1)
        S, tr = self.settle_batch(C, traj=traj)
        al = self.alive[:n]
        Mk = np.array([self.eng[e]["mask"][:n] & al for e in ids], np.float32)
        Pt = np.array([self.eng[e]["x"][self.feat[:n]] for e in ids], np.float32) * Mk
        k = np.maximum(Mk.sum(1), 1.0)
        on_e = (Pt > 0).sum(1) / k                                     # доля «горящих» у выученного
        po = 0.5 + 0.5 * (Pt @ S) / k[:, None]
        p1s = (Mk @ (S > 0).astype(np.float32)) / k[:, None]
        rec = kappa(po, on_e[:, None], p1s)                            # совпало ли с тем, что выучено
        cued = (C != 0).astype(np.float32)
        den = np.maximum(Mk @ cued, 1.0)
        po2 = 0.5 + 0.5 * (Mk @ (C * S)) / den
        p1c = (Mk @ (C > 0).astype(np.float32)) / den
        p1s2 = (Mk @ ((S > 0) & (C != 0)).astype(np.float32)) / den
        cons = kappa(po2, p1c, p1s2)                                   # не уехал ли мозг от показанного
        fam = np.clip(np.minimum(rec, cons / CONS_TOL), 0.0, 1.0)
        return fam, rec, cons, S, C, tr

    def recall_many(self, xs, area, frac=1.0, traj=False):
        """Показываем мозгу образы xs (или их часть). Возвращает список результатов и состояния.
        Мозг пробует показать образ целиком и урезанным (так лучше переносится «пропало слово»)."""
        E = len(xs)
        ids = self.area_eids(area)
        if not ids:
            n = self.n
            S = np.zeros((n, E), np.float32)
            C = np.stack([self.stim(x, area, frac) for x in xs], axis=1)
            return [dict(fam=0.0, eid=None, rec=0.0, cons=0.0) for _ in range(E)], S, C, None
        fracs = [frac] if frac < 0.999 else list(RECALL_FRACS)
        best = None
        for i, fr in enumerate(fracs):
            fam, rec, cons, S, C, tr = self._recall_once(xs, area, fr, traj and i == 0, ids)
            if best is None:
                best = (fam, rec, cons, S, C, tr)
            else:
                better = fam.max(0) > best[0].max(0)
                for q in np.nonzero(better)[0]:
                    best[0][:, q] = fam[:, q]
                    best[1][:, q] = rec[:, q]
                    best[2][:, q] = cons[:, q]
                    best[3][:, q] = S[:, q]
        fam, rec, cons, S, C, tr = best
        top = fam.argmax(axis=0)
        out = []
        for q in range(E):
            b = int(top[q])
            out.append(dict(fam=float(fam[b, q]), eid=ids[b], rec=float(rec[b, q]), cons=float(cons[b, q])))
        return out, S, C, tr

    def quality(self, eids, frac=None):
        """Как хорошо мозг вспоминает каждый участок: по целому образу и по его части (0..1, берём худшее)."""
        fracs = (1.0, PROBE) if frac is None else (frac,)
        out = {}
        n = self.n
        for a in range(3):
            ids = [e for e in eids if self.eng[e]["area"] == a]
            if not ids:
                continue
            for fr in fracs:
                C = np.stack([self.stim(self.eng[e]["x"], a, fr) for e in ids], axis=1)
                S, _ = self.settle_batch(C)
                for q, e in enumerate(ids):
                    m = self.eng[e]["mask"][:n] & self.alive[:n]
                    k = int(m.sum())
                    v = 0.0
                    if k:
                        px = self.eng[e]["x"][self.feat[:n]][m]
                        po = 0.5 + 0.5 * float(px @ S[m, q]) / k
                        v = float(np.clip(kappa(po, float((px > 0).mean()), float((S[m, q] > 0).mean())), 0.0, 1.0))
                    out[e] = min(out.get(e, 1.0), v)
        return out

    def item_quality(self, frac=None):
        """Качество памяти каждого образа (среднее по его участкам): список по порядку self.items."""
        allids = [e for it in self.items for e in it["eids"] if e in self.eng]
        q = self.quality(allids, frac) if allids else {}
        res = []
        for it in self.items:
            v = [q[e] for e in it["eids"] if e in q]
            res.append(float(np.mean(v)) if v else 0.0)
        return res

    # ---------- запоминание ----------
    def choose_assembly(self, area):
        """Выбрать участок: компактная группа нейронов там, где меньше всего занято."""
        n = self.n
        ids = np.nonzero(self.alive[:n] & (self.area[:n] == area))[0]
        m = len(ids)
        if m < 24:
            return None
        k = max(12, int(round(ASSEMBLY * m)))
        P = self.pos[ids]
        cand = self.rng.choice(m, min(m, 40), replace=False)
        best, best_score = None, 1e18
        for c in cand:
            d2 = ((P - P[c]) ** 2).sum(1)
            near = np.argpartition(d2, k - 1)[:k]
            score = float(self.load[ids[near]].mean()) + self.rng.random() * 0.02
            if score < best_score:
                best_score, best = score, near
        mask = np.zeros(NMAX, bool)
        mask[ids[best]] = True
        return mask

    def _learn_engram(self, x, area, mask):
        idx = np.nonzero(mask[:self.n])[0]
        s = self.stim(x, area)[idx]
        ix = np.ix_(idx, idx)
        self.W[ix] += (np.outer(s, s) * self.M[ix]).astype(np.float32)
        self._We = None

    def _add_engram(self, x, area, mask, item_id):
        eid = self.next_eid
        self.next_eid += 1
        self.eng[eid] = {"x": np.asarray(x, np.float32).copy(), "area": area, "mask": mask, "item": item_id}
        self.load += mask.astype(np.int16)
        return eid

    def _drop_engram(self, eid):
        en = self.eng.pop(eid, None)
        if en is None:
            return
        idx = np.nonzero(en["mask"][:self.n])[0]
        s = self.stim(en["x"], en["area"])[idx]
        ix = np.ix_(idx, idx)
        self.W[ix] -= (np.outer(s, s) * self.M[ix]).astype(np.float32)
        self.load -= en["mask"].astype(np.int16)
        self._We = None

    def learn_item(self, kind, area, label, xs, tries=4, **extra):
        """Пробует запомнить образ (xs - один или несколько векторов).
        Участок выбирается случайно, поэтому при неудаче пробуем ещё несколько раз.
        Возвращает (True, {...}) или (False, {"reason": ...}), если место закончилось."""
        old = self.area_eids(area)
        q_before = self.quality(old) if old else {}
        iid = self.next_iid
        why = ""
        for _ in range(tries):
            new = []
            for x in xs:
                mask = self.choose_assembly(area)
                if mask is None:
                    for e in new:
                        self._drop_engram(e)
                    return False, {"reason": "в зоне почти не осталось живых нейронов"}
                self._learn_engram(x, area, mask)
                new.append(self._add_engram(x, area, mask, iid))
            q_after = self.quality(old + new)
            qn = [q_after[e] for e in new]
            hurt = [e for e in old if q_after[e] < Q_OLD and q_after[e] < q_before.get(e, 1.0) - 0.03]
            if min(qn) >= Q_NEW and not hurt:
                item = {"id": iid, "kind": kind, "area": area, "label": label, "eids": new, "t": time.time()}
                item.update(extra)
                self.items.append(item)
                self.next_iid += 1
                n_eng = len(self.area_eids(area))
                self.cap_est[area] = max(self.cap_est[area], n_eng)
                return True, {"item": item, "q_new": float(np.mean(qn)),
                              "q_old": float(min([q_after[e] for e in old], default=1.0))}
            why = ("новый образ вспоминается плохо (%d%%)" % round(100 * min(qn))) if min(qn) < Q_NEW \
                else "учёба испортила бы старые образы"
            for e in new:
                self._drop_engram(e)
        self.full[area] = True
        self.cap_est[area] = max(1, len(self.area_eids(area)))
        return False, {"reason": why}

    def forget_item(self, iid):
        it = next((i for i in self.items if i["id"] == iid), None)
        if it is None:
            return None
        for e in list(it["eids"]):
            self._drop_engram(e)
        self.items.remove(it)
        self.full[it["area"]] = False
        return it

    def find_item(self, iid):
        return next((i for i in self.items if i["id"] == iid), None)

    # ---------- статистика ----------
    def counts(self):
        n = self.n
        a = self.alive[:n]
        per = [int((a & (self.area[:n] == k)).sum()) for k in range(3)]
        return per, int(np.triu(self.M[:n, :n], 1).sum())

    def area_stats(self, area):
        n_items = sum(1 for i in self.items if i["area"] == area)
        n_eng = len(self.area_eids(area))
        cap = max(self.cap_est[area], 1)
        fill = 1.0 if self.full[area] else min(1.0, n_eng / cap)
        return dict(items=n_items, engrams=n_eng, cap=cap, fill=fill, full=self.full[area])

    # ---------- вмешательства ----------
    def delete(self, sel):
        sel = np.asarray(sel, int)
        self.alive[sel] = False
        self.W[sel, :] = 0
        self.W[:, sel] = 0
        self.cable[sel, :] = False
        self.cable[:, sel] = False
        for en in self.eng.values():
            en["mask"][sel] = False
        self.recompute_load()
        self.update_geometry(noise=False)

    def copy(self, sel):
        old = np.asarray(sel, int)
        k = len(old)
        n0 = self.n
        if n0 + k > NMAX:
            return None
        new = np.arange(n0, n0 + k)
        self.pos[new] = self.pos[old] + np.array([0.05, 0.05], np.float32)
        self.pos[new, 0] = np.clip(self.pos[new, 0], 0.0, WORLD_W)
        self.pos[new, 1] = np.clip(self.pos[new, 1], 0.0, WORLD_H)
        self.z[new] = np.clip(self.z[old] + 0.1, 0, 1)
        self.feat[new] = self.feat[old]
        self.area[new] = self.area[old]
        self.alive[new] = True
        W = self.W
        W[new, :n0] = W[old, :n0]
        W[:n0, new] = W[:n0, old]
        W[np.ix_(new, new)] = W[np.ix_(old, old)]
        W[np.ix_(new, old)] = 0
        W[np.ix_(old, new)] = 0
        self.cable[new, :n0] = self.cable[old, :n0]
        self.cable[:n0, new] = self.cable[:n0, old]
        self.cable[np.ix_(new, new)] = self.cable[np.ix_(old, old)]
        for en in self.eng.values():
            en["mask"][new] = en["mask"][old]
        self.n = n0 + k
        self.recompute_load()
        cnt = self.update_geometry(noise=True)
        return new, cnt

    def connect(self, A, B, p=0.12):
        made = 0
        for a in A:
            for b in B:
                if a != b and self.alive[a] and self.alive[b] and self.rng.random() < p:
                    self.cable[a, b] = self.cable[b, a] = True
                    made += 1
        cnt = self.update_geometry(noise=True)
        return made, cnt

    # ---------- снимки (для отмены) ----------
    def snapshot(self):
        n = self.n
        return dict(
            n=n, pos=self.pos[:n].copy(), z=self.z[:n].copy(), area=self.area[:n].copy(),
            feat=self.feat[:n].copy(), alive=self.alive[:n].copy(), W=self.W[:n, :n].copy(),
            cable=self.cable[:n, :n].copy(),
            eng={e: {"x": en["x"], "area": en["area"], "item": en["item"], "mask": en["mask"].copy()}
                 for e, en in self.eng.items()},
            items=[dict(i, eids=list(i["eids"])) for i in self.items],
            next_eid=self.next_eid, next_iid=self.next_iid,
            cap_est=list(self.cap_est), full=list(self.full))

    def restore(self, s):
        n = s["n"]
        self.pos[:] = 0
        self.z[:] = 0
        self.area[:] = -1
        self.feat[:] = 0
        self.alive[:] = False
        self.W[:] = 0
        self.cable[:] = False
        self.M[:] = False
        self.n = n
        self.pos[:n], self.z[:n], self.area[:n] = s["pos"], s["z"], s["area"]
        self.feat[:n], self.alive[:n] = s["feat"], s["alive"]
        self.W[:n, :n], self.cable[:n, :n] = s["W"], s["cable"]
        self.eng = OrderedDict((e, {"x": en["x"], "area": en["area"], "item": en["item"], "mask": en["mask"].copy()})
                               for e, en in s["eng"].items())
        self.items = [dict(i, eids=list(i["eids"])) for i in s["items"]]
        self.next_eid, self.next_iid = s["next_eid"], s["next_iid"]
        self.cap_est, self.full = list(s["cap_est"]), list(s["full"])
        self.recompute_load()
        self.update_geometry(noise=False)
# ============================== БЛОКИ ПАМЯТИ (БЕСКОНЕЧНЫЕ) ==============================
DATA_DIR_NAME = "brain_lab2_data"
DATA_FORMAT_VERSION = 2
BLOCK_FORMAT_VERSION = 2


def _backup_file(path):
    """Keep the last valid copy of a metadata or block file."""
    if os.path.isfile(path):
        backup = path + ".bak"
        shutil.copy2(path, backup)


def _pack_item(it, arrays, prefix):
    """Образ -> словарь для json; большие массивы кладём в arrays (npz)."""
    out = {}
    for k, v in it.items():
        if isinstance(v, np.ndarray):
            arrays["%s_%s" % (prefix, k)] = v
            out[k] = {"__nd__": "%s_%s" % (prefix, k)}
        elif isinstance(v, list) and v and isinstance(v[0], np.ndarray):
            names = []
            for j, a in enumerate(v):
                nm = "%s_%s_%d" % (prefix, k, j)
                arrays[nm] = a
                names.append(nm)
            out[k] = {"__nl__": names}
        elif isinstance(v, (np.integer,)):
            out[k] = int(v)
        elif isinstance(v, (np.floating,)):
            out[k] = float(v)
        else:
            out[k] = v
    return out


def _unpack_item(d, z):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict) and "__nd__" in v:
            out[k] = z[v["__nd__"]]
        elif isinstance(v, dict) and "__nl__" in v:
            out[k] = [z[nm] for nm in v["__nl__"]]
        else:
            out[k] = v
    return out


def save_tissue(t, path):
    """Сохраняет один блок. Сначала во временный файл (имя заканчивается на .tmp.npz), потом переименование."""
    n = t.n
    arrays = {}
    arrays["pos"], arrays["z"], arrays["area"] = t.pos[:n], t.z[:n], t.area[:n]
    arrays["feat"], arrays["alive"] = t.feat[:n], t.alive[:n]
    wi, wj = np.nonzero(t.W[:n, :n])
    arrays["w_i"], arrays["w_j"] = wi.astype(np.int32), wj.astype(np.int32)
    arrays["w_v"] = t.W[wi, wj].astype(np.float32)
    ci, cj = np.nonzero(np.triu(t.cable[:n, :n], 1))
    arrays["c_i"], arrays["c_j"] = ci.astype(np.int32), cj.astype(np.int32)
    eids = list(t.eng.keys())
    if eids:
        arrays["e_x"] = np.stack([t.eng[e]["x"] for e in eids]).astype(np.int8)
        arrays["e_mask"] = np.packbits(np.stack([t.eng[e]["mask"][:n] for e in eids]), axis=1)
    meta = dict(
        format=BLOCK_FORMAT_VERSION, n=n, eids=eids,
        e_area=[t.eng[e]["area"] for e in eids], e_item=[t.eng[e]["item"] for e in eids],
        next_eid=t.next_eid, next_iid=t.next_iid, cap_est=t.cap_est, full=[bool(f) for f in t.full],
        created=t.created, items=[_pack_item(it, arrays, "it%d" % it["id"]) for it in t.items])
    arrays["meta"] = np.frombuffer(json.dumps(meta, ensure_ascii=False).encode("utf-8"), np.uint8)
    tmp = path[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    _backup_file(path)
    os.replace(tmp, path)


def load_tissue(path):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(bytes(z["meta"]).decode("utf-8"))
        version = int(meta.get("format", 1))
        if version > BLOCK_FORMAT_VERSION:
            raise ValueError("формат блока версии %d не поддерживается (максимум %d)"
                             % (version, BLOCK_FORMAT_VERSION))
        t = Tissue(fresh=False)
        n = meta["n"]
        t.n = n
        t.pos[:n], t.z[:n], t.area[:n] = z["pos"], z["z"], z["area"]
        t.feat[:n], t.alive[:n] = z["feat"], z["alive"]
        t.W[z["w_i"], z["w_j"]] = z["w_v"]
        t.cable[z["c_i"], z["c_j"]] = True
        t.cable[z["c_j"], z["c_i"]] = True
        t.eng = OrderedDict()
        if meta["eids"]:
            X = z["e_x"].astype(np.float32)
            Mk = np.unpackbits(z["e_mask"], axis=1)[:, :n].astype(bool)
            for k, e in enumerate(meta["eids"]):
                mask = np.zeros(NMAX, bool)
                mask[:n] = Mk[k]
                t.eng[int(e)] = {"x": X[k], "area": meta["e_area"][k], "mask": mask, "item": meta["e_item"][k]}
        t.items = [_unpack_item(d, z) for d in meta["items"]]
        t.next_eid, t.next_iid = meta["next_eid"], meta["next_iid"]
        t.cap_est, t.full = list(meta["cap_est"]), list(meta["full"])
        t.created = meta.get("created", time.time())
        t.recompute_load()
        t.update_geometry(noise=False)
        return t


class BlockStore:
    """Папка с блоками памяти. Блоков сколько угодно. Для поиска по ВСЕМ блокам есть лёгкий указатель
    (отпечатки образов), так что не нужно открывать каждый блок целиком."""

    def __init__(self, folder):
        self.folder = folder
        os.makedirs(folder, exist_ok=True)
        self.meta_path = os.path.join(folder, "blocks.json")
        self.index_path = os.path.join(folder, "index.npz")
        self.blocks = []                   # [{id,name,file,created,saved,counts,full}]
        self.current_id = None
        self.t = None                      # открытый сейчас блок
        self.dirty = False
        self.cache = OrderedDict()         # id -> Tissue (недавно открытые, только для чтения)
        self.idx_x = np.zeros((0, D), np.int8)
        self.idx_info = []                 # [(block_id, iid, area, label)]
        self.settings = {"autosave": True, "autoswitch": True}
        self.load_meta()

    # ---------- метаданные ----------
    def load_meta(self):
        if not os.path.isfile(self.meta_path):
            self.blocks, self.current_id = [], None
        else:
            try:
                with open(self.meta_path, "r", encoding="utf-8") as f:
                    m = json.load(f)
                self.blocks = m.get("blocks", [])
                self.current_id = m.get("current")
                self.settings.update(m.get("settings", {}))
            except (json.JSONDecodeError, OSError) as exc:
                logger.error("Не удалось прочитать blocks.json: %s", exc)
                backup = self.meta_path + ".bak"
                if os.path.isfile(backup):
                    try:
                        with open(backup, "r", encoding="utf-8") as f:
                            m = json.load(f)
                        self.blocks = m.get("blocks", [])
                        self.current_id = m.get("current")
                        self.settings.update(m.get("settings", {}))
                        logger.warning("Метаданные восстановлены из резервной копии")
                    except (json.JSONDecodeError, OSError):
                        self.blocks, self.current_id = [], None
                else:
                    self.blocks, self.current_id = [], None
        self.blocks = [b for b in self.blocks if os.path.exists(os.path.join(self.folder, b["file"]))] \
            if self.blocks else []
        try:
            z = np.load(self.index_path, allow_pickle=False)
            self.idx_x = z["x"]
            self.idx_info = [tuple(r) for r in json.loads(bytes(z["info"]).decode("utf-8"))]
        except Exception:
            self.idx_x = np.zeros((0, D), np.int8)
            self.idx_info = []

    def save_meta(self):
        tmp = self.meta_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"format": DATA_FORMAT_VERSION, "blocks": self.blocks,
                       "current": self.current_id, "settings": self.settings}, f,
                      ensure_ascii=False, indent=1)
        _backup_file(self.meta_path)
        os.replace(tmp, self.meta_path)
        tmp = self.index_path[:-4] + ".tmp.npz"
        np.savez_compressed(tmp, x=self.idx_x,
                            info=np.frombuffer(json.dumps(self.idx_info, ensure_ascii=False).encode("utf-8"), np.uint8))
        _backup_file(self.index_path)
        os.replace(tmp, self.index_path)

    def info(self, bid):
        return next((b for b in self.blocks if b["id"] == bid), None)

    # ---------- работа с блоками ----------
    def _summary(self, t):
        return {"counts": [t.area_stats(a)["items"] for a in range(3)],
                "full": [bool(f) for f in t.full], "neurons": int(t.alive[:t.n].sum())}

    def _reindex(self, bid, t):
        keep = [i for i, r in enumerate(self.idx_info) if r[0] != bid]
        self.idx_x = self.idx_x[keep] if len(keep) else np.zeros((0, D), np.int8)
        self.idx_info = [self.idx_info[i] for i in keep]
        rows, infos = [], []
        for it in t.items:
            for e in it["eids"]:
                if e in t.eng:
                    rows.append(t.eng[e]["x"].astype(np.int8))
                    infos.append((bid, it["id"], it["area"], it["label"]))
        if rows:
            self.idx_x = np.concatenate([self.idx_x, np.stack(rows)])
            self.idx_info += infos

    def new_block(self, name=None, save_current=True):
        """Начинает чистый блок. Прежний (если есть изменения) сохраняется."""
        if self.t is not None and save_current:
            self.save_current()
        bid = (max([b["id"] for b in self.blocks]) + 1) if self.blocks else 1
        self.t = Tissue(seed=1000 + bid)
        self.current_id = bid
        self.blocks.append({"id": bid, "name": name or "Блок %d" % bid, "file": "block_%04d.npz" % bid,
                            "created": time.time(), "saved": None, "counts": [0, 0, 0],
                            "full": [False] * 3, "neurons": int(self.t.alive[:self.t.n].sum())})
        self.dirty = True
        self.save_current()
        return bid

    def save_current(self):
        if self.t is None:
            return False
        b = self.info(self.current_id)
        save_tissue(self.t, os.path.join(self.folder, b["file"]))
        b.update(self._summary(self.t))
        b["saved"] = time.time()
        self._reindex(self.current_id, self.t)
        self.save_meta()
        self.dirty = False
        return True

    def open_block(self, bid, save_current=True):
        """Сделать блок текущим (прежний сохраняется)."""
        b = self.info(bid)
        if b is None:
            raise KeyError("нет такого блока")
        if bid == self.current_id and self.t is not None:
            return self.t
        if self.t is not None and save_current and self.dirty:
            self.save_current()
        t = self.cache.pop(bid, None) or load_tissue(os.path.join(self.folder, b["file"]))
        self.t, self.current_id = t, bid
        self.dirty = False
        self.save_meta()
        return t

    def start(self):
        """При запуске: открыть последний блок или создать первый."""
        if self.blocks:
            bid = self.current_id if self.info(self.current_id) else self.blocks[-1]["id"]
            try:
                self.t = load_tissue(os.path.join(self.folder, self.info(bid)["file"]))
                self.current_id = bid
                return "Открыт «%s»" % self.info(bid)["name"]
            except Exception as e:
                self.blocks = [b for b in self.blocks if b["id"] != bid]
                self.new_block(save_current=False)
                return "Блок не открылся (%s), начат новый" % e
        self.new_block(save_current=False)
        return "Начат первый блок"

    def get_tissue(self, bid):
        """Блок для чтения (текущий или из кэша/файла)."""
        if bid == self.current_id and self.t is not None:
            return self.t
        t = self.cache.get(bid)
        if t is None:
            b = self.info(bid)
            t = load_tissue(os.path.join(self.folder, b["file"]))
            self.cache[bid] = t
            while len(self.cache) > 3:
                self.cache.popitem(last=False)
        else:
            self.cache.move_to_end(bid)
        return t

    def rename(self, bid, name):
        b = self.info(bid)
        if b and name.strip():
            b["name"] = name.strip()
            self.save_meta()

    def delete_block(self, bid):
        """Удаляет блок с диска. Текущий удалить нельзя."""
        if bid == self.current_id:
            return False
        b = self.info(bid)
        if b is None:
            return False
        try:
            os.remove(os.path.join(self.folder, b["file"]))
        except OSError:
            pass
        self.blocks = [x for x in self.blocks if x["id"] != bid]
        self.cache.pop(bid, None)
        keep = [i for i, r in enumerate(self.idx_info) if r[0] != bid]
        self.idx_x = self.idx_x[keep] if keep else np.zeros((0, D), np.int8)
        self.idx_info = [self.idx_info[i] for i in keep]
        self.save_meta()
        return True

    # ---------- поиск по всем блокам ----------
    def candidates(self, x, area, top=3):
        """Какие блоки стоит открыть: чьи отпечатки больше всего похожи на x."""
        if not len(self.idx_info):
            return []
        sel = np.array([i for i, r in enumerate(self.idx_info) if r[2] == area], int)
        if not len(sel):
            return []
        X = self.idx_x[sel].astype(np.float32)
        xq = np.asarray(x, np.float32)
        po = 0.5 + 0.5 * (X @ xq) / D
        pa = (X > 0).mean(1)
        pb = float((xq > 0).mean())
        k = kappa(po, pa, pb)
        best = {}
        for q, i in enumerate(sel):
            b = self.idx_info[i][0]
            best[b] = max(best.get(b, -9), float(k[q]))
        return [b for b, _ in sorted(best.items(), key=lambda kv: -kv[1])[:top]]

    def search(self, xs, area, frac=1.0, skip_current=True):
        """Ищет образ во всех блоках КРОМЕ текущего. Возвращает (fam, block_id, eid) для каждого x."""
        res = [(0.0, None, None) for _ in xs]
        for q, x in enumerate(xs):
            for bid in self.candidates(x, area):
                if skip_current and bid == self.current_id:
                    continue
                t = self.get_tissue(bid)
                r, _, _, _ = t.recall_many([x], area, frac)
                if r[0]["fam"] > res[q][0]:
                    res[q] = (r[0]["fam"], bid, r[0]["eid"])
        return res
# ============================== ЗВУК -> КАРТИНКА ==============================
SR_WORK = 16000                    # рабочая частота звука (раз в секунду замеров)
CHUNK_SEC = 2.5                    # одна «картинка» описывает примерно столько секунд


def load_audio(path):
    """Читает звук из файла -> (float32 моно, частота). wav - встроенным модулем, остальное через soundfile."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".wav":
        with wave.open(path, "rb") as w:
            ch, sw, sr, nf = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
            raw = w.readframes(nf)
        if sw == 1:
            a = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128.0) / 128.0
        elif sw == 2:
            a = np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
        elif sw == 3:
            b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
            v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
            v = np.where(v >= 1 << 23, v - (1 << 24), v)
            a = v.astype(np.float32) / (1 << 23)
        elif sw == 4:
            a = np.frombuffer(raw, "<i4").astype(np.float32) / 2147483648.0
        else:
            raise ValueError("формат wav не поддерживается")
        if ch > 1:
            a = a[: len(a) // ch * ch].reshape(-1, ch).mean(1)
        return a.astype(np.float32), sr
    if sf is None:
        raise RuntimeError("для этого формата нужен soundfile: pip install soundfile")
    a, sr = sf.read(path, dtype="float32", always_2d=True)
    return a.mean(1).astype(np.float32), sr


def save_wav(path, a, sr):
    a16 = (np.clip(a, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(a16.tobytes())


def resample(a, sr, sr2=SR_WORK):
    if sr == sr2 or len(a) < 2:
        return a.astype(np.float32)
    m = int(round(len(a) * sr2 / sr))
    return np.interp(np.linspace(0, len(a) - 1, m), np.arange(len(a)), a).astype(np.float32)


def spectrogram(a, sr=SR_WORK, nfft=512, hop=160, bands=SIDE, fmin=80.0, fmax=7000.0):
    """Звук -> таблица «частота x время» (log). Возвращает (bands x frames) и список границ частот."""
    a = resample(a, sr, SR_WORK)
    if len(a) < nfft:
        a = np.pad(a, (0, nfft - len(a)))
    win = np.hanning(nfft).astype(np.float32)
    nfr = 1 + (len(a) - nfft) // hop
    idx = np.arange(nfft)[None, :] + hop * np.arange(nfr)[:, None]
    mag = np.abs(np.fft.rfft(a[idx] * win, axis=1)) ** 2                 # frames x bins
    fr = np.fft.rfftfreq(nfft, 1.0 / SR_WORK)
    edges = np.geomspace(fmin, min(fmax, SR_WORK / 2 - 1), bands + 1)
    S = np.zeros((bands, nfr), np.float32)
    for b in range(bands):
        m = (fr >= edges[b]) & (fr < edges[b + 1])
        if not m.any():
            m = np.zeros_like(fr, bool)
            m[np.argmin(np.abs(fr - (edges[b] + edges[b + 1]) / 2))] = True
        S[b] = mag[:, m].mean(1)
    return np.log10(S + 1e-9), edges


def trim_silence(a, sr, rel=0.06):
    """Обрезает тишину по краям."""
    if len(a) == 0:
        return a
    h = max(1, int(sr * 0.02))
    n = len(a) // h
    if n < 2:
        return a
    e = np.sqrt((a[: n * h].reshape(n, h) ** 2).mean(1))
    if e.max() < 1e-4:
        return a
    act = np.nonzero(e > rel * e.max())[0]
    return a[act[0] * h: (act[-1] + 1) * h]


def _binarize(Sc):
    """Таблица (SIDE x SIDE) -> +1/-1: в каждый момент времени «горят» частоты заметно громче остальных.
    Так картинка не зависит от громкости и мало портится шумом."""
    m = Sc.mean(0, keepdims=True)
    s = Sc.std(0, keepdims=True) + 1e-6
    act = (Sc.max(0) - Sc.min(0)) > 0.8            # моменты, где вообще есть звук
    x = (Sc > m + 1.2 * s) & act[None, :]
    return np.where(x, 1.0, -1.0).reshape(-1).astype(np.float32)


def encode_audio(a, sr, max_pics=MAX_PICS_PER_SOUND):
    """Звук -> список «картинок» (векторов D) и список таблиц для показа. Длинный звук режется на куски."""
    a = np.asarray(a, np.float32)
    if a.size == 0:
        return [], []
    a = resample(a, sr, SR_WORK)
    a = trim_silence(a, SR_WORK)
    if len(a) == 0 or float(np.sqrt(np.mean(a * a))) < 1e-5:
        return [], []
    if len(a) < SR_WORK // 10:
        return [], []
    a = a / (np.abs(a).max() + 1e-9)
    n_pics = int(np.clip(math.ceil(len(a) / SR_WORK / CHUNK_SEC), 1, max_pics))
    S, _ = spectrogram(a)
    nfr = S.shape[1]
    xs, tabs = [], []
    for k in range(n_pics):
        c0, c1 = k * nfr // n_pics, (k + 1) * nfr // n_pics
        seg = S[:, c0:max(c1, c0 + 1)]
        cols = np.array_split(np.arange(seg.shape[1]), SIDE)
        Sc = np.stack([seg[:, c].mean(1) if len(c) else seg[:, -1] for c in cols], axis=1)
        tabs.append(Sc)
        xs.append(_binarize(Sc))
    return xs, tabs


def spec_to_image(tab, scale=14):
    """Таблица -> красивая картинка спектрограммы (низкие звуки внизу)."""
    t = np.asarray(tab, np.float32)
    lo, hi = np.percentile(t, 5), np.percentile(t, 99.5)
    v = np.clip((t - lo) / max(hi - lo, 1e-6), 0, 1)[::-1]
    r = np.clip(v * 2.2 - 0.2, 0, 1) * 255
    g = np.clip(v * 2.2 - 1.0, 0, 1) * 255
    b = np.clip(0.35 + v * 1.0 - v ** 2 * 0.9, 0, 1) * 255 * (0.5 + 0.5 * (1 - v))
    im = np.stack([r, g, b], -1).astype(np.uint8)
    return Image.fromarray(im).resize((t.shape[1] * scale, t.shape[0] * scale), Image.NEAREST)


def wave_image(a, w=640, h=140, color=(90, 200, 255), bg=(12, 16, 28)):
    """Картинка формы волны."""
    im = Image.new("RGB", (w, h), bg)
    dr = ImageDraw.Draw(im)
    dr.line([(0, h // 2), (w, h // 2)], fill=(40, 50, 70))
    a = np.asarray(a, np.float32)
    if a.size:
        a = a / (np.abs(a).max() + 1e-9)
        cols = np.array_split(a, w)
        for x, c in enumerate(cols):
            if len(c):
                y0 = h / 2 - c.max() * (h / 2 - 3)
                y1 = h / 2 - c.min() * (h / 2 - 3)
                dr.line([(x, y0), (x, max(y1, y0 + 1))], fill=color)
    return im


def make_tone_melody(notes, dur=0.35, sr=SR_WORK, noise=0.0, seed=0):
    """Тестовый звук: последовательность нот (Гц)."""
    rng = np.random.default_rng(seed)
    out = []
    for f in notes:
        t = np.arange(int(sr * dur)) / sr
        s = np.sin(2 * np.pi * f * t) * np.hanning(len(t))
        s += 0.4 * np.sin(2 * np.pi * 2 * f * t) * np.hanning(len(t))
        out.append(s)
    a = np.concatenate(out).astype(np.float32)
    if noise:
        a = a + rng.normal(0, noise, len(a)).astype(np.float32)
    return a, sr
# ============================== ЛАБОРАТОРИЯ (логика + рисование) ==============================
PW, PH = 1000, 330                 # размер каждой панели (живой мозг и карта памяти)
MX, MY, MB = 26, 40, 14            # поля панели
AREA_COL = [(70, 200, 255), (255, 190, 70), (235, 110, 255)]
POS_COL, NEG_COL = (255, 214, 102), (96, 170, 255)


def short(s, n=26):
    s = str(s).replace("\n", " ")
    return s if len(s) <= n else s[: n - 1] + "…"


class Lab:
    def __init__(self, store, say=print):
        self.store = store
        self.say = say
        self.tool = "sel"
        self.sel = np.zeros(0, int)
        self.groupA = np.zeros(0, int)
        self.link_stage = 0
        self.act = np.zeros(NMAX, np.float32)
        self.sgn = np.zeros(NMAX, np.float32)
        self.sx = np.zeros(NMAX)
        self.sy = np.zeros(NMAX)
        self.undo = []
        self.base, self.now = [], []
        self.frac = 1.0
        self.drag = None
        self.rect = None
        self.queue = []
        self.verdict = ("МОЗГ ГОТОВ", (200, 210, 230))
        self.ei = self.ej = self.ew = None
        self.wmax = 1.0
        self.rng = np.random.default_rng(11)
        self.hl_item = None            # какой образ подсвечен на карте
        self.map_cache = None
        self.edge_ver = 0
        self.need_block = False        # место закончилось, а автопереход выключен
        self.on_block_change = lambda: None
        self.rebuild_edges()

    @property
    def t(self):
        return self.store.t

    # ---------- координаты ----------
    def to_screen(self):
        n = self.t.n
        self.sx[:n] = MX + self.t.pos[:n, 0] / WORLD_W * (PW - 2 * MX)
        self.sy[:n] = MY + self.t.pos[:n, 1] / WORLD_H * (PH - MY - MB)

    def rebuild_edges(self):
        self.edge_ver += 1
        t = self.t
        n = t.n
        ii, jj = np.nonzero(np.triu(t.M[:n, :n], 1))
        if len(ii) == 0:
            self.ei = self.ej = self.ew = np.zeros(0)
            return
        w = t.W[ii, jj]
        keep = np.abs(w) > 1e-6
        ii, jj, w = ii[keep], jj[keep], w[keep]
        if len(ii) == 0:
            self.ei = self.ej = self.ew = np.zeros(0)
            return
        order = np.argsort(-np.abs(w))
        top, rest = order[:600], order[600:]
        if len(rest) > 700:
            rest = self.rng.choice(rest, 700, replace=False)
        sel = np.concatenate([top, rest])
        self.ei, self.ej, self.ew = ii[sel], jj[sel], w[sel]
        self.wmax = max(1.0, float(np.abs(self.ew).max()))
        self.map_cache = None
        self.edge_ver += 1

    # ---------- рисование: живой мозг ----------
    def render_top(self):
        self.to_screen()
        t = self.t
        n = t.n
        img = Image.new("RGB", (PW, PH), (9, 13, 20))
        d = ImageDraw.Draw(img)
        for a in range(3):                                   # рамки зон
            x0 = MX + AREA_X0[a] / WORLD_W * (PW - 2 * MX) - 6
            x1 = MX + (AREA_X0[a] + 1.0) / WORLD_W * (PW - 2 * MX) + 6
            d.rounded_rectangle([x0, MY - 8, x1, PH - MB + 4], 8, outline=tuple(int(c * 0.35) for c in AREA_COL[a]))
        alive = t.alive[:n]
        if self.ei is not None and len(self.ei):
            ok = alive[self.ei] & alive[self.ej]
            ei, ej, ew = self.ei[ok], self.ej[ok], self.ew[ok]
            s = np.minimum(1.0, np.abs(ew) / self.wmax)
            hot = ((self.act[ei] * self.act[ej]) > 0.2) & (ew * self.sgn[ei] * self.sgn[ej] > 0)
            ids = np.nonzero(hot)[0]
            if len(ids) > 200:
                ids = ids[np.argsort(-np.abs(ew[ids]))[:200]]
                hot = np.zeros(len(ei), bool)
                hot[ids] = True
            for a, b, sv, pw, h in zip(ei, ej, s, ew, hot):
                if h:
                    continue
                col = (int(26 + 60 * sv), int(50 + 62 * sv), int(88 + 100 * sv)) if pw >= 0 \
                    else (int(90 + 80 * sv), int(46 + 28 * sv), int(42 + 28 * sv))
                d.line([self.sx[a], self.sy[a], self.sx[b], self.sy[b]], fill=col, width=1)
            for a, b in zip(ei[hot], ej[hot]):
                d.line([self.sx[a], self.sy[a], self.sx[b], self.sy[b]], fill=(255, 225, 130), width=1)
        idx = np.nonzero(alive)[0]
        idx = idx[np.argsort(t.z[idx])]
        z = t.z[idx]
        idle = np.stack([40 + 55 * z, 65 + 70 * z, 105 + 100 * z], axis=1)
        on = np.where((self.sgn[idx] > 0)[:, None], np.array(POS_COL), np.array(NEG_COL)).astype(float)
        a = self.act[idx][:, None]
        cols = (idle + (on - idle) * a).astype(int)
        rad = 1.9 + 2.2 * z
        for k, i in enumerate(idx):
            cx, cy, r = self.sx[i], self.sy[i], rad[k]
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=tuple(cols[k]))
        for i in self.sel:
            if i < n and alive[i]:
                r = 4 + 2.2 * t.z[i]
                d.ellipse([self.sx[i] - r, self.sy[i] - r, self.sx[i] + r, self.sy[i] + r], outline=(255, 255, 255), width=2)
        for i in self.groupA:
            if i < n and alive[i]:
                r = 4 + 2.2 * t.z[i]
                d.ellipse([self.sx[i] - r, self.sy[i] - r, self.sx[i] + r, self.sy[i] + r], outline=(225, 90, 255), width=2)
        if self.rect:
            x0, y0, x1, y1 = self.rect
            d.rectangle([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)], outline=(255, 255, 255))
        return img

    # ---------- рисование: карта памяти ----------
    def _owners(self):
        """Для каждого нейрона: сколько образов его используют и каким цветом его рисовать."""
        t = self.t
        n = t.n
        load = t.load[:n].astype(float)
        return load

    def render_map(self):
        """Тот же мозг, но цветом показано, что где записано; тёмные нейроны - свободное место."""
        self.to_screen()
        t = self.t
        n = t.n
        img = Image.new("RGB", (PW, PH), (11, 11, 18))
        d = ImageDraw.Draw(img)
        load = t.load[:n]
        alive = t.alive[:n]
        for a in range(3):
            x0 = MX + AREA_X0[a] / WORLD_W * (PW - 2 * MX) - 6
            x1 = MX + (AREA_X0[a] + 1.0) / WORLD_W * (PW - 2 * MX) + 6
            st = t.area_stats(a)
            edge = (230, 70, 70) if st["full"] else tuple(int(c * 0.35) for c in AREA_COL[a])
            d.rounded_rectangle([x0, MY - 8, x1, PH - MB + 4], 8, outline=edge, width=2 if st["full"] else 1)
        # свет вокруг выбранного образа
        hl = t.find_item(self.hl_item) if self.hl_item is not None else None
        hl_mask = np.zeros(n, bool)
        if hl:
            for e in hl["eids"]:
                if e in t.eng:
                    hl_mask |= t.eng[e]["mask"][:n]
        idx = np.nonzero(alive)[0]
        idx = idx[np.argsort(t.z[idx])]
        for i in idx:
            a = int(t.area[i])
            base = AREA_COL[a]
            ld = int(load[i])
            if ld == 0:
                col = (30, 34, 46)
                r = 1.8
            else:
                f = min(1.0, 0.35 + 0.22 * ld)
                col = tuple(int(c * f) for c in base)
                r = 2.4 + min(2.0, 0.5 * ld)
            cx, cy = self.sx[i], self.sy[i]
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)
            if hl_mask[i]:
                d.ellipse([cx - r - 2, cy - r - 2, cx + r + 2, cy + r + 2], outline=(255, 255, 255))
        dead = np.nonzero(~alive)[0]
        for i in dead:
            cx, cy = self.sx[i], self.sy[i]
            d.line([cx - 2, cy - 2, cx + 2, cy + 2], fill=(90, 40, 40))
            d.line([cx - 2, cy + 2, cx + 2, cy - 2], fill=(90, 40, 40))
        return img

    def map_labels(self):
        """Подписи образов на карте: (x, y, текст, цвет)."""
        self.to_screen()
        t = self.t
        out = []
        for it in t.items:
            pts = []
            for e in it["eids"]:
                if e in t.eng:
                    m = np.nonzero(t.eng[e]["mask"][:t.n] & t.alive[:t.n])[0]
                    if len(m):
                        pts.append((self.sx[m].mean(), self.sy[m].mean()))
            if pts:
                x = float(np.mean([p[0] for p in pts]))
                y = float(np.mean([p[1] for p in pts]))
                out.append((x, y, "№%d" % it["id"], AREA_COL[it["area"]], it["id"]))
        return out

    def area_boxes(self):
        res = []
        for a in range(3):
            x0 = MX + AREA_X0[a] / WORLD_W * (PW - 2 * MX)
            res.append((a, x0, MX + (AREA_X0[a] + 1.0) / WORLD_W * (PW - 2 * MX)))
        return res

    def map_pick(self, x, y):
        """Клик по карте памяти: какой образ лежит у этого нейрона."""
        self.to_screen()
        t = self.t
        n = t.n
        dd = (self.sx[:n] - x) ** 2 + (self.sy[:n] - y) ** 2
        dd[~t.alive[:n]] = 1e18
        i = int(np.argmin(dd))
        if dd[i] > 14 ** 2:
            return None
        owners = [it for it in t.items if any(e in t.eng and t.eng[e]["mask"][i] for e in it["eids"])]
        return owners

    # ---------- анимация ----------
    def set_state(self, s):
        n = min(len(s), self.t.n)
        self.act[:] = 0
        self.sgn[:] = 0
        self.act[:n] = np.abs(s[:n])
        self.sgn[:n] = s[:n]

    def step_anim(self):
        if self.queue:
            self.set_state(self.queue.pop(0))
            return True
        return False

    def fade(self):
        self.act *= 0.975
        self.act[self.act < 0.04] = 0

    # ---------- мышь ----------
    def nearest(self, x, y, radius):
        n = self.t.n
        dd = (self.sx[:n] - x) ** 2 + (self.sy[:n] - y) ** 2
        dd[~self.t.alive[:n]] = 1e18
        i = int(np.argmin(dd))
        return i if dd[i] <= radius ** 2 else None

    def near_selected(self, x, y, radius):
        for i in self.sel:
            if self.t.alive[i] and (self.sx[i] - x) ** 2 + (self.sy[i] - y) ** 2 <= radius ** 2:
                return True
        return False

    def press(self, x, y):
        self.to_screen()
        if self.tool == "move":
            if len(self.sel) and self.near_selected(x, y, 16):
                self.drag = {"mode": "move", "x": x, "y": y, "tot": 0.0, "snap": self.t.snapshot()}
                return
            i = self.nearest(x, y, 12)
            if i is not None:
                self.sel = np.array([i])
                self.drag = {"mode": "move", "x": x, "y": y, "tot": 0.0, "snap": self.t.snapshot()}
                return
        self.drag = {"mode": "rect", "x0": x, "y0": y}
        self.rect = (x, y, x, y)

    def motion(self, x, y):
        dr = self.drag
        if not dr:
            return
        if dr["mode"] == "rect":
            self.rect = (dr["x0"], dr["y0"], x, y)
        else:
            dx = (x - dr["x"]) / (PW - 2 * MX) * WORLD_W
            dy = (y - dr["y"]) / (PH - MY - MB) * WORLD_H
            dr["tot"] += abs(x - dr["x"]) + abs(y - dr["y"])
            dr["x"], dr["y"] = x, y
            p = self.t.pos[self.sel] + np.array([dx, dy], np.float32)
            p[:, 0] = np.clip(p[:, 0], 0.0, WORLD_W)
            p[:, 1] = np.clip(p[:, 1], 0.0, WORLD_H)
            self.t.pos[self.sel] = p
            self.to_screen()

    def release(self, x, y):
        dr, self.drag = self.drag, None
        self.rect = None
        if not dr:
            return
        if dr["mode"] == "move":
            if dr["tot"] < 4:
                return
            self.push_undo(dr["snap"])
            cnt = self.t.update_geometry(noise=True)
            self.changed()
            self.report("Передвинул %d нейронов (новых контактов с соседями: %d)" % (len(self.sel), cnt))
            return
        x0, y0 = dr["x0"], dr["y0"]
        if abs(x - x0) < 5 and abs(y - y0) < 5:
            i = self.nearest(x, y, 12)
            pick = np.array([i]) if i is not None else np.zeros(0, int)
        else:
            n = self.t.n
            inside = (self.sx[:n] >= min(x0, x)) & (self.sx[:n] <= max(x0, x)) & \
                     (self.sy[:n] >= min(y0, y)) & (self.sy[:n] <= max(y0, y)) & self.t.alive[:n]
            pick = np.nonzero(inside)[0]
        if self.tool == "link":
            if self.link_stage == 0:
                self.groupA = pick
                if len(pick):
                    self.link_stage = 1
                    self.say("Ветка A: %d нейронов. Теперь обведи ветку B." % len(pick))
            else:
                if len(pick):
                    self.link_branches(self.groupA, pick)
                self.link_stage = 0
                self.groupA = np.zeros(0, int)
        else:
            self.sel = pick

    def sel_text(self):
        n = len(self.sel)
        if not n:
            return "Ничего не выделено"
        ar = self.t.area[self.sel]
        return "Выделено: %d (зрение %d, язык %d, слух %d)" % (n, (ar == 0).sum(), (ar == 1).sum(), (ar == 2).sum())

    # ---------- вмешательства ----------
    def changed(self):
        """Что-то изменилось в блоке: карта перерисуется, блок помечен «не сохранён»."""
        self.store.dirty = True
        self.rebuild_edges()

    def push_undo(self, snap=None):
        self.undo.append(snap or self.t.snapshot())
        if len(self.undo) > UNDO_MAX:
            self.undo.pop(0)

    def need_sel(self):
        if not len(self.sel):
            self.say("Сначала выдели нейроны (инструмент «Выделить»: обведи рамкой).")
            return False
        return True

    def op_delete(self):
        if not self.need_sel():
            return
        self.push_undo()
        k = len(self.sel)
        self.t.delete(self.sel)
        self.sel = np.zeros(0, int)
        self.changed()
        self.report("Удалил %d нейронов" % k)

    def op_copy(self):
        if not self.need_sel():
            return
        self.push_undo()
        res = self.t.copy(self.sel)
        if res is None:
            self.undo.pop()
            self.say("Нет места для копий (максимум %d нейронов в блоке)." % NMAX)
            return
        new, cnt = res
        self.sel = new
        self.changed()
        self.report("Скопировал %d нейронов со связями (новых контактов: %d). Копии выделены: "
                    "переключись на «Двигать» и перенеси" % (len(new), cnt))

    def link_branches(self, A, B):
        self.push_undo()
        made, cnt = self.t.connect(A, B)
        self.changed()
        self.report("Связал ветки (%d и %d нейронов): новых длинных связей %d" % (len(A), len(B), made))

    def op_undo(self):
        if not self.undo:
            self.say("Отменять нечего.")
            return
        self.t.restore(self.undo.pop())
        self.sel = np.zeros(0, int)
        self.groupA = np.zeros(0, int)
        self.link_stage = 0
        self.changed()
        self.report("Отменил последнее действие")

    def op_clear_sel(self):
        self.sel = np.zeros(0, int)
        self.groupA = np.zeros(0, int)
        self.link_stage = 0

    # ---------- здоровье памяти ----------
    def checkup(self):
        return [int(round(100 * q)) for q in self.t.item_quality()]

    def reset_baseline(self):
        self.now = self.checkup()
        self.base = self.now[:]

    def report(self, title):
        self.now = self.checkup()
        if len(self.base) != len(self.now):
            self.base = self.now[:]
        if self.now:
            self.say("%s -> память: %d%% (было %d%%)" % (title, round(np.mean(self.now)), round(np.mean(self.base))))
        else:
            self.say(title)

    # ---------- узнавание ----------
    def check(self, area, xs, frac=None, anim=True):
        """Показать образ мозгу. Смотрим текущий блок, затем остальные. Возвращает словарь с итогом."""
        frac = self.frac if frac is None else frac
        t = self.t
        res, S, C, tr = t.recall_many(xs, area, frac, traj=anim)
        fams = [r["fam"] for r in res]
        where = [(self.store.current_id, r["eid"]) for r in res]
        if anim:
            if tr:
                self.queue = [s.copy() for s in tr] + [S[:, 0].copy()]
            else:
                self.queue = [C[:, 0].copy()]
        others = False
        if len(self.store.blocks) > 1:
            lim = SEEN_BY_AREA[area]
            for q, f in enumerate(fams):
                if f < lim + 0.1:
                    fo, bid, eid = self.store.search([xs[q]], area, frac)[0]
                    if fo > f:
                        fams[q], where[q] = fo, (bid, eid)
                        others = True
        fam = float(np.mean(fams)) if fams else 0.0
        names = []
        for bid, eid in where:
            if eid is None:
                continue
            tt = self.store.get_tissue(bid)
            en = tt.eng.get(eid)
            it = tt.find_item(en["item"]) if en else None
            if it:
                names.append((bid, it))
        best = None
        if names:
            cnt = {}
            for bid, it in names:
                cnt[(bid, it["id"])] = cnt.get((bid, it["id"]), 0) + 1
            kk = max(cnt, key=cnt.get)
            best = next((bid, it) for bid, it in names if (bid, it["id"]) == kk)
        return dict(fam=fam, seen=fam >= SEEN_BY_AREA[area], best=best, other_block=others and best and best[0] != self.store.current_id)

    def block_name(self, bid):
        b = self.store.info(bid)
        return b["name"] if b else "?"

    def switch_block(self, bid=None, new=False, reason=""):
        """Сохраняет текущий блок и открывает другой (или новый)."""
        if new:
            nb = self.store.new_block()
        else:
            self.store.open_block(bid)
            nb = bid
        self.undo = []
        self.sel = np.zeros(0, int)
        self.groupA = np.zeros(0, int)
        self.hl_item = None
        self.need_block = False
        self.queue = []
        self.act[:] = 0
        self.verdict = ("МОЗГ ГОТОВ", (200, 210, 230))
        self.rebuild_edges()
        self.reset_baseline()
        self.say("%sОткрыт «%s»" % (reason, self.block_name(nb)))
        self.on_block_change()
        return nb

    def present(self, kind, area, label, xs, learn=False, **extra):
        """Показать образ мозгу: проверить или выучить. Возвращает 'seen' / 'unseen' / 'learned' / 'full'."""
        r = self.check(area, xs)
        pct = int(round(100 * r["fam"]))
        w = AREA_WORD[area]
        if r["seen"]:
            where = ""
            if r["best"]:
                bid, it = r["best"]
                where = ", лежит в «%s»: %s" % (self.block_name(bid), short(it["label"]))
            if learn:
                self.say("Уже знаю (%s): %s (%d%%)%s" % (w, short(label), pct, where))
            else:
                self.say("ВИДЕЛ (%s): %s (%d%%)%s" % (w, short(label), pct, where))
            self.verdict = ("ВИДЕЛ (%d%%)" % pct, (60, 230, 120))
            return "seen"
        if not learn:
            self.say("НЕ ВИДЕЛ (%s): %s (%d%%)" % (w, short(label), pct))
            self.verdict = ("НЕ ВИДЕЛ (%d%%)" % pct, (235, 70, 70))
            return "unseen"
        return self.learn_new(kind, area, label, xs, **extra)

    def learn_new(self, kind, area, label, xs, **extra):
        t = self.t
        if self.need_block or t.full[area]:
            if not self.store.settings["autoswitch"]:
                self.need_block = True
                self.say("Блок «%s» заполнен (%s). Нажми «Новый блок» на вкладке «Блоки»: прежний сохранится."
                         % (self.block_name(self.store.current_id), AREA_TITLE[area].lower()))
                self.verdict = ("БЛОК ЗАПОЛНЕН", (255, 120, 60))
                return "full"
            self.switch_block(new=True, reason="Блок заполнен и сохранён. ")
            t = self.t
        self.push_undo()
        ok, info = t.learn_item(kind, area, label, xs, **extra)
        if not ok:
            self.undo.pop()
            if "reason" in info and "нейронов" in info["reason"]:
                self.say("Здесь не осталось живых нейронов этой зоны. " + info["reason"])
                if self.store.settings["autoswitch"]:
                    self.switch_block(new=True, reason="Начат новый блок. ")
                    ok, info = self.t.learn_item(kind, area, label, xs, **extra)
                    if not ok:
                        return "full"
                else:
                    self.need_block = True
                    return "full"
            else:
                if not self.store.settings["autoswitch"]:
                    self.need_block = True
                    self.say("Место в зоне «%s» закончилось (%s). Нужен новый блок." % (AREA_TITLE[area], info["reason"]))
                    self.verdict = ("БЛОК ЗАПОЛНЕН", (255, 120, 60))
                    return "full"
                self.switch_block(new=True, reason="Место закончилось (%s). Блок сохранён. " % info["reason"])
                self.push_undo()
                ok, info = self.t.learn_item(kind, area, label, xs, **extra)
                if not ok:
                    self.undo.pop()
                    self.say("Не получилось запомнить даже в пустом блоке: " + info["reason"])
                    return "full"
        self.verdict = ("ЗАПОМНИЛ", (255, 170, 40))
        self.queue = [self.t.stim(xs[0], area)]
        self.hl_item = info["item"]["id"]
        self.changed()
        self.say("Запомнил (%s): %s - №%d в «%s»" % (AREA_WORD[area], short(label), info["item"]["id"],
                                                  self.block_name(self.store.current_id)))
        self.reset_baseline()
        if self.store.settings["autosave"]:
            self.store.save_current()
        return "learned"

    def forget(self, iid):
        it = self.t.find_item(iid)
        if it is None:
            return
        self.push_undo()
        self.t.forget_item(iid)
        if self.hl_item == iid:
            self.hl_item = None
        self.changed()
        self.reset_baseline()
        self.say("Забыл: %s (место освободилось)" % short(it["label"]))
        if self.store.settings["autosave"]:
            self.store.save_current()

    def area_info(self):
        out = []
        for a in range(3):
            st = self.t.area_stats(a)
            out.append(st)
        return out
# ============================== ОКНА ==============================
BG, PANEL, FG, MUTED, ACC = "#0a0f16", "#121a26", "#dbe6f5", "#8a99b3", "#4aa8ff"
MAP_Y = PH + 26                        # где на холсте начинается карта памяти
LOG_MAX = 400


def fmt_time(ts):
    if not ts:
        return "не сохранён"
    return time.strftime("%d.%m %H:%M:%S", time.localtime(ts))


class Recorder:
    """Запись с микрофона. Нужна библиотека sounddevice."""

    def __init__(self):
        self.stream = None
        self.chunks = []
        self.lock = threading.Lock()
        self.level = 0.0
        self.max_sec = 30

    def available(self):
        return sd is not None

    def start(self):
        self.chunks = []
        self.level = 0.0

        def cb(indata, frames, tm, status):
            a = indata[:, 0].copy()
            with self.lock:
                if sum(len(c) for c in self.chunks) < self.max_sec * SR_WORK:
                    self.chunks.append(a)
                self.level = float(np.sqrt((a ** 2).mean()))

        self.stream = sd.InputStream(samplerate=SR_WORK, channels=1, dtype="float32", callback=cb)
        self.stream.start()

    def recording(self):
        return self.stream is not None

    def data(self):
        with self.lock:
            return np.concatenate(self.chunks) if self.chunks else np.zeros(0, np.float32)

    def stop(self):
        a = self.data()
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
        self.stream = None
        return a


def play_audio(a, sr):
    if sd is None or len(a) == 0:
        return False
    try:
        sd.stop()
        sd.play(np.asarray(a, np.float32), sr)
        return True
    except Exception:
        return False


def stop_audio():
    if sd is not None:
        try:
            sd.stop()
        except Exception:
            pass


class App:
    def __init__(self, folder=None):
        if tk is None:
            raise RuntimeError("Не установлен tkinter (окна). Переустанови Python с галочкой tcl/tk.")
        if folder is None:
            base = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
            folder = os.path.join(base, DATA_DIR_NAME)
        self.store = BlockStore(folder)
        self.root = tk.Tk()
        self.root.title("Лаборатория мозга 2: мозг и карта памяти")
        self.root.configure(bg=BG)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.logbox = None
        self.pending_log = []
        first = self.store.start()
        self.lab = Lab(self.store, say=self.log)
        self.lab.on_block_change = self.on_block_change
        self.rec = Recorder()
        self.clip = None               # текущий звук: dict(audio, sr, name, xs, tabs)
        self.imgrefs = {}
        self.running = False
        self.auto_state = None
        self.map_sig = None
        self.photo_top = self.photo_map = None
        self.save_after = None
        self.build_brain()
        self.build_control()
        self.lab.reset_baseline()
        self.log(first + ". Папка памяти: " + self.store.folder)
        if not self.rec.available():
            self.log("Микрофона нет: для записи поставь «pip install sounddevice». "
                     "Звук всё равно можно брать из файла или сделать тестовую мелодию.")
        self.lab.rebuild_edges()
        self.refresh_all()
        self.tick()

    # ---------- окно мозга ----------
    def build_brain(self):
        r = self.root
        bar = tk.Frame(r, bg=BG)
        bar.pack(fill="x", padx=8, pady=(6, 2))
        self.tool = tk.StringVar(value="sel")
        for text, val in (("Выделить", "sel"), ("Двигать", "move"), ("Связать ветки", "link")):
            tk.Radiobutton(bar, text=text, value=val, variable=self.tool, indicatoron=False, command=self.on_tool,
                           bg=PANEL, fg=FG, selectcolor="#245a99", activebackground="#1b2a40", activeforeground=FG,
                           bd=0, padx=10, pady=4).pack(side="left", padx=2)
        for text, cmd in (("Копировать", self.do_copy), ("Удалить", self.do_delete), ("Отменить", self.do_undo),
                          ("Снять выделение", self.do_clear)):
            tk.Button(bar, text=text, command=cmd, bg="#1b2a40", fg=FG, bd=0, padx=10, pady=4,
                      activebackground="#245a99", activeforeground=FG).pack(side="left", padx=2)
        self.sel_lbl = tk.Label(bar, text="", bg=BG, fg=MUTED, anchor="w")
        self.sel_lbl.pack(side="left", padx=10)
        bar2 = tk.Frame(r, bg=BG)
        bar2.pack(fill="x", padx=8, pady=(0, 4))
        tk.Label(bar2, text="Блок:", bg=BG, fg=MUTED).pack(side="left")
        tk.Button(bar2, text="<", command=lambda: self.step_block(-1), bg="#1b2a40", fg=FG, bd=0, padx=8).pack(side="left", padx=2)
        self.blk_lbl = tk.Label(bar2, text="", bg=BG, fg=FG, width=34, anchor="w")
        self.blk_lbl.pack(side="left")
        tk.Button(bar2, text=">", command=lambda: self.step_block(1), bg="#1b2a40", fg=FG, bd=0, padx=8).pack(side="left", padx=2)
        tk.Button(bar2, text="+ Новый блок", command=self.new_block, bg="#245a99", fg="white", bd=0, padx=10, pady=3).pack(side="left", padx=6)
        tk.Button(bar2, text="Сохранить", command=self.save_now, bg="#1b2a40", fg=FG, bd=0, padx=10, pady=3).pack(side="left", padx=2)
        self.state_lbl = tk.Label(bar2, text="", bg=BG, fg=MUTED)
        self.state_lbl.pack(side="left", padx=10)
        self.verdict_lbl = tk.Label(bar2, text="", bg=BG, fg=FG, font=("Segoe UI", 12, "bold"))
        self.verdict_lbl.pack(side="right", padx=10)
        self.cv = tk.Canvas(r, width=PW, height=MAP_Y + PH, bg=BG, highlightthickness=0)
        self.cv.pack(padx=8, pady=(0, 8))
        self.cv.bind("<ButtonPress-1>", self.on_press)
        self.cv.bind("<B1-Motion>", self.on_motion)
        self.cv.bind("<ButtonRelease-1>", self.on_release)
        r.bind("<Control-z>", lambda e: self.do_undo())
        r.bind("<Delete>", lambda e: self.do_delete())
        r.bind("<Control-c>", lambda e: self.do_copy())
        self.top_img = self.cv.create_image(0, 0, anchor="nw")
        self.map_img = self.cv.create_image(0, MAP_Y, anchor="nw")
        self.cv.create_rectangle(0, PH, PW, MAP_Y, fill=PANEL, outline="")
        self.cv.create_text(10, PH + 13, anchor="w", fill=FG, font=("Segoe UI", 10, "bold"),
                            text="КАРТА ПАМЯТИ: где что записано (тёмные точки - свободное место, цифры - номера образов)")

    def on_tool(self):
        self.lab.tool = self.tool.get()
        self.lab.link_stage = 0
        self.lab.groupA = np.zeros(0, int)
        if self.lab.tool == "link":
            self.log("Связать: обведи рамкой ветку A, затем ветку B.")

    def on_press(self, e):
        if e.y < PH:
            self.lab.press(e.x, e.y)
        elif e.y >= MAP_Y:
            owners = self.lab.map_pick(e.x, e.y - MAP_Y)
            if owners:
                self.lab.hl_item = owners[0]["id"]
                self.log("Здесь лежит: " + ", ".join("№%d %s (%s)" % (o["id"], short(o["label"], 24), AREA_WORD[o["area"]])
                                                      for o in owners))
                self.select_item_row(owners[0]["id"])
            else:
                self.lab.hl_item = None

    def on_motion(self, e):
        if e.y < PH or self.lab.drag:
            self.lab.motion(e.x, min(e.y, PH))

    def on_release(self, e):
        if self.lab.drag:
            self.lab.release(e.x, min(e.y, PH))
            self.refresh_all()

    def do_copy(self):
        self.lab.op_copy()
        self.refresh_all()

    def do_delete(self):
        self.lab.op_delete()
        self.refresh_all()

    def do_undo(self):
        self.lab.op_undo()
        self.refresh_all()

    def do_clear(self):
        self.lab.op_clear_sel()

    # ---------- окно пульта ----------
    def build_control(self):
        w = tk.Toplevel(self.root)
        self.win = w
        w.title("Пульт мозга")
        w.configure(bg=BG)
        w.geometry("620x820+1040+20")
        st = ttk.Style(w)
        try:
            st.theme_use("clam")
        except Exception:
            pass
        st.configure("TNotebook", background=BG, borderwidth=0)
        st.configure("TNotebook.Tab", background=PANEL, foreground=FG, padding=(12, 6))
        st.map("TNotebook.Tab", background=[("selected", "#245a99")])
        st.configure("Treeview", background=PANEL, fieldbackground=PANEL, foreground=FG, rowheight=22, borderwidth=0)
        st.configure("Treeview.Heading", background="#1b2a40", foreground=FG)
        st.map("Treeview", background=[("selected", "#245a99")])
        self.nb = ttk.Notebook(w)
        self.nb.pack(fill="both", expand=True, padx=6, pady=6)
        self.tab_learn = self.mk_tab("Учить")
        self.tab_sound = self.mk_tab("Звук")
        self.tab_blocks = self.mk_tab("Блоки")
        self.tab_mem = self.mk_tab("Память")
        self.tab_auto = self.mk_tab("Авторежим")
        self.build_learn()
        self.build_sound()
        self.build_blocks()
        self.build_mem()
        self.build_auto()
        lf = tk.Frame(w, bg=BG)
        lf.pack(fill="x", padx=6, pady=(0, 6))
        tk.Label(lf, text="Журнал", bg=BG, fg=MUTED).pack(anchor="w")
        self.logbox = tk.Text(lf, height=11, bg=PANEL, fg=FG, bd=0, wrap="word", font=("Consolas", 9))
        sb = tk.Scrollbar(lf, command=self.logbox.yview)
        self.logbox.configure(yscrollcommand=sb.set, state="disabled")
        sb.pack(side="right", fill="y")
        self.logbox.pack(fill="x")
        for ts, m in self.pending_log:
            self._log_write(ts, m)
        self.pending_log = []

    def mk_tab(self, title):
        f = tk.Frame(self.nb, bg=BG)
        self.nb.add(f, text=title)
        return f

    def btn(self, parent, text, cmd, accent=False, **kw):
        return tk.Button(parent, text=text, command=cmd, bg="#245a99" if accent else "#1b2a40", fg="white" if accent else FG,
                         bd=0, padx=10, pady=5, activebackground="#2f74c0", activeforeground="white", **kw)

    def lbl(self, parent, text, **kw):
        return tk.Label(parent, text=text, bg=BG, fg=kw.pop("fg", MUTED), anchor="w", justify="left", **kw)

    # ---------- журнал ----------
    def log(self, msg):
        ts = time.strftime("%H:%M:%S")
        if self.logbox is None:
            self.pending_log.append((ts, msg))
            return
        self._log_write(ts, msg)

    def _log_write(self, ts, msg):
        self.logbox.configure(state="normal")
        self.logbox.insert("end", "%s  %s\n" % (ts, msg))
        n = int(self.logbox.index("end-1c").split(".")[0])
        if n > LOG_MAX:
            self.logbox.delete("1.0", "%d.0" % (n - LOG_MAX))
        self.logbox.see("end")
        self.logbox.configure(state="disabled")

    # ---------- вкладка «Учить» ----------
    def build_learn(self):
        f = self.tab_learn
        self.lbl(f, "КАРТИНКИ", fg=ACC).pack(anchor="w", padx=10, pady=(10, 2))
        row = tk.Frame(f, bg=BG)
        row.pack(fill="x", padx=10)
        self.btn(row, "Учить картинки…", self.learn_images, True).pack(side="left", padx=(0, 6))
        self.btn(row, "Проверить картинки…", self.test_images).pack(side="left")
        self.lbl(f, "ТЕКСТ (можно вставить длинный; для проверки сотри из него слово)", fg=ACC).pack(anchor="w", padx=10, pady=(14, 2))
        self.txt = tk.Text(f, height=7, bg=PANEL, fg=FG, insertbackground=FG, bd=0, wrap="word", font=("Segoe UI", 10))
        self.txt.pack(fill="x", padx=10)
        row = tk.Frame(f, bg=BG)
        row.pack(fill="x", padx=10, pady=6)
        self.btn(row, "Учить текст", self.learn_text, True).pack(side="left", padx=(0, 6))
        self.btn(row, "Проверить текст", self.test_text).pack(side="left", padx=(0, 6))
        self.btn(row, "Очистить поле", lambda: self.txt.delete("1.0", "end")).pack(side="left")
        self.lbl(f, "КАКУЮ ЧАСТЬ ОБРАЗА ПОКАЗЫВАТЬ ПРИ ПРОВЕРКЕ", fg=ACC).pack(anchor="w", padx=10, pady=(14, 0))
        self.frac_var = tk.DoubleVar(value=1.0)
        sc = tk.Scale(f, from_=0.2, to=1.0, resolution=0.05, orient="horizontal", variable=self.frac_var, bg=BG, fg=FG,
                      troughcolor=PANEL, highlightthickness=0, command=lambda v: setattr(self.lab, "frac", float(v)))
        sc.pack(fill="x", padx=10)
        self.lbl(f, "1.0 - образ целиком. Меньше - показываем только кусок, мозг должен сам «договорить».").pack(anchor="w", padx=10)
        self.lbl(f, "Мозг не учит заново то, что уже знает (в любом блоке) - он напишет «Уже знаю».").pack(anchor="w", padx=10, pady=(8, 0))

    def pick_images(self, title):
        return filedialog.askopenfilenames(title=title, filetypes=[("Картинки", "*.png *.jpg *.jpeg *.bmp *.gif *.webp *.tif *.tiff"), ("Все файлы", "*.*")])

    def image_job(self, path, learn):
        def job():
            try:
                x, th = encode_image(path)
            except Exception as e:
                self.log("Не открылась картинка %s: %s" % (os.path.basename(path), e))
                return
            self.lab.present("image", VIS, os.path.basename(path), [x], learn=learn, thumb=th, path=path)
            self.refresh_all()
        return job

    def run_jobs(self, jobs, delay=650, done=None):
        if self.running:
            self.log("Подожди: идёт другая серия.")
            return
        self.running = True

        def step(i):
            if i >= len(jobs) or not self.running:
                self.running = False
                if done:
                    done()
                return
            jobs[i]()
            self.root.after(delay, lambda: step(i + 1))
        step(0)

    def learn_images(self):
        ps = self.pick_images("Какие картинки учить")
        if ps:
            self.run_jobs([self.image_job(p, True) for p in ps])

    def test_images(self):
        ps = self.pick_images("Какие картинки проверить")
        if ps:
            self.run_jobs([self.image_job(p, False) for p in ps])

    def get_text(self):
        s = self.txt.get("1.0", "end").strip()
        if not s:
            self.log("Поле текста пустое.")
            return None
        return s

    def text_job(self, learn, s=None):
        s = s or self.get_text()
        if s is None:
            return
        if not tokens(s):
            self.log("В тексте нет слов.")
            return
        self.lab.present("text", TXT, short(s, 40), [encode_text(s)], learn=learn, text=s)
        self.refresh_all()

    def learn_text(self):
        self.text_job(True)

    def test_text(self):
        self.text_job(False)

    # ---------- вкладка «Звук» ----------
    def build_sound(self):
        f = self.tab_sound
        self.lbl(f, "Звук превращается в картинку (спектрограмму: по вертикали высота тона, по горизонтали время), "
                    "и мозг запоминает её как обычную картинку в зоне СЛУХ.", wraplength=570).pack(anchor="w", padx=10, pady=(8, 4))
        row = tk.Frame(f, bg=BG)
        row.pack(fill="x", padx=10, pady=2)
        self.rec_btn = self.btn(row, "● Запись", self.rec_toggle, True)
        self.rec_btn.pack(side="left", padx=(0, 4))
        self.btn(row, "▶ Слушать", self.clip_play).pack(side="left", padx=2)
        self.btn(row, "■ Стоп", self.clip_stop).pack(side="left", padx=2)
        self.btn(row, "Файл…", self.clip_from_file).pack(side="left", padx=2)
        row2 = tk.Frame(f, bg=BG)
        row2.pack(fill="x", padx=10, pady=2)
        self.btn(row2, "Тестовая мелодия", self.clip_melody).pack(side="left", padx=(0, 4))
        self.btn(row2, "+ шум", self.clip_noise).pack(side="left", padx=2)
        self.btn(row2, "Тише", lambda: self.clip_gain(0.4)).pack(side="left", padx=2)
        self.btn(row2, "Обрезать до половины", self.clip_half).pack(side="left", padx=2)
        self.sound_info = self.lbl(f, "Звука пока нет: нажми «Запись», выбери файл или сделай тестовую мелодию.", wraplength=570)
        self.sound_info.pack(anchor="w", padx=10, pady=4)
        self.level_cv = tk.Canvas(f, width=580, height=10, bg=PANEL, highlightthickness=0)
        self.level_cv.pack(padx=10, pady=(0, 2))
        self.lbl(f, "Волна:", fg=ACC).pack(anchor="w", padx=10)
        self.wave_cv = tk.Canvas(f, width=580, height=130, bg=PANEL, highlightthickness=0)
        self.wave_cv.pack(padx=10)
        self.lbl(f, "Картинка звука (что видит мозг: слева таблица частот, справа точки, которые «горят»):", fg=ACC, wraplength=570).pack(anchor="w", padx=10, pady=(6, 0))
        self.spec_cv = tk.Canvas(f, width=580, height=150, bg=PANEL, highlightthickness=0)
        self.spec_cv.pack(padx=10)
        row3 = tk.Frame(f, bg=BG)
        row3.pack(fill="x", padx=10, pady=6)
        self.btn(row3, "Учить звук", self.learn_sound, True).pack(side="left", padx=(0, 6))
        self.btn(row3, "Проверить звук", self.test_sound).pack(side="left", padx=2)
        self.btn(row3, "Сохранить картинку волны…", self.save_wave_png).pack(side="left", padx=2)
        self.lbl(f, "Название звука:").pack(anchor="w", padx=10)
        self.snd_name = tk.Entry(f, bg=PANEL, fg=FG, insertbackground=FG, bd=0)
        self.snd_name.pack(fill="x", padx=10, pady=(0, 6))

    def rec_toggle(self):
        if not self.rec.available():
            self.log("Для записи нужна библиотека: pip install sounddevice (и микрофон). "
                     "Пока можно взять звук из файла или тестовую мелодию.")
            return
        if self.rec.recording():
            a = self.rec.stop()
            self.rec_btn.configure(text="● Запись", bg="#245a99")
            if len(a) < SR_WORK // 5:
                self.log("Запись слишком короткая.")
                return
            self.set_clip(a, SR_WORK, "запись " + time.strftime("%H:%M:%S"))
            self.log("Запись остановлена: %.1f с" % (len(a) / SR_WORK))
        else:
            try:
                self.rec.start()
            except Exception as e:
                self.log("Микрофон не включился: %s" % e)
                return
            self.rec_btn.configure(text="■ Остановить запись", bg="#b03030")
            self.log("Идёт запись… говори или играй звук, потом нажми «Остановить запись» (максимум 30 с).")

    def clip_play(self):
        if not self.clip:
            self.log("Нет звука.")
        elif not play_audio(self.clip["audio"], self.clip["sr"]):
            self.log("Воспроизвести не вышло: нужен sounddevice (pip install sounddevice) и колонки.")

    def clip_stop(self):
        if self.rec.recording():
            self.rec_toggle()
        else:
            stop_audio()

    def clip_from_file(self):
        p = filedialog.askopenfilename(title="Звуковой файл", filetypes=[("Звук", "*.wav *.flac *.ogg *.mp3"), ("Все файлы", "*.*")])
        if not p:
            return
        try:
            a, sr = load_audio(p)
        except Exception as e:
            self.log("Не удалось открыть звук: %s" % e)
            return
        self.set_clip(a, sr, os.path.basename(p))

    def clip_melody(self):
        rng = np.random.default_rng()
        notes = [220 * 2 ** (i / 12) for i in range(0, 30, 2)]
        a, sr = make_tone_melody(list(rng.choice(notes, 6)), seed=int(rng.integers(1 << 30)))
        self.set_clip(a, sr, "мелодия " + time.strftime("%H:%M:%S"))

    def clip_noise(self):
        if self.clip:
            a = self.clip["audio"]
            b = a + np.random.default_rng().normal(0, 0.15 * max(np.abs(a).max(), 1e-6), len(a)).astype(np.float32)
            self.set_clip(b, self.clip["sr"], self.clip["name"] + " +шум")

    def clip_gain(self, g):
        if self.clip:
            self.set_clip(self.clip["audio"] * g, self.clip["sr"], self.clip["name"] + " тише")

    def clip_half(self):
        if self.clip:
            a = self.clip["audio"]
            self.set_clip(a[: len(a) // 2], self.clip["sr"], self.clip["name"] + " (половина)")

    def set_clip(self, a, sr, name):
        a = resample(np.asarray(a, np.float32), sr, SR_WORK)[: 30 * SR_WORK]
        xs, tabs = encode_audio(a, SR_WORK)
        self.clip = dict(audio=a, sr=SR_WORK, name=name, xs=xs, tabs=tabs)
        self.snd_name.delete(0, "end")
        self.snd_name.insert(0, name)
        if not xs:
            self.sound_info.configure(text="Звук слишком тихий или короткий: мозгу нечего запоминать.")
        else:
            self.sound_info.configure(text="Звук: %.1f с, превратился в %d картинок." % (len(a) / SR_WORK, len(xs)))
        self.draw_clip()

    def draw_clip(self):
        self.wave_cv.delete("all")
        self.spec_cv.delete("all")
        if not self.clip:
            return
        im = wave_image(self.clip["audio"], 580, 130)
        self.imgrefs["wave"] = ImageTk.PhotoImage(im)
        self.wave_cv.create_image(0, 0, anchor="nw", image=self.imgrefs["wave"])
        tabs = self.clip["tabs"]
        if tabs:
            k = len(tabs)
            cell = max(2, min(7, 560 // (k * 2 * SIDE + 6 * k)))
            cell = max(cell, 2)
            canvas = Image.new("RGB", (580, 150), (18, 26, 38))
            x0 = 6
            for t_, x in zip(tabs, self.clip["xs"]):
                sp = spec_to_image(t_, scale=cell)
                canvas.paste(sp, (x0, 6))
                x0 += sp.width + 4
                bw = Image.fromarray(((x.reshape(SIDE, SIDE)[::-1] > 0) * 255).astype(np.uint8)).resize((SIDE * cell, SIDE * cell), Image.NEAREST).convert("RGB")
                canvas.paste(bw, (x0, 6))
                x0 += bw.width + 10
            self.imgrefs["spec"] = ImageTk.PhotoImage(canvas)
            self.spec_cv.create_image(0, 0, anchor="nw", image=self.imgrefs["spec"])

    def sound_extras(self):
        c = self.clip
        a16 = (np.clip(c["audio"], -1, 1) * 32767).astype(np.int16)
        return dict(tabs=[t.astype(np.float32) for t in c["tabs"]], audio=a16, dur=float(len(c["audio"]) / SR_WORK))

    def sound_job(self, learn):
        if not self.clip or not self.clip["xs"]:
            self.log("Сначала запиши или загрузи звук.")
            return
        name = self.snd_name.get().strip() or self.clip["name"]
        self.lab.present("sound", AUD, name, self.clip["xs"], learn=learn, **(self.sound_extras() if learn else {}))
        self.refresh_all()

    def learn_sound(self):
        self.sound_job(True)

    def test_sound(self):
        self.sound_job(False)

    def save_wave_png(self):
        if not self.clip:
            self.log("Нет звука.")
            return
        p = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")], title="Сохранить картинку волны")
        if not p:
            return
        w = wave_image(self.clip["audio"], 900, 200)
        out = Image.new("RGB", (900, 200 + 10 + 150 if self.clip["tabs"] else 200), (12, 16, 28))
        out.paste(w, (0, 0))
        x0 = 0
        for t_ in self.clip["tabs"]:
            sp = spec_to_image(t_, scale=7)
            out.paste(sp, (x0, 210))
            x0 += sp.width + 6
        out.save(p)
        self.log("Картинка сохранена: " + p)

    # ---------- вкладка «Блоки» ----------
    def build_blocks(self):
        f = self.tab_blocks
        self.lbl(f, "Блок - один кусок мозга. Когда в нём не остаётся места, он сохраняется на диск, и начинается новый. "
                    "Блоков может быть сколько угодно: открой любой кнопкой «Открыть».", wraplength=570).pack(anchor="w", padx=10, pady=8)
        cols = ("id", "name", "pic", "txt", "snd", "n", "state", "saved")
        self.tree_b = ttk.Treeview(f, columns=cols, show="headings", height=11, selectmode="browse")
        for c, t_, w_ in (("id", "#", 36), ("name", "Название", 130), ("pic", "карт.", 44), ("txt", "тексты", 52),
                          ("snd", "звуки", 48), ("n", "нейр.", 50), ("state", "состояние", 90), ("saved", "сохранён", 100)):
            self.tree_b.heading(c, text=t_)
            self.tree_b.column(c, width=w_, anchor="w" if c in ("name", "state") else "center")
        self.tree_b.pack(fill="x", padx=10)
        row = tk.Frame(f, bg=BG)
        row.pack(fill="x", padx=10, pady=6)
        self.btn(row, "Открыть", self.open_selected, True).pack(side="left", padx=(0, 4))
        self.btn(row, "Новый блок", self.new_block).pack(side="left", padx=2)
        self.btn(row, "Сохранить сейчас", self.save_now).pack(side="left", padx=2)
        self.btn(row, "Переименовать", self.rename_block).pack(side="left", padx=2)
        self.btn(row, "Удалить блок", self.delete_block).pack(side="left", padx=2)
        self.v_autosave = tk.BooleanVar(value=self.store.settings["autosave"])
        self.v_autoswitch = tk.BooleanVar(value=self.store.settings["autoswitch"])
        tk.Checkbutton(f, text="Автосохранение (после каждого выученного образа и вмешательства)", variable=self.v_autosave,
                       command=self.on_settings, bg=BG, fg=FG, selectcolor=PANEL, activebackground=BG, activeforeground=FG).pack(anchor="w", padx=10)
        tk.Checkbutton(f, text="Автопереход: когда место кончилось, сохранить блок и начать новый", variable=self.v_autoswitch,
                       command=self.on_settings, bg=BG, fg=FG, selectcolor=PANEL, activebackground=BG, activeforeground=FG).pack(anchor="w", padx=10)
        self.lbl(f, "Если автопереход выключен, при заполнении мозг остановится и скажет об этом: тогда сам нажми «Новый блок».", wraplength=570).pack(anchor="w", padx=10, pady=4)
        self.blk_info = self.lbl(f, "", wraplength=570)
        self.blk_info.pack(anchor="w", padx=10)

    def on_settings(self):
        self.store.settings["autosave"] = bool(self.v_autosave.get())
        self.store.settings["autoswitch"] = bool(self.v_autoswitch.get())
        self.store.save_meta()
        if self.store.settings["autoswitch"]:
            self.lab.need_block = False

    def selected_block(self):
        s = self.tree_b.selection()
        return int(self.tree_b.item(s[0])["values"][0]) if s else None

    def open_selected(self):
        bid = self.selected_block()
        if bid is None:
            self.log("Выбери блок в списке.")
            return
        if bid == self.store.current_id:
            self.log("Этот блок уже открыт.")
            return
        self.lab.switch_block(bid, reason="Прежний блок сохранён. ")
        self.refresh_all()

    def new_block(self):
        self.lab.switch_block(new=True, reason="Прежний блок сохранён. ")
        self.refresh_all()

    def step_block(self, d):
        ids = [b["id"] for b in self.store.blocks]
        if len(ids) < 2:
            return
        k = (ids.index(self.store.current_id) + d) % len(ids)
        self.lab.switch_block(ids[k], reason="Прежний блок сохранён. ")
        self.refresh_all()

    def save_now(self):
        self.store.save_current()
        self.log("Блок «%s» сохранён." % self.lab.block_name(self.store.current_id))
        self.refresh_all()

    def rename_block(self):
        bid = self.selected_block() or self.store.current_id
        top = tk.Toplevel(self.win)
        top.title("Название блока")
        top.configure(bg=BG)
        e = tk.Entry(top, bg=PANEL, fg=FG, insertbackground=FG, bd=0, width=34)
        e.insert(0, self.lab.block_name(bid))
        e.pack(padx=12, pady=10)
        e.focus_set()

        def ok(_=None):
            self.store.rename(bid, e.get())
            top.destroy()
            self.refresh_all()
        e.bind("<Return>", ok)
        self.btn(top, "Готово", ok, True).pack(pady=(0, 10))

    def delete_block(self):
        bid = self.selected_block()
        if bid is None:
            self.log("Выбери блок в списке.")
            return
        if bid == self.store.current_id:
            self.log("Открытый блок удалить нельзя: сначала открой другой.")
            return
        if messagebox.askyesno("Удалить блок", "Удалить блок «%s» навсегда вместе со всем, что в нём записано?" % self.lab.block_name(bid), parent=self.win):
            self.store.delete_block(bid)
            self.log("Блок удалён.")
            self.refresh_all()

    def on_block_change(self):
        self.map_sig = None

    # ---------- вкладка «Память» ----------
    def build_mem(self):
        f = self.tab_mem
        self.lbl(f, "Что лежит в открытом блоке. Выбери строку: образ подсветится на карте памяти.", wraplength=570).pack(anchor="w", padx=10, pady=8)
        cols = ("id", "kind", "label", "q")
        self.tree_m = ttk.Treeview(f, columns=cols, show="headings", height=10, selectmode="browse")
        for c, t_, w_ in (("id", "#", 40), ("kind", "вид", 80), ("label", "название", 340), ("q", "память", 70)):
            self.tree_m.heading(c, text=t_)
            self.tree_m.column(c, width=w_, anchor="w" if c == "label" else "center")
        self.tree_m.pack(fill="x", padx=10)
        self.tree_m.bind("<<TreeviewSelect>>", self.on_item_select)
        row = tk.Frame(f, bg=BG)
        row.pack(fill="x", padx=10, pady=6)
        self.btn(row, "Забыть выбранное", self.forget_selected, True).pack(side="left", padx=(0, 4))
        self.btn(row, "Проверить память", self.do_checkup).pack(side="left", padx=2)
        self.btn(row, "▶ Слушать", self.mem_play).pack(side="left", padx=2)
        self.mem_info = self.lbl(f, "", wraplength=570)
        self.mem_info.pack(anchor="w", padx=10)
        self.prev_cv = tk.Canvas(f, width=580, height=240, bg=PANEL, highlightthickness=0)
        self.prev_cv.pack(padx=10, pady=6)

    def selected_item(self):
        s = self.tree_m.selection()
        if not s:
            return None
        return self.lab.t.find_item(int(self.tree_m.item(s[0])["values"][0]))

    def select_item_row(self, iid):
        for r in self.tree_m.get_children():
            if int(self.tree_m.item(r)["values"][0]) == iid:
                self.tree_m.selection_set(r)
                self.tree_m.see(r)
                return

    def on_item_select(self, _=None):
        it = self.selected_item()
        self.prev_cv.delete("all")
        if not it:
            return
        self.lab.hl_item = it["id"]
        self.map_sig = None
        self.mem_info.configure(text="№%d, %s: %s" % (it["id"], AREA_WORD[it["area"]], it["label"]))
        if it["kind"] == "image" and "thumb" in it:
            im = Image.fromarray(np.asarray(it["thumb"], np.uint8)).resize((220, 220), Image.NEAREST)
            self.imgrefs["prev"] = ImageTk.PhotoImage(im)
            self.prev_cv.create_image(10, 10, anchor="nw", image=self.imgrefs["prev"])
        elif it["kind"] == "text":
            self.prev_cv.create_text(10, 10, anchor="nw", width=560, fill=FG, font=("Segoe UI", 10), text=it.get("text", it["label"])[:900])
        elif it["kind"] == "sound":
            canvas = Image.new("RGB", (580, 240), (18, 26, 38))
            if "audio" in it:
                a = np.asarray(it["audio"], np.float32) / 32767.0
                canvas.paste(wave_image(a, 560, 100), (10, 6))
            x0 = 10
            for t_ in it.get("tabs", []):
                sp = spec_to_image(t_, scale=5)
                canvas.paste(sp, (x0, 120))
                x0 += sp.width + 6
            self.imgrefs["prev"] = ImageTk.PhotoImage(canvas)
            self.prev_cv.create_image(0, 0, anchor="nw", image=self.imgrefs["prev"])

    def mem_play(self):
        it = self.selected_item()
        if not it or it["kind"] != "sound" or "audio" not in it:
            self.log("Выбери звук в списке.")
            return
        if not play_audio(np.asarray(it["audio"], np.float32) / 32767.0, SR_WORK):
            self.log("Воспроизвести не вышло: нужен sounddevice и колонки.")

    def forget_selected(self):
        it = self.selected_item()
        if not it:
            self.log("Выбери образ в списке.")
            return
        self.lab.forget(it["id"])
        self.refresh_all()

    def do_checkup(self):
        q = self.lab.t.item_quality()
        if not q:
            self.log("В блоке пока ничего нет.")
            return
        self.lab.now = [int(round(100 * v)) for v in q]
        self.log("Проверка памяти: в среднем %d%%, хуже всего %d%%." % (round(np.mean(self.lab.now)), min(self.lab.now)))
        self.refresh_mem()

    # ---------- вкладка «Авторежим» ----------
    def build_auto(self):
        f = self.tab_auto
        self.lbl(f, "1) Собери «Показывать» (то, что мозг будет видеть по кругу) и «Новое» (то, чего он не видел).\n"
                    "2) Запусти показ. 3) Остановись и нажми «Проверить»: мозг должен узнать показанное и не узнать новое.",
                 wraplength=570).pack(anchor="w", padx=10, pady=8)
        self.auto_A, self.auto_B = [], []
        for title, key in (("ПОКАЗЫВАТЬ", "A"), ("НОВОЕ (для проверки)", "B")):
            self.lbl(f, title, fg=ACC).pack(anchor="w", padx=10)
            row = tk.Frame(f, bg=BG)
            row.pack(fill="x", padx=10, pady=2)
            lb = tk.Listbox(row, height=4, bg=PANEL, fg=FG, bd=0, highlightthickness=0, selectbackground="#245a99")
            lb.pack(side="left", fill="x", expand=True)
            col = tk.Frame(row, bg=BG)
            col.pack(side="left", padx=6)
            self.btn(col, "+ Картинки", lambda k=key: self.auto_add_images(k)).pack(fill="x", pady=1)
            self.btn(col, "+ Текст из поля", lambda k=key: self.auto_add_text(k)).pack(fill="x", pady=1)
            self.btn(col, "+ Звук (текущий)", lambda k=key: self.auto_add_sound(k)).pack(fill="x", pady=1)
            self.btn(col, "Очистить", lambda k=key: self.auto_clear(k)).pack(fill="x", pady=1)
            setattr(self, "auto_lb_" + key, lb)
        row = tk.Frame(f, bg=BG)
        row.pack(fill="x", padx=10, pady=6)
        self.lbl(row, "Кругов:").pack(side="left")
        self.rounds = tk.IntVar(value=3)
        tk.Spinbox(row, from_=1, to=50, width=4, textvariable=self.rounds, bg=PANEL, fg=FG, bd=0).pack(side="left", padx=4)
        self.lbl(row, "пауза, мс:").pack(side="left", padx=(8, 0))
        self.delay = tk.IntVar(value=450)
        tk.Spinbox(row, from_=100, to=3000, increment=100, width=5, textvariable=self.delay, bg=PANEL, fg=FG, bd=0).pack(side="left", padx=4)
        row = tk.Frame(f, bg=BG)
        row.pack(fill="x", padx=10)
        self.btn(row, "▶ Запустить показ", self.auto_start, True).pack(side="left", padx=(0, 4))
        self.btn(row, "■ Остановить", self.auto_stop).pack(side="left", padx=2)
        self.btn(row, "Проверить", self.auto_test).pack(side="left", padx=2)
        self.auto_res = self.lbl(f, "", fg=FG, wraplength=570)
        self.auto_res.pack(anchor="w", padx=10, pady=8)

    def auto_refresh_lists(self):
        for key, lst in (("A", self.auto_A), ("B", self.auto_B)):
            lb = getattr(self, "auto_lb_" + key)
            lb.delete(0, "end")
            for it in lst:
                lb.insert("end", "%s: %s" % (AREA_WORD[it["area"]], short(it["label"], 40)))

    def auto_clear(self, k):
        (self.auto_A if k == "A" else self.auto_B).clear()
        self.auto_refresh_lists()

    def auto_add_images(self, k):
        ps = self.pick_images("Картинки для списка")
        lst = self.auto_A if k == "A" else self.auto_B
        for p in ps:
            try:
                x, th = encode_image(p)
            except Exception as e:
                self.log("Пропустил %s: %s" % (os.path.basename(p), e))
                continue
            lst.append(dict(kind="image", area=VIS, label=os.path.basename(p), xs=[x], extra=dict(thumb=th, path=p)))
        self.auto_refresh_lists()

    def auto_add_text(self, k):
        s = self.get_text()
        if not s:
            return
        lst = self.auto_A if k == "A" else self.auto_B
        lines = [l.strip() for l in s.split("\n") if tokens(l)]
        for l in (lines if len(lines) > 1 else [s]):
            lst.append(dict(kind="text", area=TXT, label=short(l, 40), xs=[encode_text(l)], extra=dict(text=l)))
        self.auto_refresh_lists()

    def auto_add_sound(self, k):
        if not self.clip or not self.clip["xs"]:
            self.log("Сначала сделай звук на вкладке «Звук».")
            return
        lst = self.auto_A if k == "A" else self.auto_B
        lst.append(dict(kind="sound", area=AUD, label=self.snd_name.get().strip() or self.clip["name"],
                        xs=[x.copy() for x in self.clip["xs"]], extra=self.sound_extras()))
        self.auto_refresh_lists()

    def auto_start(self):
        if self.running:
            self.log("Уже идёт серия.")
            return
        if not self.auto_A:
            self.log("Список «Показывать» пустой.")
            return
        total = self.rounds.get() * len(self.auto_A)
        seq = [self.auto_A[i % len(self.auto_A)] for i in range(total)]
        self.log("Авторежим: показываю по кругу %d раз (%d показов). «Остановить» прервёт." % (self.rounds.get(), total))
        jobs = [(lambda it=it: self.show_item(it, True)) for it in seq]
        self.run_jobs(jobs, delay=self.delay.get(), done=lambda: self.log("Показ закончен. Нажми «Проверить»."))

    def auto_stop(self):
        if self.running:
            self.running = False
            self.log("Остановлено.")

    def show_item(self, it, learn):
        r = self.lab.present(it["kind"], it["area"], it["label"], it["xs"], learn=learn, **(it["extra"] if learn else {}))
        self.refresh_all()
        return r

    def auto_test(self):
        if self.running:
            self.log("Подожди конца серии или нажми «Остановить».")
            return
        if not self.auto_A and not self.auto_B:
            self.log("Оба списка пустые.")
            return
        res = {"A": [0, 0], "B": [0, 0]}
        jobs = []
        for key, lst in (("A", self.auto_A), ("B", self.auto_B)):
            for it in lst:
                def job(it=it, key=key):
                    r = self.show_item(it, False)
                    res[key][1] += 1
                    if r == "seen":
                        res[key][0] += 1
                jobs.append(job)

        def done():
            a, b = res["A"], res["B"]
            txt = []
            if a[1]:
                txt.append("Показанное узнал: %d из %d." % (a[0], a[1]))
            if b[1]:
                txt.append("Новое: ошибочно «видел» %d из %d (верно «не видел» %d)." % (b[0], b[1], b[1] - b[0]))
            self.auto_res.configure(text="  ".join(txt))
            self.log("Проверка: " + " ".join(txt))
        self.run_jobs(jobs, delay=self.delay.get(), done=done)

    # ---------- обновление экрана ----------
    def refresh_blocks(self):
        for r in self.tree_b.get_children():
            self.tree_b.delete(r)
        for b in self.store.blocks:
            full = [AREA_TITLE[a].lower() for a in range(3) if b["full"][a]]
            if b["id"] == self.store.current_id:
                t = self.store.t
                c = [t.area_stats(a)["items"] for a in range(3)]
                state = "ОТКРЫТ" + (" (полон)" if any(t.full) else "")
                saved = fmt_time(b["saved"]) + (" *" if self.store.dirty else "")
            else:
                c = b["counts"]
                state = "полон" if full else "есть место"
                saved = fmt_time(b["saved"])
            self.tree_b.insert("", "end", values=(b["id"], b["name"], c[0], c[1], c[2], b["neurons"], state, saved))
        n = len(self.store.blocks)
        tot = [0, 0, 0]
        for b in self.store.blocks:
            c = b["counts"] if b["id"] != self.store.current_id else [self.store.t.area_stats(a)["items"] for a in range(3)]
            for a in range(3):
                tot[a] += c[a]
        self.blk_info.configure(text="Всего блоков: %d. Во всех блоках: картинок %d, текстов %d, звуков %d. Папка: %s"
                                % (n, tot[0], tot[1], tot[2], self.store.folder))

    def refresh_mem(self):
        t = self.lab.t
        keep = self.lab.hl_item
        for r in self.tree_m.get_children():
            self.tree_m.delete(r)
        q = self.lab.now if len(self.lab.now) == len(t.items) else [None] * len(t.items)
        for it, v in zip(t.items, q):
            self.tree_m.insert("", "end", values=(it["id"], AREA_WORD[it["area"]], it["label"], "" if v is None else "%d%%" % v))
        if keep is not None:
            self.select_item_row(keep)

    def refresh_all(self):
        self.refresh_blocks()
        self.refresh_mem()
        self.auto_refresh_lists()
        b = self.store.info(self.store.current_id)
        ids = [x["id"] for x in self.store.blocks]
        self.blk_lbl.configure(text="«%s»  (%d из %d)" % (b["name"], ids.index(b["id"]) + 1, len(ids)))
        self.map_sig = None

    def draw_overlay_top(self):
        cv = self.cv
        cv.delete("ov_top")
        for a, x0, x1 in self.lab.area_boxes():
            cv.create_text((x0 + x1) / 2, 12, text=AREA_TITLE[a], fill="#%02x%02x%02x" % AREA_COL[a], font=("Segoe UI", 10, "bold"), tags="ov_top")
        txt, col = self.lab.verdict
        self.verdict_lbl.configure(text=txt, fg="#%02x%02x%02x" % col)

    def draw_overlay_map(self):
        cv = self.cv
        cv.delete("ov_map")
        t = self.lab.t
        for a, x0, x1 in self.lab.area_boxes():
            st = t.area_stats(a)
            col = "#%02x%02x%02x" % AREA_COL[a]
            title = "%s: %d  -  %s" % (AREA_TITLE[a], st["items"], "МЕСТА НЕТ, нужен новый блок" if st["full"] else
                                       "занято ~%d%%" % round(100 * st["fill"]))
            cv.create_text((x0 + x1) / 2, MAP_Y + 11, text=title, fill="#ff6a5a" if st["full"] else col,
                           font=("Segoe UI", 10, "bold"), tags="ov_map")
            bw = x1 - x0
            cv.create_rectangle(x0, MAP_Y + 24, x1, MAP_Y + 30, outline="#2a3850", tags="ov_map")
            cv.create_rectangle(x0, MAP_Y + 24, x0 + bw * st["fill"], MAP_Y + 30, fill="#e04646" if st["full"] else col, outline="", tags="ov_map")
        for x, y, tx, c, iid in self.lab.map_labels():
            hl = iid == self.lab.hl_item
            cv.create_text(x, MAP_Y + y, text=tx, fill="white" if hl else "#%02x%02x%02x" % c,
                           font=("Segoe UI", 9, "bold" if hl else "normal"), tags="ov_map")

    def sig(self):
        t = self.lab.t
        n = t.n
        return (self.store.current_id, n, int(t.alive[:n].sum()), int(t.load[:n].sum()), self.lab.hl_item,
                tuple(t.full), len(t.items), round(float(t.pos[:n].sum()), 3), len(self.store.blocks))

    def tick(self):
        lab = self.lab
        try:
            anim = lab.step_anim()
            if not anim:
                lab.fade()
            tsig = (lab.edge_ver, len(lab.sel), int(lab.sel.sum()) if len(lab.sel) else 0, len(lab.groupA), lab.rect,
                    self.store.current_id)
            if anim or lab.act.any() or lab.drag or self._need_top or tsig != self._tsig:
                self._tsig = tsig
                self._need_top = bool(anim or lab.act.any())
                self.photo_top = ImageTk.PhotoImage(lab.render_top())
                self.cv.itemconfig(self.top_img, image=self.photo_top)
            s = self.sig()
            if s != self.map_sig:
                self.map_sig = s
                self.photo_map = ImageTk.PhotoImage(lab.render_map())
                self.cv.itemconfig(self.map_img, image=self.photo_map)
                self.draw_overlay_map()
                b = self.store.info(self.store.current_id)
                self.state_lbl.configure(text="не сохранён (*)" if self.store.dirty else "сохранён",
                                         fg="#ffb05a" if self.store.dirty else "#6fe08a")
            self.draw_overlay_top()
            self.sel_lbl.configure(text=lab.sel_text())
            if self.rec.recording():
                self.update_live()
            self.root.after(40, self.tick)
        except tk.TclError:
            pass

    _need_top = True
    _tsig = None

    def update_live(self):
        a = self.rec.data()
        lv = min(1.0, self.rec.level * 6)
        self.level_cv.delete("all")
        self.level_cv.create_rectangle(0, 0, 580 * lv, 10, fill="#e04646", outline="")
        seg = a[-3 * SR_WORK:]
        im = wave_image(seg, 580, 130)
        self.imgrefs["wave"] = ImageTk.PhotoImage(im)
        self.wave_cv.delete("all")
        self.wave_cv.create_image(0, 0, anchor="nw", image=self.imgrefs["wave"])
        self.sound_info.configure(text="● Идёт запись: %.1f с" % (len(a) / SR_WORK))

    def close(self):
        try:
            if self.rec.recording():
                self.rec.stop()
            stop_audio()
            if self.store.dirty:
                self.store.save_current()
        except Exception as e:
            logger.exception("Не удалось сохранить при выходе")
        self.root.destroy()

    def run(self):
        self.root.mainloop()


def main():
    try:
        App().run()
    except Exception as e:
        import traceback
        traceback.print_exc()
        logger.critical("Не удалось запустить приложение: %s", e)
        print("Ошибка запуска:", e)


if __name__ == "__main__":
    main()