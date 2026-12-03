"""Závodní trať z databáze TUMFTM (středová čára + šířka vlevo/vpravo, bod zhruba po 5 m).

Zdroj dat: https://github.com/TUMFTM/racetrack-database (LGPL-3.0, viz tracks/LICENSE_TUMFTM.txt)
Novou trať přidáš tak, že její CSV nakopíruješ do složky tracks/.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TRACKS_DIR = Path(__file__).resolve().parent.parent / "tracks"


def available_tracks() -> list[str]:
    return sorted(p.stem for p in TRACKS_DIR.glob("*.csv"))


def track_info(name: str | None = None) -> dict:
    """Popisky tratí z tracks/tracks.json: {"name": celý název, "location": lokalita, "f1": v kalendáři F1}.
    Bez argumentu vrátí popisky všech dostupných tratí. Chybějící trať dostane název podle souboru."""
    meta_file = TRACKS_DIR / "tracks.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
    get = lambda n: {"name": n, "location": "", "f1": False, **meta.get(n, {})}
    return get(name) if name else {n: get(n) for n in available_tracks()}


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


@dataclass
class Corner:
    """Zatáčka nalezená automaticky ze zakřivení trati."""
    entry_s: float      # kde zatáčka začíná [m od startu]
    length: float       # délka zatáčky [m]
    apex_s: float       # nejostřejší místo (vrchol)
    min_radius: float   # nejmenší poloměr [m] - čím menší, tím ostřejší
    direction: int      # +1 = doleva, -1 = doprava
    gap_before: float   # délka rovinky před zatáčkou (od konce předchozí) [m]


BOARD_DISTANCES = (300, 200, 100)  # brzdné tabule před zatáčkou [m]


@dataclass
class TrackPos:
    """Kde na trati se něco nachází."""
    idx: int          # index úseku středové čáry
    s: float          # vzdálenost od startu po středové čáře [m]
    lateral: float    # boční odchylka od středu [m], + = vlevo
    w_left: float     # šířka trati vlevo od středu v tomto místě [m]
    w_right: float    # šířka trati vpravo od středu [m]
    heading: float    # směr trati v tomto místě [rad]


class Track:
    def __init__(self, name: str):
        data = np.loadtxt(TRACKS_DIR / f"{name}.csv", delimiter=",", comments="#")
        self.name = name
        self.center = data[:, :2].copy()
        self.w_right = data[:, 2].copy()
        self.w_left = data[:, 3].copy()
        self.n = len(self.center)

        seg = np.roll(self.center, -1, axis=0) - self.center
        self.seg_len = np.linalg.norm(seg, axis=1)
        self.tangent = seg / self.seg_len[:, None]
        self.heading = np.arctan2(self.tangent[:, 1], self.tangent[:, 0])
        self.s = np.concatenate([[0.0], np.cumsum(self.seg_len)[:-1]])
        self.length = float(self.seg_len.sum())

        # okraje trati: normála v bodě = průměr sousedních úseků (hladší okraje)
        t_pt = self.tangent + np.roll(self.tangent, 1, axis=0)
        t_pt /= np.linalg.norm(t_pt, axis=1, keepdims=True)
        normal = np.stack([-t_pt[:, 1], t_pt[:, 0]], axis=1)  # ukazuje doleva
        self.left = self.center + normal * self.w_left[:, None]
        self.right = self.center - normal * self.w_right[:, None]

        # zakřivení [1/m] (+ = levotočivá), vyhlazené přes ~25 m
        dh = wrap_angle(self.heading - np.roll(self.heading, 1))
        k = dh / (0.5 * (self.seg_len + np.roll(self.seg_len, 1)))
        win = 5
        padded = np.concatenate([k[-win:], k, k[:win]])
        self.curvature = np.convolve(padded, np.ones(win) / win, mode="same")[win:-win]

    # ------------------------------------------------------------------
    def find_corners(self, radius: float = 150.0, merge_gap: float = 20.0, min_length: float = 15.0):
        """Najde zatáčky = souvislé úseky s poloměrem < `radius` a stejným směrem.
        Úseky stejného směru oddělené méně než `merge_gap` m spojí, kratší než `min_length` m zahodí."""
        k = self.curvature
        sharp = np.abs(k) > 1.0 / radius
        if sharp.all() or not sharp.any():
            return []
        start = int(np.argmin(sharp))  # začneme na rovném místě, ať se zatáčka přes start nerozdělí
        order = (start + np.arange(self.n)) % self.n
        runs = []  # [první index, poslední index, směr] v pořadí od `start`
        for i in order:
            if not sharp[i]:
                continue
            d = 1 if k[i] > 0 else -1
            prev = runs[-1] if runs else None
            if prev and prev[2] == d and (self.s[i] - self.s[prev[1]]) % self.length <= merge_gap + 5.5:
                prev[1] = i
            else:
                runs.append([i, i, d])
        corners = []
        for a, b, d in runs:
            entry = float(self.s[a])
            length = float((self.s[b] + self.seg_len[b] - entry) % self.length)
            if length < min_length:
                continue
            idx = (a + np.arange((b - a) % self.n + 1)) % self.n
            apex = int(idx[np.argmax(np.abs(k[idx]))])
            corners.append(Corner(entry, length, float(self.s[apex]), float(1 / abs(k[apex])), d, 0.0))
        corners.sort(key=lambda c: c.entry_s)
        for i, c in enumerate(corners):
            prev = corners[i - 1]
            c.gap_before = float((c.entry_s - (prev.entry_s + prev.length)) % self.length)
        return corners

    def corner_arrays(self, radius: float = 150.0):
        """Zatáčky jako numpy pole (rychlé hledání dalších zatáček za jízdy), s cache."""
        cache = self.__dict__.setdefault("_corner_cache", {})
        if radius not in cache:
            cs = self.find_corners(radius)
            cache[radius] = (cs, {
                "entry": np.array([c.entry_s for c in cs]),
                "length": np.array([c.length for c in cs]),
                "dir": np.array([c.direction for c in cs], dtype=float),
                "rmin": np.array([c.min_radius for c in cs]),
            })
        return cache[radius]

    def next_corners(self, s: float, count: int = 2, radius: float = 150.0):
        """Vrátí `count` nejbližších zatáček před autem: seznam (vzdálenost k začátku [m], Corner).
        Když auto v zatáčce právě je, má vzdálenost 0."""
        cs, a = self.corner_arrays(radius)
        if not cs:
            return []
        inside = ((s - a["entry"]) % self.length) < a["length"]
        d = np.where(inside, 0.0, (a["entry"] - s) % self.length)
        order = np.argsort(d)[:count]
        return [(float(d[i]), cs[i]) for i in order]

    def boards(self, radius: float = 150.0, offset: float = 3.0):
        """Brzdné tabule 300/200/100 m před zatáčkami, na vnější straně trati.
        Tabule se dá jen tam, kde je před zatáčkou dost dlouhá rovinka. Vrací [(x, y, text)]."""
        out = []
        for c in self.corner_arrays(radius)[0]:
            for dist in BOARD_DISTANCES:
                if dist >= c.gap_before:
                    continue
                s = (c.entry_s - dist) % self.length
                i = int(np.searchsorted(self.s, s, side="right") - 1)
                normal = np.array([-self.tangent[i, 1], self.tangent[i, 0]])  # doleva
                side = -c.direction  # vnější strana zatáčky
                w = self.w_left[i] if side > 0 else self.w_right[i]
                p = self.point_at(s) + normal * side * (w + offset)
                out.append((float(p[0]), float(p[1]), str(dist // 100)))
        return out

    def project(self, p, hint: int | None = None, back: int = 10, ahead: int = 40) -> TrackPos:
        """Najde nejbližší místo na středové čáře. `hint` = poslední známý úsek (rychlé lokální hledání)."""
        idx = np.arange(self.n) if hint is None else (hint + np.arange(-back, ahead)) % self.n
        a, d, L = self.center[idx], self.tangent[idx], self.seg_len[idx]
        rel = p - a
        t = np.clip(np.einsum("ij,ij->i", rel, d), 0.0, L)
        diff = rel - d * t[:, None]
        k = int(np.argmin(np.einsum("ij,ij->i", diff, diff)))
        i, j = int(idx[k]), int((idx[k] + 1) % self.n)
        frac = t[k] / L[k]
        return TrackPos(
            idx=i,
            s=float(self.s[i] + t[k]),
            lateral=float(_cross(d[k], rel[k])),
            w_left=float(self.w_left[i] * (1 - frac) + self.w_left[j] * frac),
            w_right=float(self.w_right[i] * (1 - frac) + self.w_right[j] * frac),
            heading=float(self.heading[i]),
        )

    def point_at(self, s: float) -> np.ndarray:
        """Bod na středové čáře ve vzdálenosti s od startu."""
        s %= self.length
        i = int(np.searchsorted(self.s, s, side="right") - 1)
        return self.center[i] + self.tangent[i] * (s - self.s[i])

    def raycast(self, origin, angles, max_range: float, hint: int, back: int = 30, ahead: int = 110):
        """Vzdálenost od `origin` k okraji trati ve směrech `angles` (paprsky senzorů).
        Kontroluje jen okraje v okolí auta (~150 m za ním, ~550 m před ním)."""
        idx = (hint + np.arange(-back, ahead)) % self.n
        nxt = (idx + 1) % self.n
        A = np.concatenate([self.left[idx], self.right[idx]])
        E = np.concatenate([self.left[nxt], self.right[nxt]]) - A
        R = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        AO = A - origin
        # průsečík paprsku o + t*r s úsečkou a + u*e
        denom = R[:, None, 0] * E[None, :, 1] - R[:, None, 1] * E[None, :, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (AO[None, :, 0] * E[None, :, 1] - AO[None, :, 1] * E[None, :, 0]) / denom
            u = (AO[None, :, 0] * R[:, None, 1] - AO[None, :, 1] * R[:, None, 0]) / denom
        hit = (np.abs(denom) > 1e-9) & (t > 0) & (u >= 0) & (u <= 1)
        t = np.where(hit, t, np.inf)
        return np.minimum(t.min(axis=1), max_range)
