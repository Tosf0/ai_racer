"""Drawing of the track, cars, sensors and dashboard (pygame). Can draw several cars at once (races)."""
from math import cos, sin

import numpy as np
import pygame

from .track import track_info

GRASS = (46, 104, 50)
ASPHALT = (72, 72, 76)
LINE = (235, 235, 235)
KERB = (205, 35, 35)
PANEL = (15, 15, 20, 190)
CAR_COLORS = [(230, 40, 40), (40, 120, 240), (250, 200, 40), (40, 200, 120), (200, 80, 220), (255, 140, 0)]


def fmt_lap(t) -> str:
    if t is None:
        return "-:--.---"
    m, s = divmod(t, 60)
    return f"{int(m)}:{s:06.3f}"


class Renderer:
    def __init__(self, width: int = 1280, height: int = 800, human: bool = True, title: str = "AI Racer"):
        pygame.init()
        self.W, self.H, self.human = width, height, human
        if human:
            self.screen = pygame.display.set_mode((width, height))
            pygame.display.set_caption(title)
        else:
            self.screen = pygame.Surface((width, height))
        self.zoom = 3.5  # pixels per metre
        self.font = pygame.font.SysFont("consolas", 16)
        self.font_mid = pygame.font.SysFont("consolas", 22, bold=True)
        self.font_big = pygame.font.SysFont("consolas", 40, bold=True)
        self.clock = pygame.time.Clock()
        self._minimaps = {}

    def zoom_by(self, factor: float):
        self.zoom = float(np.clip(self.zoom * factor, 0.12, 20.0))

    def close(self):
        if self.human:
            pygame.display.quit()

    # ------------------------------------------------------------------
    def _to_screen(self, pts, cam):
        return np.stack([self.W / 2 + (pts[..., 0] - cam[0]) * self.zoom,
                         self.H / 2 - (pts[..., 1] - cam[1]) * self.zoom], axis=-1)

    def draw(self, track, cars, focus: int = 0, hud=None, message=None, fps=None, boards=None):
        """cars = list of dicts from RacingEnv.car_view(); the camera follows car `focus`.
        boards = braking boards [(x, y, text)] from Track.boards()."""
        if self.human:
            pygame.event.pump()
        scr = self.screen
        scr.fill(GRASS)
        cam = (cars[focus]["x"], cars[focus]["y"])
        self._draw_track(track, cam)
        if boards:
            self._draw_boards(boards, cam)
        for car in cars:
            if car.get("rays") is not None:
                self._draw_rays(car, cam)
        for car in cars:
            self._draw_car(car, cam, label=len(cars) > 1)
        self._draw_minimap(track, cars)
        if hud:
            self._draw_hud(hud)
        if message:
            txt = self.font_mid.render(message, True, (255, 230, 80))
            bg = pygame.Surface((txt.get_width() + 30, txt.get_height() + 14), pygame.SRCALPHA)
            bg.fill((120, 0, 0, 200))
            scr.blit(bg, (self.W / 2 - bg.get_width() / 2, 90))
            scr.blit(txt, (self.W / 2 - txt.get_width() / 2, 97))
        if self.human:
            pygame.display.flip()
            if fps:
                self.clock.tick(fps)
            return None
        return np.transpose(pygame.surfarray.array3d(scr), (1, 0, 2))

    # ------------------------------------------------------------------
    def _draw_track(self, track, cam):
        scr = self.screen
        L = self._to_screen(track.left, cam)
        R = self._to_screen(track.right, cam)
        m = 60
        inside = lambda P: (P[:, 0] > -m) & (P[:, 0] < self.W + m) & (P[:, 1] > -m) & (P[:, 1] < self.H + m)
        vis = inside(L) | inside(R)
        vis |= np.roll(vis, -1)
        idx = np.nonzero(vis)[0]
        Ll, Rl = L.tolist(), R.tolist()
        n = track.n
        for i in idx:
            j = (i + 1) % n
            pygame.draw.polygon(scr, ASPHALT, (Ll[i], Ll[j], Rl[j], Rl[i]))
        lw = max(1, int(self.zoom * 0.5))
        kerb = np.abs(track.curvature) > 1 / 250
        for i in idx:
            j = (i + 1) % n
            col = (KERB if i % 2 == 0 else LINE) if kerb[i] else LINE
            pygame.draw.line(scr, col, Ll[i], Ll[j], lw)
            pygame.draw.line(scr, col, Rl[i], Rl[j], lw)
        # start / finish - chequered line
        a, b = np.array(Ll[0]), np.array(Rl[0])
        steps = 10
        for k in range(steps):
            p0 = a + (b - a) * k / steps
            p1 = a + (b - a) * (k + 1) / steps
            pygame.draw.line(scr, (255, 255, 255) if k % 2 else (20, 20, 20), p0, p1, max(3, int(self.zoom * 1.5)))

    def _draw_boards(self, boards, cam):
        pts = self._to_screen(np.array([[b[0], b[1]] for b in boards]), cam)
        w, h = 20, 26
        for (sx, sy), (_, _, text) in zip(pts, boards):
            if -w < sx < self.W + w and -h < sy < self.H + h:
                rect = pygame.Rect(sx - w / 2, sy - h / 2, w, h)
                pygame.draw.rect(self.screen, (250, 250, 250), rect)
                pygame.draw.rect(self.screen, (20, 20, 20), rect, 2)
                t = self.font_mid.render(text, True, (20, 20, 20))
                self.screen.blit(t, (sx - t.get_width() / 2, sy - t.get_height() / 2))

    def _draw_rays(self, car, cam):
        o = self._to_screen(np.array([car["x"], car["y"]]), cam)
        ends = self._to_screen(car["rays"], cam)
        for e, d in zip(ends, car["ray_dist"]):
            r = float(np.clip(d / car["ray_range"], 0, 1)) ** 0.5
            col = (int(255 * (1 - r)), int(220 * r), 60)
            pygame.draw.line(self.screen, col, o, e, 1)
            if d < car["ray_range"]:
                pygame.draw.circle(self.screen, col, e, 3)

    def _draw_car(self, car, cam, label=False):
        c, s = cos(car["yaw"]), sin(car["yaw"])
        scale = max(self.zoom, 1.5)  # the car stays visible when zoomed out
        hl, hw = car["length"] / 2 * scale, car["width"] / 2 * scale
        cx, cy = self._to_screen(np.array([car["x"], car["y"]]), cam)
        rot = lambda px, py: (cx + px * c - py * s, cy - (px * s + py * c))
        body = [rot(hl, hw * 0.6), rot(hl, -hw * 0.6), rot(-hl, -hw), rot(-hl, hw)]
        pygame.draw.polygon(self.screen, car["color"], body)
        pygame.draw.polygon(self.screen, (20, 20, 20), body, 1)
        pygame.draw.line(self.screen, (255, 255, 255), rot(hl * 0.2, 0), rot(hl, 0), max(1, int(scale * 0.4)))
        if label and car.get("name"):
            t = self.font.render(car["name"], True, (255, 255, 255))
            self.screen.blit(t, (cx + 10, cy - 22))

    def _draw_minimap(self, track, cars):
        box_w, box_h, pad = 260, 190, 12
        if track.name not in self._minimaps:
            lo, hi = track.center.min(0), track.center.max(0)
            sc = min((box_w - 2 * pad) / (hi[0] - lo[0]), (box_h - 2 * pad) / (hi[1] - lo[1]))
            to_mini = lambda P: np.stack([pad + (P[..., 0] - lo[0]) * sc,
                                          box_h - pad - (P[..., 1] - lo[1]) * sc], -1)
            surf = pygame.Surface((box_w, box_h), pygame.SRCALPHA)
            surf.fill(PANEL)
            pygame.draw.lines(surf, (200, 200, 200), True, to_mini(track.center).tolist(), 3)
            pygame.draw.circle(surf, (255, 255, 255), to_mini(track.center[0]).tolist(), 4)
            name = self.font.render(track_info(track.name)["name"], True, (255, 255, 255))
            surf.blit(name, (8, 4))
            self._minimaps[track.name] = (surf, to_mini)
        surf, to_mini = self._minimaps[track.name]
        x0 = self.W - box_w - 10
        self.screen.blit(surf, (x0, 10))
        for car in cars:
            p = to_mini(np.array([car["x"], car["y"]]))
            pygame.draw.circle(self.screen, car["color"], (x0 + p[0], 10 + p[1]), 5)

    def _bar(self, x, y, w, h, frac, color, centered=False):
        pygame.draw.rect(self.screen, (60, 60, 60), (x, y, w, h))
        if centered:
            mid = x + w / 2
            fw = frac * w / 2
            pygame.draw.rect(self.screen, color, (mid + min(fw, 0.0), y, abs(fw), h))  # + right, - left
            pygame.draw.line(self.screen, (200, 200, 200), (mid, y), (mid, y + h))
        else:
            pygame.draw.rect(self.screen, color, (x, y, float(np.clip(frac, 0, 1)) * w, h))

    def _draw_hud(self, h):
        n_lines = len(h.get("next_corners", [])) + len(h.get("extra_lines", []))
        panel = pygame.Surface((370, 262 + 18 * n_lines + 16), pygame.SRCALPHA)
        panel.fill(PANEL)
        self.screen.blit(panel, (10, 10))
        x, y = 22, 18
        txt = lambda s, f=self.font, col=(230, 230, 230): self.screen.blit(f.render(s, True, col), (x, y))
        txt(f"{h['speed_kmh']:5.0f} km/h", self.font_big)
        y += 50
        valid_col = (230, 230, 230) if not h.get("offtrack") else (255, 120, 120)
        txt(f"Lap {h['laps_done'] + 1}   {fmt_lap(h['lap_time'])}", self.font_mid, valid_col)
        y += 30
        last = fmt_lap(h["last_lap"]) + ("" if h.get("last_lap_valid", True) else " (invalid)")
        txt(f"Last:     {last}")
        y += 20
        txt(f"Best:     {fmt_lap(h['best_lap'])}", col=(120, 230, 120))
        y += 20
        txt(f"Lap done: {h['lap_progress'] * 100:5.1f} %")
        y += 28
        usage = h["grip_usage"]
        col = (80, 200, 80) if usage < 0.85 else (240, 200, 40) if usage <= 1.0 else (240, 60, 60)
        txt("Tyres" + ("  SLIDING!" if usage > 1.0 else ""), col=col)
        self._bar(x + 120, y + 3, 180, 12, usage, col)
        y += 22
        txt("Steering")
        self._bar(x + 120, y + 3, 180, 12, -h["steer"], (120, 170, 255), centered=True)
        y += 22
        txt("Throttle / brake")
        self._bar(x + 120, y + 3, 180, 12, h["pedal"], (80, 200, 80) if h["pedal"] >= 0 else (230, 60, 60),
                  centered=True)
        y += 22
        txt(f"G-force: lateral {abs(h['g_lat']):3.1f} g, longitudinal {h['g_long']:+4.1f} g")
        y += 20
        txt(f"Track grip: {h['grip'] * 100:3.0f} %")
        y += 20
        for k, (dist, c) in enumerate(h.get("next_corners", [])):
            side = "left " if c.direction > 0 else "right"
            where = "  IN CORNER" if dist == 0 else f"in {dist:4.0f} m"
            col = (255, 200, 60) if k == 0 and 0 < dist < 300 else (200, 200, 200)
            txt(f"{'Corner' if k == 0 else 'Then  '} {where}, {side}, r {c.min_radius:3.0f} m", col=col)
            y += 18
        y += 8
        for line in h.get("extra_lines", []):
            txt(line, col=(180, 180, 180))
            y += 18
