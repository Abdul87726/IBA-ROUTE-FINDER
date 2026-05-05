"""
visualizer.py
Pygame visualizer for IBA Campus Route Finder
CSE307 - Introduction to Artificial Intelligence | IBA Karachi
Abdul Hadi Jawed (31627)

Controls:
  Click a node    -> set Start (green)
  Click again     -> set End (red)
  A               -> run A* only
  D               -> run Dijkstra only
  B               -> run Both
  T               -> toggle Traffic
  R               -> Reset
  ESC             -> Quit
"""

import pygame
import sys
import math
import random
import time

from algorithms import (
    NODES, EDGES, KEY_NODES,
    build_adjacency, astar, dijkstra,
    euclidean_heuristic
)

# ── Window ────────────────────────────────────────────────────────────────────
WIDTH, HEIGHT = 1000, 680
MAP_W, MAP_H   = 880, 500
MAP_X, MAP_Y   = 60, 100
PANEL_Y        = MAP_Y + MAP_H + 10

# ── Colors ────────────────────────────────────────────────────────────────────
BG          = (7,   9,  15)
MAP_BG      = (8,  15,  26)
MAP_BORDER  = (30, 58,  95)
ROAD        = (26, 45,  69)
ROAD_HEAVY  = (74, 28,  28)
ROAD_MED    = (61, 42,  10)
NODE_DEF    = (15, 30,  50)
NODE_STR    = (21, 128,  61)
NODE_STR_B  = (34, 197,  94)
NODE_END    = (190, 18,  60)
NODE_END_B  = (244, 63,  94)
NODE_KEY    = (15, 39,  68)
NODE_KEY_B  = (37, 99, 235)
NODE_A      = (29, 78, 216)
NODE_A_B    = (59,130,246)
NODE_D      = (154, 52, 18)
NODE_D_B    = (249,115, 22)
NODE_BOTH   = (76, 29,149)
NODE_BOTH_B = (168, 85,247)
PATH_A      = (59, 130,246)
PATH_D      = (249,115, 22)
EXP_A       = (168, 85,247, 80)
EXP_D       = (245,158,  11, 80)
TEXT_MAIN   = (241,245,249)
TEXT_MUTED  = (100,116,139)
TEXT_KEY    = (147,197,253)
PANEL_BG    = (14, 17, 23)
PANEL_BDR   = (30, 41, 58)
BLUE_ACC    = (59, 130,246)
GREEN_ACC   = (34, 197, 94)
RED_ACC     = (244, 63, 94)
ORANGE_ACC  = (249,115, 22)

# ── Fonts ─────────────────────────────────────────────────────────────────────
pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("IBA Route Finder  |  A* vs Dijkstra  |  CSE307")

font_sm  = pygame.font.SysFont("Arial", 11)
font_md  = pygame.font.SysFont("Arial", 13)
font_lg  = pygame.font.SysFont("Arial", 15, bold=True)
font_xl  = pygame.font.SysFont("Arial", 22, bold=True)
font_hdr = pygame.font.SysFont("Arial", 26, bold=True)


# ── State ─────────────────────────────────────────────────────────────────────
state = {
    "start": -1,
    "end":   -1,
    "phase": 0,          # 0 = pick start, 1 = pick end
    "algo":  "astar",    # astar | dijkstra | both
    "traffic": False,
    "traffic_w": {},
    "a_result": None,
    "d_result": None,
    "anim_step": 0,
    "animating": False,
    "anim_start_time": 0,
    "status": "Click a building to set Start",
    "hover": -1,
}


# ── Helpers ───────────────────────────────────────────────────────────────────
def edge_key(a, b):
    return (min(a, b), max(a, b))


def map_to_screen(x, y):
    """Convert map node coordinates to screen coordinates."""
    sx = MAP_X + int(x * MAP_W / 880)
    sy = MAP_Y + int(y * MAP_H / 540)
    return sx, sy


def get_node_at(mx, my):
    """Return node id at mouse position, or -1."""
    for n in NODES:
        sx, sy = map_to_screen(n["x"], n["y"])
        if math.sqrt((mx - sx)**2 + (my - sy)**2) < 18:
            return n["id"]
    return -1


def in_path(a, b, path):
    for i in range(len(path) - 1):
        if (path[i] == a and path[i+1] == b) or (path[i] == b and path[i+1] == a):
            return True
    return False


def generate_traffic():
    tw = {}
    for a, b, _ in EDGES:
        if random.random() < 0.4:
            tw[edge_key(a, b)] = 1.5 + random.random() * 1.5
    return tw


def draw_text_centered(surf, text, font, color, cx, cy):
    s = font.render(text, True, color)
    r = s.get_rect(center=(cx, cy))
    surf.blit(s, r)


def draw_text(surf, text, font, color, x, y):
    s = font.render(text, True, color)
    surf.blit(s, (x, y))


def draw_arrow(surf, x1, y1, x2, y2, color, lw, offset=0):
    """Draw a line from (x1,y1) to (x2,y2) with optional perpendicular offset."""
    dx, dy = x2 - x1, y2 - y1
    length = math.sqrt(dx*dx + dy*dy) or 1
    ox = -dy / length * offset
    oy = dx / length * offset
    pygame.draw.line(surf, color,
                     (int(x1+ox), int(y1+oy)),
                     (int(x2+ox), int(y2+oy)), lw)


# ── Draw Map ──────────────────────────────────────────────────────────────────
def draw_map():
    s = state
    ar = s["a_result"]
    dr = s["d_result"]
    step = s["anim_step"]

    a_path = ar["path"] if ar else []
    d_path = dr["path"] if dr else []
    a_exp  = ar["explored"][:step] if ar else []
    d_exp  = dr["explored"][:step] if dr else []

    # Map background
    pygame.draw.rect(screen, MAP_BG, (MAP_X, MAP_Y, MAP_W, MAP_H))
    pygame.draw.rect(screen, MAP_BORDER, (MAP_X, MAP_Y, MAP_W, MAP_H), 1)

    # Campus label
    lbl = font_sm.render("IBA KARACHI CAMPUS", True, (60, 80, 110))
    screen.blit(lbl, (MAP_X + 10, MAP_Y + 10))

    # Draw edges
    for a, b, w in EDGES:
        na = NODES[a]; nb = NODES[b]
        ax, ay = map_to_screen(na["x"], na["y"])
        bx, by = map_to_screen(nb["x"], nb["y"])
        k = edge_key(a, b)
        mult = s["traffic_w"].get(k, 1.0)
        in_a = in_path(a, b, a_path)
        in_d = in_path(a, b, d_path)

        if in_a and in_d:
            draw_arrow(screen, ax, ay, bx, by, PATH_A, 4, -3)
            draw_arrow(screen, ax, ay, bx, by, PATH_D, 4, 3)
        elif in_a:
            draw_arrow(screen, ax, ay, bx, by, PATH_A, 4, 0)
        elif in_d:
            draw_arrow(screen, ax, ay, bx, by, PATH_D, 4, 0)
        else:
            rc = ROAD_HEAVY if mult > 2 else ROAD_MED if mult > 1.4 else ROAD
            draw_arrow(screen, ax, ay, bx, by, rc, 2, 0)
            # Weight label
            mx2 = (ax + bx) // 2
            my2 = (ay + by) // 2
            fw = round(w * mult, 1)
            wc = ORANGE_ACC if mult > 1 else (40, 70, 100)
            wlbl = font_sm.render(f"{fw}m", True, wc)
            screen.blit(wlbl, (mx2 - wlbl.get_width()//2, my2 - 14))

    # Explored rings (semi-transparent surface)
    exp_surf = pygame.Surface((MAP_W, MAP_H), pygame.SRCALPHA)
    for nid in d_exp:
        nd = NODES[nid]
        sx, sy = map_to_screen(nd["x"], nd["y"])
        pygame.draw.circle(exp_surf, (249, 115, 22, 50), (sx - MAP_X, sy - MAP_Y), 20)
        pygame.draw.circle(exp_surf, (249, 115, 22, 100), (sx - MAP_X, sy - MAP_Y), 20, 1)
    for nid in a_exp:
        nd = NODES[nid]
        sx, sy = map_to_screen(nd["x"], nd["y"])
        pygame.draw.circle(exp_surf, (168, 85, 247, 50), (sx - MAP_X, sy - MAP_Y), 20)
        pygame.draw.circle(exp_surf, (168, 85, 247, 100), (sx - MAP_X, sy - MAP_Y), 20, 1)
    screen.blit(exp_surf, (MAP_X, MAP_Y))

    # Draw nodes
    for n in NODES:
        sx, sy = map_to_screen(n["x"], n["y"])
        nid = n["id"]
        is_start = nid == s["start"]
        is_end   = nid == s["end"]
        in_a2    = nid in a_path
        in_d2    = nid in d_path
        is_key   = nid in KEY_NODES
        is_hov   = nid == s["hover"]

        if is_start:
            fill, stroke, r = NODE_STR, NODE_STR_B, 13
        elif is_end:
            fill, stroke, r = NODE_END, NODE_END_B, 13
        elif in_a2 and in_d2:
            fill, stroke, r = NODE_BOTH, NODE_BOTH_B, 11
        elif in_a2:
            fill, stroke, r = NODE_A, NODE_A_B, 11
        elif in_d2:
            fill, stroke, r = NODE_D, NODE_D_B, 11
        elif is_key:
            fill, stroke, r = NODE_KEY, NODE_KEY_B, 12
        elif is_hov:
            fill, stroke, r = (20, 50, 80), BLUE_ACC, 12
        else:
            fill, stroke, r = NODE_DEF, (30, 60, 100), 9

        # Glow
        if is_start or is_end or is_key or in_a2 or in_d2:
            glow_surf = pygame.Surface((60, 60), pygame.SRCALPHA)
            gc = (34,197,94,30) if is_start else (244,63,94,30) if is_end else (59,130,246,20)
            pygame.draw.circle(glow_surf, gc, (30, 30), 28)
            screen.blit(glow_surf, (sx - 30, sy - 30))

        pygame.draw.circle(screen, fill, (sx, sy), r)
        pygame.draw.circle(screen, stroke, (sx, sy), r, 2 if is_start or is_end else 1)

        # Label
        lx, ly = sx, sy - r - 8
        if n["y"] < 160:
            ly = sy + r + 12
        tc = NODE_STR_B if is_start else NODE_END_B if is_end else \
             TEXT_KEY if is_key else TEXT_MAIN if (in_a2 or in_d2) else TEXT_MUTED
        lbl = font_sm.render(n["short"], True, tc)
        screen.blit(lbl, (lx - lbl.get_width()//2, ly))


# ── Draw Panel ────────────────────────────────────────────────────────────────
def draw_panel():
    s = state
    ar = s["a_result"]
    dr = s["d_result"]

    pygame.draw.rect(screen, PANEL_BG, (0, PANEL_Y, WIDTH, HEIGHT - PANEL_Y))
    pygame.draw.line(screen, PANEL_BDR, (0, PANEL_Y), (WIDTH, PANEL_Y), 1)

    # A* stats
    pygame.draw.rect(screen, (14, 25, 45), (MAP_X, PANEL_Y + 10, 380, 100), border_radius=8)
    draw_text(screen, "A* SEARCH", font_md, BLUE_ACC, MAP_X + 12, PANEL_Y + 16)
    if ar:
        route_str = " > ".join(NODES[i]["short"] for i in ar["path"]) if ar["path"] else "No path"
        draw_text(screen, f"Route:    {route_str}", font_sm, TEXT_MUTED, MAP_X + 12, PANEL_Y + 36)
        draw_text(screen, f"Cost:     {ar['cost']} min" if ar["cost"] else "Cost: -", font_sm, TEXT_MUTED, MAP_X + 12, PANEL_Y + 52)
        draw_text(screen, f"Explored: {len(ar['explored'])} nodes", font_sm, TEXT_MUTED, MAP_X + 12, PANEL_Y + 68)
        draw_text(screen, "Heuristic: Euclidean distance", font_sm, TEXT_MUTED, MAP_X + 12, PANEL_Y + 84)
    else:
        draw_text(screen, "Run a search to see stats", font_sm, (50, 70, 100), MAP_X + 12, PANEL_Y + 50)

    # Dijkstra stats
    pygame.draw.rect(screen, (30, 18, 8), (MAP_X + 400, PANEL_Y + 10, 380, 100), border_radius=8)
    draw_text(screen, "DIJKSTRA", font_md, ORANGE_ACC, MAP_X + 412, PANEL_Y + 16)
    if dr:
        route_str = " > ".join(NODES[i]["short"] for i in dr["path"]) if dr["path"] else "No path"
        draw_text(screen, f"Route:    {route_str}", font_sm, TEXT_MUTED, MAP_X + 412, PANEL_Y + 36)
        draw_text(screen, f"Cost:     {dr['cost']} min" if dr["cost"] else "Cost: -", font_sm, TEXT_MUTED, MAP_X + 412, PANEL_Y + 52)
        draw_text(screen, f"Explored: {len(dr['explored'])} nodes", font_sm, TEXT_MUTED, MAP_X + 412, PANEL_Y + 68)
        draw_text(screen, "Heuristic: None (uninformed)", font_sm, TEXT_MUTED, MAP_X + 412, PANEL_Y + 84)
    else:
        draw_text(screen, "Run a search to see stats", font_sm, (60, 40, 20), MAP_X + 412, PANEL_Y + 50)

    # Controls hint
    ctrl = "[A] A*   [D] Dijkstra   [B] Both   [T] Traffic   [R] Reset   [ESC] Quit"
    draw_text_centered(screen, ctrl, font_sm, TEXT_MUTED, WIDTH // 2, PANEL_Y + 120)

    # Status
    draw_text_centered(screen, s["status"], font_md, TEXT_MAIN, WIDTH // 2, PANEL_Y + 140)

    # Traffic indicator
    tc = GREEN_ACC if s["traffic"] else TEXT_MUTED
    draw_text(screen, f"Traffic: {'ON' if s['traffic'] else 'OFF'}", font_md, tc, WIDTH - 140, PANEL_Y + 16)

    # Algorithm indicator
    ac = {"astar": BLUE_ACC, "dijkstra": ORANGE_ACC, "both": GREEN_ACC}
    an = {"astar": "A*", "dijkstra": "Dijkstra", "both": "Both"}
    draw_text(screen, f"Mode: {an[s['algo']]}", font_md, ac[s["algo"]], WIDTH - 140, PANEL_Y + 36)


# ── Draw Header ───────────────────────────────────────────────────────────────
def draw_header():
    pygame.draw.rect(screen, (10, 14, 22), (0, 0, WIDTH, MAP_Y - 5))
    draw_text_centered(screen, "IBA ROUTE FINDER", font_hdr, TEXT_MAIN, WIDTH // 2, 30)
    draw_text_centered(screen, "A* Search  vs  Dijkstra  |  CSE307 - Introduction to AI  |  IBA Karachi", font_sm, TEXT_MUTED, WIDTH // 2, 58)
    draw_text_centered(screen, "Abdul Hadi Jawed (31627)", font_sm, (70, 90, 120), WIDTH // 2, 76)
    pygame.draw.line(screen, (30, 58, 95), (MAP_X, MAP_Y - 5), (MAP_X + MAP_W, MAP_Y - 5), 1)


# ── Run Search ────────────────────────────────────────────────────────────────
def run_search():
    s = state
    if s["start"] < 0 or s["end"] < 0:
        s["status"] = "Select start and end first"
        return
    if s["start"] == s["end"]:
        s["status"] = "Start and end must be different"
        return

    adj = build_adjacency(EDGES, s["traffic_w"])

    if s["algo"] in ("astar", "both"):
        s["a_result"] = astar(s["start"], s["end"], adj)
    else:
        s["a_result"] = None

    if s["algo"] in ("dijkstra", "both"):
        s["d_result"] = dijkstra(s["start"], s["end"], adj)
    else:
        s["d_result"] = None

    s["anim_step"] = 0
    s["animating"] = True
    s["anim_start_time"] = time.time()
    s["status"] = "Searching campus..."


# ── Main Loop ─────────────────────────────────────────────────────────────────
def main():
    clock = pygame.time.Clock()
    s = state

    while True:
        clock.tick(60)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); sys.exit()

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit(); sys.exit()
                elif event.key == pygame.K_a:
                    s["algo"] = "astar"
                    s["status"] = "Mode: A* Search"
                elif event.key == pygame.K_d:
                    s["algo"] = "dijkstra"
                    s["status"] = "Mode: Dijkstra"
                elif event.key == pygame.K_b:
                    s["algo"] = "both"
                    s["status"] = "Mode: Both algorithms"
                elif event.key == pygame.K_t:
                    s["traffic"] = not s["traffic"]
                    s["traffic_w"] = generate_traffic() if s["traffic"] else {}
                    s["status"] = f"Traffic {'ON' if s['traffic'] else 'OFF'}"
                elif event.key == pygame.K_r:
                    s["start"] = -1; s["end"] = -1; s["phase"] = 0
                    s["a_result"] = None; s["d_result"] = None
                    s["animating"] = False; s["anim_step"] = 0
                    s["status"] = "Click a building to set Start"
                elif event.key == pygame.K_RETURN or event.key == pygame.K_SPACE:
                    run_search()

            if event.type == pygame.MOUSEMOTION:
                mx, my = event.pos
                s["hover"] = get_node_at(mx, my)

            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mx, my = event.pos
                n = get_node_at(mx, my)
                if n >= 0:
                    if s["phase"] == 0 or s["start"] < 0:
                        s["start"] = n
                        s["phase"] = 1
                        s["status"] = f"Start: {NODES[n]['name']}  |  Now click destination"
                        s["a_result"] = None; s["d_result"] = None
                        s["animating"] = False; s["anim_step"] = 0
                    else:
                        if n != s["start"]:
                            s["end"] = n
                            s["phase"] = 0
                            s["status"] = f"{NODES[s['start']]['name']} -> {NODES[n]['name']}  |  Press SPACE to find route"
                            s["a_result"] = None; s["d_result"] = None
                            s["animating"] = False; s["anim_step"] = 0

        # Animation tick
        if s["animating"]:
            elapsed = time.time() - s["anim_start_time"]
            s["anim_step"] = int(elapsed / 0.08)  # one node per 80ms
            max_steps = 0
            if s["a_result"]: max_steps = max(max_steps, len(s["a_result"]["explored"]))
            if s["d_result"]: max_steps = max(max_steps, len(s["d_result"]["explored"]))
            if s["anim_step"] >= max_steps:
                s["anim_step"] = max_steps
                s["animating"] = False
                s["status"] = "Route found! Press R to reset"

        # Draw
        screen.fill(BG)
        draw_header()
        draw_map()
        draw_panel()
        pygame.display.flip()


if __name__ == "__main__":
    main()
