"""
algorithms.py
A* Search and Dijkstra's Algorithm for IBA Campus Route Finder
CSE307 - Introduction to Artificial Intelligence | IBA Karachi
Abdul Hadi Jawed (31627)
"""

import heapq
import math


# ── Campus Nodes ─────────────────────────────────────────────────────────────
# Each node: id, name, short label, (x, y) position on map canvas
NODES = [
    {"id": 0,  "name": "Main Gate",      "short": "Main Gate",   "x": 90,  "y": 270},
    {"id": 1,  "name": "Guard Post",     "short": "Guard Post",  "x": 175, "y": 195},
    {"id": 2,  "name": "Parking Area",   "short": "Parking",     "x": 175, "y": 345},
    {"id": 3,  "name": "Tabba Block",    "short": "Tabba",       "x": 320, "y": 155},
    {"id": 4,  "name": "Adamjee Block",  "short": "Adamjee",     "x": 320, "y": 290},
    {"id": 5,  "name": "Student Centre", "short": "Student Ctr", "x": 470, "y": 195},
    {"id": 6,  "name": "Aman Centre",    "short": "Aman Ctr",    "x": 470, "y": 365},
    {"id": 7,  "name": "Library",        "short": "Library",     "x": 600, "y": 145},
    {"id": 8,  "name": "Cafeteria",      "short": "Cafeteria",   "x": 605, "y": 295},
    {"id": 9,  "name": "Sports Ground",  "short": "Sports",      "x": 610, "y": 440},
    {"id": 10, "name": "Admin Block",    "short": "Admin",       "x": 730, "y": 200},
    {"id": 11, "name": "CS Department",  "short": "CS Dept",     "x": 730, "y": 345},
    {"id": 12, "name": "Auditorium",     "short": "Auditorium",  "x": 820, "y": 270},
]

# Each edge: (node_a, node_b, weight in walking minutes)
EDGES = [
    (0, 1, 2), (0, 2, 2),
    (1, 2, 3), (1, 3, 4), (1, 4, 5),
    (2, 4, 3),
    (3, 4, 3), (3, 5, 4),
    (4, 5, 4), (4, 6, 4),
    (5, 6, 3), (5, 7, 4), (5, 8, 5),
    (6, 8, 4), (6, 9, 4),
    (7, 8, 3), (7, 10, 4),
    (8, 9, 4), (8, 10, 4), (8, 11, 4),
    (9, 11, 5),
    (10, 11, 3), (10, 12, 3),
    (11, 12, 3),
]

KEY_NODES = {3, 4, 5, 6}  # Tabba, Adamjee, Student Centre, Aman Centre


# ── Graph Builder ─────────────────────────────────────────────────────────────
def build_adjacency(edges, traffic_weights=None):
    """
    Build adjacency list from edge list.
    traffic_weights: dict with edge key -> multiplier (e.g. {(0,1): 1.8})
    """
    if traffic_weights is None:
        traffic_weights = {}

    adj = {i: [] for i in range(len(NODES))}

    for a, b, w in edges:
        key = (min(a, b), max(a, b))
        mult = traffic_weights.get(key, 1.0)
        fw = round(w * mult, 1)
        adj[a].append((b, fw))
        adj[b].append((a, fw))

    return adj


# ── Heuristic ─────────────────────────────────────────────────────────────────
def euclidean_heuristic(node_a, node_b):
    """
    Straight-line Euclidean distance between two nodes.
    Scaled to match edge weight units (minutes).
    This is the h(n) in A* — admissible because it never overestimates.
    """
    na = NODES[node_a]
    nb = NODES[node_b]
    dx = na["x"] - nb["x"]
    dy = na["y"] - nb["y"]
    return math.sqrt(dx * dx + dy * dy) / 80.0


# ── A* Search ─────────────────────────────────────────────────────────────────
def astar(start, end, adj):
    """
    A* Search Algorithm.

    Uses f(n) = g(n) + h(n) where:
        g(n) = actual cost from start to node n
        h(n) = heuristic estimate from n to goal (Euclidean distance)

    Returns:
        path      : list of node IDs from start to end
        cost      : total walking time in minutes
        explored  : list of node IDs in the order they were explored
    """
    dist = {i: float('inf') for i in range(len(NODES))}
    dist[start] = 0
    prev = {}
    explored = []
    closed = set()

    # Priority queue: (f_score, g_score, node_id)
    pq = [(euclidean_heuristic(start, end), 0, start)]

    while pq:
        f, g, cur = heapq.heappop(pq)

        if cur in closed:
            continue
        closed.add(cur)
        explored.append(cur)

        if cur == end:
            break

        for neighbor, weight in adj[cur]:
            new_g = g + weight
            if new_g < dist[neighbor]:
                dist[neighbor] = new_g
                prev[neighbor] = cur
                h = euclidean_heuristic(neighbor, end)
                heapq.heappush(pq, (new_g + h, new_g, neighbor))

    # Reconstruct path
    path = []
    node = end
    while node in prev:
        path.append(node)
        node = prev[node]
    if node == start:
        path.append(start)
    path.reverse()

    if not path or path[0] != start:
        path = []

    cost = round(dist[end], 1) if dist[end] != float('inf') else None
    return {"path": path, "cost": cost, "explored": explored}


# ── Dijkstra ──────────────────────────────────────────────────────────────────
def dijkstra(start, end, adj):
    """
    Dijkstra's Algorithm (uninformed search).

    Same as A* but h(n) = 0 — no heuristic.
    Explores all directions equally, guaranteed optimal.

    Returns:
        path      : list of node IDs from start to end
        cost      : total walking time in minutes
        explored  : list of node IDs in the order they were explored
    """
    dist = {i: float('inf') for i in range(len(NODES))}
    dist[start] = 0
    prev = {}
    explored = []
    closed = set()

    # Priority queue: (cost, node_id)
    pq = [(0, start)]

    while pq:
        cost, cur = heapq.heappop(pq)

        if cur in closed:
            continue
        closed.add(cur)
        explored.append(cur)

        if cur == end:
            break

        for neighbor, weight in adj[cur]:
            new_cost = cost + weight
            if new_cost < dist[neighbor]:
                dist[neighbor] = new_cost
                prev[neighbor] = cur
                heapq.heappush(pq, (new_cost, neighbor))

    # Reconstruct path
    path = []
    node = end
    while node in prev:
        path.append(node)
        node = prev[node]
    if node == start:
        path.append(start)
    path.reverse()

    if not path or path[0] != start:
        path = []

    cost = round(dist[end], 1) if dist[end] != float('inf') else None
    return {"path": path, "cost": cost, "explored": explored}


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    adj = build_adjacency(EDGES)

    print("=== A* Search: Main Gate -> CS Department ===")
    r = astar(0, 11, adj)
    print(f"Path:     {' -> '.join(NODES[i]['name'] for i in r['path'])}")
    print(f"Cost:     {r['cost']} minutes")
    print(f"Explored: {len(r['explored'])} nodes")

    print()

    print("=== Dijkstra: Main Gate -> CS Department ===")
    r = dijkstra(0, 11, adj)
    print(f"Path:     {' -> '.join(NODES[i]['name'] for i in r['path'])}")
    print(f"Cost:     {r['cost']} minutes")
    print(f"Explored: {len(r['explored'])} nodes")
