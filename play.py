from __future__ import annotations

import random
import time
from collections import deque
from typing import Any

from client import (
    Action,
    EndInfo,
    StartInfo,
    TurnState,
    move,
    place_bomb,
    run_agent,
)

tournament_state: dict[str, Any] = {
    "matches": 0,
    "wins": 0,
    "draws": 0,
    "losses": 0,
}

SIZE = 9
CENTRE = (4, 4)
TURN_BUDGET = 0.8
DIRS = {"N": (-1, 0), "NE": (-1, 1), "E": (0, 1), "SE": (1, 1),
        "S": (1, 0), "SW": (1, -1), "W": (0, -1), "NW": (-1, -1)}


def _neighbors(cell):
    r, c = cell
    for dr, dc in DIRS.values():
        n = (r + dr, c + dc)
        if 0 <= n[0] < SIZE and 0 <= n[1] < SIZE:
            yield n


def _bfs(start, blocked):
    dist = {start: 0}
    q = deque([start])
    while q:
        cur = q.popleft()
        for n in _neighbors(cur):
            if n not in blocked and n not in dist:
                dist[n] = dist[cur] + 1
                q.append(n)
    return dist


def _zone(centre):
    r, c = centre
    return {(r + dr, c + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
            if 0 <= r + dr < SIZE and 0 <= c + dc < SIZE}


def _longest_path(start, blocked, deadline, node_cap=40000):
    best = 0
    nodes = 0
    visited = {start}

    def onward(cell):
        return sum(1 for n in _neighbors(cell)
                   if n not in blocked and n not in visited)

    def dfs(cell, length):
        nonlocal best, nodes
        if length > best:
            best = length
        nodes += 1
        if nodes > node_cap or time.monotonic() > deadline:
            return
        options = [n for n in _neighbors(cell)
                   if n not in blocked and n not in visited]
        options.sort(key=onward)
        for n in options:
            visited.add(n)
            dfs(n, length + 1)
            visited.discard(n)
            if nodes > node_cap or time.monotonic() > deadline:
                return

    dfs(start, 0)
    return best


def setup_match(start: StartInfo, tournament_state: dict[str, Any]) -> dict[str, Any]:
    return {
        "match_id": start.match_id,
        "you": start.you,
        "rng": random.Random(),
    }


def on_turn(state: TurnState, match_state: dict[str, Any],
            tournament_state: dict[str, Any]) -> Action:
    deadline = time.monotonic() + TURN_BUDGET
    board = state.board
    legal = board.legal_moves()

    bomb_pos = None
    try:
        if state.placed is not None:
            bomb_pos = (int(state.placed.pos[0]), int(state.placed.pos[1]))
    except Exception:
        bomb_pos = None

    safe_legal = [d for d in legal if board.simulate_move(d) != bomb_pos]
    if not safe_legal:
        return move(legal[0]) if legal else move("N")

    try:
        me = board.pos
        opp = board.opp_last_seen
        seen_now = board.opp is not None

        zone = None
        if state.placed is not None and bomb_pos is not None:
            cd_known = state.placed.cd
            hi = int(state.placed.pt) + (int(cd_known) if cd_known else 5)
            if state.t <= hi:
                zone = _zone(bomb_pos)

        base = set(board.obstacles) | set(board.trails)
        if bomb_pos is not None:
            base.add(bomb_pos)
        if opp is not None:
            base.add(opp)
        blocked_after = base | {me}

        # --- Bomb placement: only if the opponent is visible and trapped in the blast area
        if state.has_bomb and state.placed is None and seen_now:
            zone_me = _zone(me)
            region = _bfs(opp, blocked_after)
            if region and set(region) <= zone_me:
                reach_me = _bfs(me, blocked_after)
                exits = [dist for sq, dist in reach_me.items() if sq not in zone_me]
                if exits:
                    e = min(exits)
                    if e + 1 <= 5:
                        return place_bomb(max(2, e + 1))

        # --- Mode: contested (BFS) or sealed (DFS)
        if opp is not None:
            reach = _bfs(me, base - {opp})
            contested = opp in reach
        else:
            contested = True

        # --- Bomb pickup: only if I get there strictly first
        want_bomb = False
        cmap = {}
        if state.pickup and not state.has_bomb:
            cmap = _bfs(CENTRE, base - {CENTRE})
            d_me = cmap.get(me)
            d_op = None
            if opp is not None:
                d_op = _bfs(CENTRE, base - {CENTRE, opp}).get(opp)
            if d_me is not None and (d_op is None or d_me < d_op):
                want_bomb = True

        candidates = []
        for d in safe_legal:
            dest = board.simulate_move(d)
            if dest is not None:
                candidates.append((d, (int(dest[0]), int(dest[1]))))

        best, best_score = None, None
        for idx, (d, dest) in enumerate(candidates):
            my = _bfs(dest, blocked_after)
            if contested and opp is not None:
                op = _bfs(opp, blocked_after | {dest})
                mine = sum(1 for sq, md in my.items()
                           if sq not in op or md + 1 < op[sq])
                theirs = sum(1 for sq, od in op.items()
                             if sq not in my or od < my[sq] + 1)
                score = 1000 * (mine - theirs) + 10 * len(my)
            elif contested:
                score = 100 * len(my)
            else:
                remaining = len(candidates) - idx
                now = time.monotonic()
                slice_end = now + max(0.02, (deadline - now) / remaining)
                score = 1000 * _longest_path(dest, blocked_after, slice_end) + 10 * len(my)

            score -= abs(dest[0] - 4) + abs(dest[1] - 4)

            if zone is not None and dest in zone:
                score -= 1_000_000

            if want_bomb:
                if dest == CENTRE:
                    score += 5000
                else:
                    dc = cmap.get(dest)
                    if dc is not None:
                        score += (9 - dc) * 200

            if best_score is None or score > best_score:
                best, best_score = d, score

        if best is not None:
            return move(best)
    except Exception:
        pass
    return move(match_state["rng"].choice(safe_legal))


def on_match_end(end: EndInfo, match_state: dict[str, Any],
                 tournament_state: dict[str, Any]) -> None:
    label = "Bk1"
    result = "D" if end.is_draw else ("W" if end.is_win else "L")
    try:
        with open("results.csv", "a") as f:
            f.write(f"{label},{result},{end.reason},{end.t}\n")
    except Exception:
        pass
    tournament_state["matches"] += 1
    if end.is_draw:
        tournament_state["draws"] += 1
    elif end.is_win:
        tournament_state["wins"] += 1
    else:
        tournament_state["losses"] += 1

if __name__ == "__main__":
    run_agent(setup_match, on_turn, on_match_end, tournament_state)
