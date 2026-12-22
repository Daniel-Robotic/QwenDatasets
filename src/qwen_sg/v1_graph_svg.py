"""Safe, offline SVG rendering of a v1 graph and its executed route.

The diagram separates node boxes, routed edge lanes/badges and a full numbered
edge legend so labels never sit on top of nodes and every condition, priority,
limit and exhausted exit remains visible without truncation.  No external URLs,
fonts, images or scripts are embedded; every dynamic text is XML-escaped.
"""

from __future__ import annotations

import textwrap
from collections import defaultdict, deque
from html import escape as _escape
from typing import Any

from qwen_sg.v1_diagnostics import sanitize_diagnostic_text
from qwen_sg.v1_models import V1Ready

BOX_W = 240
COL_W = 330
ROW_GAP = 34
MIN_BOX_H = 62

# Layout bands are kept separate so header text, routed edge lanes, node boxes
# and the legend never share vertical space.  Badges are circles of radius 9,
# therefore lane spacing and band margins account for their full diameter.
HEADER_TITLE_Y = 28.0
HEADER_SUBTITLE_Y = 46.0
HEADER_BOTTOM = 58.0
BADGE_R = 9.0
BADGE_CLEARANCE = 4.0
BADGE_NODE_MARGIN = BADGE_R + BADGE_CLEARANCE
LANE_GAP = 26.0
NODE_GAP = 20.0
BACK_LANE_OFFSET = 22.0
LEGEND_GAP = 24.0


def xml_escape(value: Any) -> str:
    # Redact secrets in dynamic text before XML escaping so redaction can
    # never swallow markup closing tags or produce invalid XML.
    return _escape(sanitize_diagnostic_text(str(value)), quote=True)


def _node_box(node: Any) -> tuple[str, str]:
    node_type = str(getattr(node, "type", ""))
    action = getattr(node, "action", None)
    target = getattr(node, "target", None)
    if node_type == "motion":
        return (
            f"motion: {action} → {target}",
            f"{getattr(node, 'pipeline', '')}/{getattr(node, 'planner', '')} · "
            f"{getattr(node, 'goal_ref', '')}",
        )
    if node_type == "action":
        return f"action: {action} → {target}", f"id={node.id}"
    if node_type == "observe":
        return f"observe: {action}", f"id={node.id}"
    if node_type == "condition":
        return "condition", str(getattr(node, "condition", ""))
    if node_type == "wait":
        return (
            "wait",
            f"{getattr(node, 'condition', '')} · max_ticks={getattr(node, 'max_ticks', '')}",
        )
    if node_type == "success":
        return "success", str(getattr(node, "result", ""))
    if node_type in {"operator", "failure", "replan"}:
        return f"ТЕРМИНАЛ: {node_type}", str(getattr(node, "reason", ""))
    return node_type, f"id={node.id}"


def _wrap(text: str, width: int = 34) -> list[str]:
    value = str(text)
    if not value:
        return [""]
    lines = textwrap.wrap(value, width=width, break_long_words=False, break_on_hyphens=False)
    return lines or [""]


def _route_edge_indices(trace: Any) -> set[int]:
    out: set[int] = set()
    if trace is None:
        return out
    for record in getattr(trace, "records", []) or []:
        edge = getattr(record, "chosen_edge", None)
        if isinstance(edge, dict) and isinstance(edge.get("index"), int):
            out.add(int(edge["index"]))
    return out


def _rect_contains(
    rect: tuple[float, float, float, float],
    x: float,
    y: float,
    margin: float = 8.0,
) -> bool:
    rx, ry, rw, rh = rect
    return rx - margin <= x <= rx + rw + margin and ry - margin <= y <= ry + rh + margin


def _place_badge(
    *,
    candidate: tuple[float, float],
    node_rects: list[tuple[float, float, float, float]],
    placed: list[tuple[float, float]],
    bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    min_distance: float = BADGE_R * 2.0 + BADGE_CLEARANCE,
) -> tuple[float, float]:
    """Find a free badge position outside nodes, other badges and bands.

    ``y_bounds`` is the allowed range for the badge centre; it keeps badges
    below the header/subtitle band and above the legend band.  Node collision
    checks include the whole badge radius plus clearance, not just its centre.
    """
    cx, cy = candidate
    width, _height = bounds
    min_x, max_x = 14.0, max(14.0, width - 14.0)
    min_y, max_y = y_bounds
    offsets: list[tuple[float, float]] = [(0.0, 0.0)]
    for radius in (12.0, 24.0, 36.0, 48.0, 64.0, 96.0, 128.0):
        for dx, dy in (
            (0, -radius), (0, radius), (-radius, 0), (radius, 0),
            (-radius, -radius), (radius, -radius), (-radius, radius), (radius, radius),
            (radius * 0.7, -radius * 0.7), (-radius * 0.7, radius * 0.7),
            (radius * 0.7, radius * 0.7), (-radius * 0.7, -radius * 0.7),
        ):
            offsets.append((dx, dy))
    for dx, dy in offsets:
        x, y = cx + dx, cy + dy
        if not (min_x <= x <= max_x and min_y <= y <= max_y):
            continue
        if any(_rect_contains(rect, x, y, margin=BADGE_NODE_MARGIN) for rect in node_rects):
            continue
        if any((x - px) ** 2 + (y - py) ** 2 < min_distance ** 2 for px, py in placed):
            continue
        return round(x, 1), round(y, 1)
    fallback_x = min(max(cx, min_x), max_x)
    fallback_y = min(max(cy, min_y), max_y)
    return round(fallback_x, 1), round(fallback_y, 1)


def _edge_description(
    idx: int,
    edge: Any,
    *,
    is_route: bool,
) -> str:
    prefix = f"{idx}. МАРШРУТ: " if is_route else f"{idx}. "
    source = edge.from_ if edge.from_ != "*" else "*"
    text = f"{prefix}from={source} --[{edge.on}, p={edge.priority}]--> {edge.to}"
    if edge.when:
        text += "; если " + "; ".join(str(item) for item in edge.when)
    if edge.max_visits is not None:
        text += (
            f"; max_visits={edge.max_visits}; при исчерпании исчерпание лимита → "
            f"{edge.exhausted_to}"
        )
    return text


def render_graph_svg(
    answer: V1Ready,
    trace: Any | None = None,
    *,
    case_id: str | None = None,
    route_path: list[str] | None = None,
) -> str:
    nodes = list(answer.nodes)
    node_map = {node.id: node for node in nodes}
    edges = list(answer.edges)
    adjacency: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for idx, edge in enumerate(edges):
        if edge.from_ != "*" and edge.from_ in node_map and edge.to in node_map:
            adjacency[edge.from_].append((edge.to, idx))

    # Rank nodes by longest path in the DFS-acyclic graph (back edges are
    # removed for ranking).  BFS shortest distances collapse a shortcut edge
    # into an adjacent layer; longest-path ranks keep real transitions that
    # cross an intermediate layer so they use the dedicated long-edge band.
    ignored_for_rank: set[int] = set()
    visited_nodes: set[str] = set()
    active_nodes: set[str] = set()

    def _dfs_rank_graph(node_id: str) -> None:
        visited_nodes.add(node_id)
        active_nodes.add(node_id)
        for next_id, edge_idx in sorted(
            adjacency.get(node_id, []), key=lambda item: (item[0], item[1])
        ):
            if next_id in active_nodes:
                ignored_for_rank.add(edge_idx)
            elif next_id not in visited_nodes:
                _dfs_rank_graph(next_id)
        active_nodes.remove(node_id)

    if answer.entry in node_map:
        _dfs_rank_graph(answer.entry)

    dag: dict[str, list[str]] = defaultdict(list)
    indegree: dict[str, int] = {node_id: 0 for node_id in visited_nodes}
    for idx, edge in enumerate(edges):
        if idx in ignored_for_rank:
            continue
        if edge.from_ in visited_nodes and edge.to in visited_nodes:
            dag[edge.from_].append(edge.to)
            indegree[edge.to] += 1
    queue = deque(
        sorted(node_id for node_id, degree in indegree.items() if degree == 0)
    )
    layers: dict[str, int] = {node_id: 0 for node_id in queue}
    while queue:
        current = queue.popleft()
        for nxt in sorted(dag.get(current, [])):
            candidate_layer = layers[current] + 1
            if candidate_layer > layers.get(nxt, 0):
                layers[nxt] = candidate_layer
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                layers.setdefault(nxt, 0)
                queue.append(nxt)
    max_layer = max(layers.values(), default=0)
    for node in nodes:
        if node.id not in layers:
            layers[node.id] = max_layer + 1
    max_layer = max(layers.values(), default=0)
    by_layer: dict[int, list[Any]] = defaultdict(list)
    for node in nodes:
        by_layer[layers[node.id]].append(node)
    for items in by_layer.values():
        items.sort(key=lambda item: item.id)

    # Full node text wrapped (never truncated); row height follows content.
    node_lines: dict[str, list[tuple[str, bool]]] = {}
    for node in nodes:
        title, subtitle = _node_box(node)
        lines: list[tuple[str, bool]] = []
        lines.extend((line, True) for line in _wrap(node.id, 30))
        if node.id == answer.entry:
            lines.append(("СТАРТ", True))
        lines.extend((line, False) for line in _wrap(title, 34))
        lines.extend((line, False) for line in _wrap(subtitle, 36))
        node_lines[node.id] = lines

    # Classify long forward/back/self edges to reserve clean routing lanes.
    long_forward: list[int] = []
    back_edges: list[int] = []
    for idx, edge in enumerate(edges):
        if edge.from_ == "*" or edge.from_ not in node_map or edge.to not in node_map:
            continue
        if edge.from_ == edge.to:
            continue
        if layers[edge.to] <= layers[edge.from_]:
            back_edges.append(idx)
        elif layers[edge.to] - layers[edge.from_] > 1:
            long_forward.append(idx)
    long_lane_y = {
        idx: HEADER_BOTTOM + BADGE_R + 6.0 + lane * LANE_GAP
        for lane, idx in enumerate(long_forward)
    }
    if long_forward:
        long_band_bottom = long_lane_y[long_forward[-1]] + BADGE_R
        nodes_top = long_band_bottom + NODE_GAP
    else:
        long_band_bottom = HEADER_BOTTOM
        nodes_top = HEADER_BOTTOM + 42.0
    positions: dict[str, tuple[float, float, float, float]] = {}
    for layer in sorted(by_layer):
        y = nodes_top
        for node in by_layer[layer]:
            line_count = len(node_lines[node.id])
            box_h = max(MIN_BOX_H, 18 + line_count * 13)
            positions[node.id] = (40.0 + layer * COL_W, y, float(BOX_W), float(box_h))
            y += box_h + ROW_GAP
    max_bottom = max(
        (y + h for (_x, y, _w, h) in positions.values()),
        default=nodes_top + MIN_BOX_H,
    )
    back_lane_y = {
        idx: max_bottom + BACK_LANE_OFFSET + lane * LANE_GAP
        for lane, idx in enumerate(back_edges)
    }
    if back_edges:
        back_band_bottom = back_lane_y[back_edges[-1]] + BADGE_R
    else:
        back_band_bottom = max_bottom
    legend_band_top = max(max_bottom, back_band_bottom) + LEGEND_GAP
    legend_title_y = legend_band_top + 14.0
    legend_y = legend_title_y + 22.0
    badge_y_bounds = (
        HEADER_BOTTOM + BADGE_R + 2.0,
        legend_band_top - BADGE_R - 2.0,
    )
    graph_width = max(980.0, 40.0 + (max_layer + 1) * COL_W + 40.0)
    node_rects = [
        (x, y, w, h) for (x, y, w, h) in positions.values()
    ]

    route_indices = _route_edge_indices(trace)
    route_nodes: set[str] = set(getattr(trace, "path", []) or []) if trace is not None else set()
    if route_path:
        route_nodes.update(route_path)
    route_text = " → ".join(route_path or (list(getattr(trace, "path", []) or []) if trace else []))
    case_label = f" · {case_id}" if case_id else ""

    # Legend lines are full and untruncated; width expands to fit them.
    legend_lines: list[tuple[str, bool]] = []
    for idx, edge in enumerate(edges):
        legend_lines.append((_edge_description(idx, edge, is_route=idx in route_indices), idx in route_indices))
    max_legend_chars = max((len(text) for text, _ in legend_lines), default=20)
    width = max(graph_width, 48.0 + max_legend_chars * 6.4)
    height = legend_y + max(40.0, len(legend_lines) * 17.0 + 36.0)

    desc = (
        f"Ситуационный граф{(' ' + str(case_id)) if case_id else ''}. "
        f"Начало: {answer.entry}. "
        + (f"Фактический маршрут: {route_text}. " if route_text else "Трасса не выделена. ")
        + f"Узлов: {len(nodes)}, рёбер: {len(edges)}, общих рёбер *: {sum(1 for e in edges if e.from_ == '*')}."
    )
    parts: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" '
            f'viewBox="0 0 {width:.0f} {height:.0f}" role="img" aria-labelledby="title desc">'
        ),
        f"<title>{xml_escape('Ситуационный граф' + case_label)}</title>",
        f"<desc>{xml_escape(desc)}</desc>",
        "<defs>",
        (
            '<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" '
            'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            '<path d="M 0 0 L 10 5 L 0 10 z" fill="#555"/></marker>'
        ),
        (
            '<marker id="arrow-route" viewBox="0 0 10 10" refX="9" refY="5" '
            'markerWidth="8" markerHeight="8" orient="auto-start-reverse">'
            '<path d="M 0 0 L 10 5 L 0 10 z" fill="#0d47a1"/></marker>'
        ),
        (
            '<marker id="arrow-exhausted" viewBox="0 0 10 10" refX="9" refY="5" '
            'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            '<path d="M 0 0 L 10 5 L 0 10 z" fill="#8d6e00"/></marker>'
        ),
        "</defs>",
        f'<rect x="0" y="0" width="{width:.0f}" height="{height:.0f}" fill="#ffffff"/>',
        (
            f'<text class="svg-title" x="24" y="{HEADER_TITLE_Y:.0f}" '
            f'font-family="sans-serif" font-size="16" font-weight="bold" fill="#111">'
            f'{xml_escape("Ситуационный граф" + case_label)}</text>'
        ),
        (
            f'<text class="svg-subtitle" x="24" y="{HEADER_SUBTITLE_Y:.0f}" '
            f'font-family="sans-serif" font-size="11" fill="#333">'
            f'{xml_escape("Старт: " + answer.entry + " · " + ("маршрут выделен жирной линией и подписью МАРШРУТ" if route_text else "маршрут не выделен") + " · пунктир: лимиты/исчерпание; подписи рёбер — в нумерованной легенде")}'
            "</text>"
        ),
    ]

    # Edge grouping for distinct routing of coinciding edges.
    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx, edge in enumerate(edges):
        if edge.from_ == "*" or edge.from_ not in node_map or edge.to not in node_map:
            continue
        groups[(edge.from_, edge.to)].append(idx)
    occurrences: dict[int, tuple[int, int]] = {}
    for indexed in groups.values():
        for pos, idx in enumerate(indexed):
            occurrences[idx] = (pos, len(indexed))

    placed_badges: list[tuple[float, float]] = []
    edge_paths: dict[int, str] = {}
    for idx, edge in enumerate(edges):
        if edge.from_ == "*":
            continue
        if edge.from_ not in positions or edge.to not in positions:
            continue
        x1, y1, w1, h1 = positions[edge.from_]
        x2, y2, w2, h2 = positions[edge.to]
        occ, total = occurrences.get(idx, (0, 1))
        spread = (occ - (total - 1) / 2.0) * 22.0
        is_route = idx in route_indices
        classes = ["edge"]
        lane_y: float | None = None
        edge_kind = "adjacent"
        if edge.from_ == edge.to:
            edge_kind = "self"
            cx = x1 + w1 / 2
            loop_h = 28 + occ * 16
            path = (
                f"M {cx - 34:.1f} {y1:.1f} "
                f"C {cx - 58:.1f} {y1 - loop_h:.1f}, {cx + 58:.1f} {y1 - loop_h:.1f}, "
                f"{cx + 34:.1f} {y1:.1f}"
            )
            candidate = (cx, max(badge_y_bounds[0], y1 - loop_h + 2))
        elif layers[edge.to] > layers[edge.from_] + 1:
            edge_kind = "long"
            lane_y = long_lane_y[idx]
            sxp = x1 + w1 / 2
            txp = x2 + w2 / 2
            path = (
                f"M {sxp:.1f} {y1:.1f} C {sxp:.1f} {lane_y:.1f}, {sxp:.1f} {lane_y:.1f}, {sxp:.1f} {lane_y:.1f} "
                f"L {txp:.1f} {lane_y:.1f} C {txp:.1f} {lane_y:.1f}, {txp:.1f} {lane_y:.1f}, {txp:.1f} {y2:.1f}"
            )
            candidate = ((sxp + txp) / 2.0, lane_y)
        elif layers[edge.to] <= layers[edge.from_]:
            edge_kind = "back"
            lane_y = back_lane_y[idx]
            sxp = x1 + w1 / 2 + spread * 0.2
            txp = x2 + w2 / 2 - spread * 0.2
            path = (
                f"M {sxp:.1f} {y1 + h1:.1f} C {sxp:.1f} {lane_y:.1f}, {sxp:.1f} {lane_y:.1f}, {sxp:.1f} {lane_y:.1f} "
                f"L {txp:.1f} {lane_y:.1f} C {txp:.1f} {lane_y:.1f}, {txp:.1f} {lane_y:.1f}, {txp:.1f} {y2 + h2:.1f}"
            )
            candidate = ((sxp + txp) / 2.0, lane_y)
        else:
            # Adjacent columns: curve through the gap between columns.
            sx = x1 + w1
            tx = x2
            sy = y1 + h1 / 2 + spread * 0.35
            ty = y2 + h2 / 2 + spread * 0.35
            control = 42.0 + occ * 8.0
            path = (
                f"M {sx:.1f} {sy:.1f} C {sx + control:.1f} {sy + spread:.1f}, "
                f"{tx - control:.1f} {ty + spread:.1f}, {tx:.1f} {ty:.1f}"
            )
            gap_x = sx + min(62.0, max(12.0, (tx - sx) * 0.5))
            candidate = (gap_x, sy + spread * 0.5)
        if edge.max_visits is not None:
            classes.append("limited")
        stroke = "#0d47a1" if is_route else "#555555"
        width_attr = "3.4" if is_route else "1.4"
        dash = "" if is_route else ' stroke-dasharray="4 3"' if edge.max_visits is not None else ""
        marker = "arrow-route" if is_route else "arrow"
        edge_paths[idx] = path
        lane_attr = f' data-lane-y="{lane_y:.1f}"' if lane_y is not None else ""
        parts.append(
            f'<path d="{path}" fill="none" stroke="{stroke}" stroke-width="{width_attr}"'
            f'{dash} marker-end="url(#{marker})" class="{" ".join(classes)}" '
            f'data-edge-index="{idx}" data-edge-kind="{edge_kind}"{lane_attr} '
            f'data-from="{xml_escape(edge.from_)}" '
            f'data-on="{xml_escape(edge.on)}" data-to="{xml_escape(edge.to)}"'
            f'{" data-route=\"true\"" if is_route else ""}/>'
        )
        badge_x, badge_y = _place_badge(
            candidate=candidate,
            node_rects=node_rects,
            placed=placed_badges,
            bounds=(width, height),
            y_bounds=badge_y_bounds,
        )
        placed_badges.append((badge_x, badge_y))
        badge_fill = "#0d47a1" if is_route else "#ffffff"
        badge_text = "#ffffff" if is_route else "#111111"
        parts.append(
            f'<g class="edge-label{" route-label" if is_route else ""}" '
            f'data-edge-index="{idx}" data-badge-x="{badge_x:.1f}" data-badge-y="{badge_y:.1f}">'
            f'<circle cx="{badge_x:.1f}" cy="{badge_y:.1f}" r="9" fill="{badge_fill}" '
            f'stroke="{stroke}" stroke-width="1.2"/>'
            f'<text x="{badge_x:.1f}" y="{badge_y + 3.5:.1f}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="10" font-weight="bold" '
            f'fill="{badge_text}">{idx}</text></g>'
        )
        if edge.exhausted_to and edge.exhausted_to in positions and edge.exhausted_to != edge.to:
            ex, ey, ew, eh = positions[edge.exhausted_to]
            exx = ex + ew / 2 + spread * 0.1
            eyy = ey + (eh if ey >= y1 else 0)
            sx0 = x1 + w1 / 2 + spread * 0.1
            sy0 = y1 + (h1 if ey >= y1 else 0)
            curve = 24.0 + (idx % 5) * 8.0
            path_ex = (
                f"M {sx0:.1f} {sy0:.1f} C {sx0:.1f} {sy0 + curve:.1f}, "
                f"{exx:.1f} {eyy - curve:.1f}, {exx:.1f} {eyy:.1f}"
            )
            parts.append(
                f'<path d="{path_ex}" fill="none" stroke="#8d6e00" '
                f'stroke-width="1.2" stroke-dasharray="2 3" marker-end="url(#arrow-exhausted)" '
                f'class="exhausted-exit" data-edge-index="{idx}" '
                f'data-exhausted-to="{xml_escape(edge.exhausted_to)}"/>'
            )
    # Nodes on top of edges, with full wrapped labels and geometry markers.
    for node in sorted(nodes, key=lambda n: (layers[n.id], n.id)):
        x, y, w, h = positions[node.id]
        classes = ["node", f"type-{node.type}"]
        if node.id == answer.entry:
            classes.append("start")
        if node.type in {"success", "failure", "operator", "replan"}:
            classes.append("terminal")
        if node.id in route_nodes:
            classes.append("visited")
        stroke = "#0d47a1" if node.id in route_nodes else "#222222"
        stroke_width = "2.8" if node.id in route_nodes else "1.4"
        fill = "#e8f0fe" if node.id in route_nodes else "#fafafa"
        lines = node_lines[node.id]
        parts.append(
            f'<g class="{" ".join(classes)}" data-node-id="{xml_escape(node.id)}" '
            f'data-x="{x:.1f}" data-y="{y:.1f}" data-width="{w:.1f}" data-height="{h:.1f}">'
            f'<rect class="node-box" x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" '
            f'height="{h:.1f}" rx="8" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{stroke_width}"/>'
        )
        line_y = y + 18.0
        for line_text, bold in lines:
            parts.append(
                f'<text x="{x + 8:.1f}" y="{line_y:.1f}" font-family="sans-serif" '
                f'font-size="{12 if bold else 10}" '
                f'font-weight="{"bold" if bold else "normal"}" fill="#111">'
                f"{xml_escape(line_text)}</text>"
            )
            line_y += 13.0
        parts.append("</g>")

    # Numbered full edge legend (no labels over nodes, no truncation).
    parts.append(
        f'<text class="legend-title" x="24" y="{legend_title_y:.1f}" '
        f'font-family="sans-serif" font-size="12" font-weight="bold" fill="#111">'
        f'{xml_escape("Нумерованная легенда рёбер (номер соответствует метке на ребре):")}</text>'
    )
    if not legend_lines:
        parts.append(
            f'<text x="40" y="{legend_y:.1f}" font-family="sans-serif" '
            f'font-size="10" fill="#111">рёбра отсутствуют</text>'
        )
    for line_no, (label, is_route) in enumerate(legend_lines):
        parts.append(
            f'<text x="40" y="{legend_y + line_no * 17:.1f}" '
            f'font-family="sans-serif" font-size="10" '
            f'font-weight="{"bold" if is_route else "normal"}" fill="#111" '
            f'class="edge-legend" data-edge-index="{line_no}">'
            f"{xml_escape(label)}</text>"
        )
    parts.append(
        f'<text class="legend-footer" x="24" y="{height - 16:.1f}" '
        f'font-family="sans-serif" font-size="10" fill="#111">'
        f'{xml_escape("Текстовый маршрут: " + (route_text if route_text else "нет трассы"))}</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


__all__ = ["render_graph_svg", "xml_escape", "BOX_W", "COL_W"]
