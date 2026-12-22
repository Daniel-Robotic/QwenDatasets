from __future__ import annotations

import re
import xml.etree.ElementTree as ET

from qwen_sg.v1_graph_svg import COL_W, render_graph_svg
from qwen_sg.v1_models import V1Ready

_NS = {"s": "http://www.w3.org/2000/svg"}
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _points(path_d: str) -> list[tuple[float, float]]:
    numbers = [float(value) for value in _NUMBER_RE.findall(path_d)]
    assert numbers and len(numbers) % 2 == 0, path_d
    return list(zip(numbers[0::2], numbers[1::2]))


def _circle_overlaps_rect(
    bx: float,
    by: float,
    radius: float,
    rect: tuple[float, float, float, float],
) -> bool:
    rx, ry, rw, rh = rect
    closest_x = min(max(bx, rx), rx + rw)
    closest_y = min(max(by, ry), ry + rh)
    dx = bx - closest_x
    dy = by - closest_y
    return dx * dx + dy * dy < radius * radius


def test_svg_header_lanes_nodes_and_legend_bands_with_real_layer_skips() -> None:
    # Real graph edges: the shortcut edges jump over one or two intermediate
    # layout layers and must therefore use the dedicated long-edge lane band.
    answer = V1Ready.model_validate(
        {
            "version": "v1",
            "status": "ready",
            "entry": "start",
            "nodes": [
                {
                    "id": "start",
                    "type": "action",
                    "action": "change_tool",
                    "target": "tool_a",
                },
                {"id": "middle", "type": "observe", "action": "observe_scene"},
                {"id": "end", "type": "condition", "condition": "tool_installed(tool_a)"},
                {"id": "finish", "type": "success", "result": "tool_installed(tool_a)"},
            ],
            "edges": [
                {"from": "start", "on": "done", "to": "middle"},
                {"from": "middle", "on": "observed", "to": "end"},
                {"from": "end", "on": "observed", "to": "finish"},
                {"from": "start", "on": "shortcut", "to": "end"},
                {"from": "start", "on": "bypass", "to": "finish"},
                {"from": "middle", "on": "bypass", "to": "finish"},
                {"from": "start", "on": "error", "to": "finish"},
            ],
        }
    )
    svg = render_graph_svg(answer, None, case_id="bands")
    root = ET.fromstring(svg)

    title = root.find(".//s:text[@class='svg-title']", _NS)
    subtitle = root.find(".//s:text[@class='svg-subtitle']", _NS)
    assert title is not None and subtitle is not None
    title_y = float(title.attrib["y"])
    subtitle_y = float(subtitle.attrib["y"])
    subtitle_font = float(subtitle.attrib["font-size"])
    assert title_y < subtitle_y
    # Conservative visible bottom of the header text, including descenders.
    header_bottom = subtitle_y + subtitle_font * 0.55

    nodes: dict[str, tuple[float, float, float, float]] = {}
    for group in root.findall(".//s:g[@data-node-id]", _NS):
        node_id = group.attrib["data-node-id"]
        nodes[node_id] = (
            float(group.attrib["data-x"]),
            float(group.attrib["data-y"]),
            float(group.attrib["data-width"]),
            float(group.attrib["data-height"]),
        )
    assert set(nodes) == {"start", "middle", "end", "finish"}
    min_node_y = min(rect[1] for rect in nodes.values())
    max_node_bottom = max(rect[1] + rect[3] for rect in nodes.values())

    edge_paths = [
        path
        for path in root.findall(".//s:path", _NS)
        if "edge" in path.attrib.get("class", "").split()
    ]
    assert len(edge_paths) == len(answer.edges)

    long_paths = [
        path for path in edge_paths if path.attrib.get("data-edge-kind") == "long"
    ]
    assert len(long_paths) == 4

    lanes: list[float] = []
    long_edge_indices: set[int] = set()
    for path in long_paths:
        lane_y = float(path.attrib["data-lane-y"])
        lanes.append(lane_y)
        long_edge_indices.add(int(path.attrib["data-edge-index"]))
        points = _points(path.attrib["d"])
        # The whole long route (both cubics and the horizontal lane) stays in
        # the lane band and below the header, never over subtitle text.
        min_path_y = min(y for _x, y in points)
        assert min_path_y >= header_bottom + 6.0, (min_path_y, header_bottom)
        assert abs(min_path_y - lane_y) < 0.11, (min_path_y, lane_y)
        assert min_path_y < min_node_y - 10.0
        # The full long path stays above every node box (only endpoints touch
        # node tops), never runs through a node interior.
        assert max(y for _x, y in points) <= min_node_y + 0.2
        # Endpoints are attached to the real source/target node tops.
        source_id = path.attrib["data-from"]
        target_id = path.attrib["data-to"]
        sx, sy, sw, _sh = nodes[source_id]
        tx, ty, tw, _th = nodes[target_id]
        assert abs(points[0][0] - (sx + sw / 2.0)) < 0.2
        assert abs(points[0][1] - sy) < 0.2
        assert abs(points[-1][0] - (tx + tw / 2.0)) < 0.2
        assert abs(points[-1][1] - ty) < 0.2
        assert abs((tx + tw / 2.0) - (sx + sw / 2.0)) >= 2.0 * COL_W - 0.2
    assert long_edge_indices == {3, 4, 5, 6}
    assert len(set(lanes)) == 4
    sorted_lanes = sorted(lanes)
    node_tops = [rect[1] for rect in nodes.values()]

    badges: dict[int, tuple[float, float, float]] = {}
    for group in root.findall(".//s:g[@class]", _NS):
        if "edge-label" not in group.attrib.get("class", "").split():
            continue
        edge_idx = int(group.attrib["data-edge-index"])
        circle = group.find("s:circle", _NS)
        assert circle is not None
        radius = float(circle.attrib["r"])
        badge_x = float(group.attrib["data-badge-x"])
        badge_y = float(group.attrib["data-badge-y"])
        assert abs(float(circle.attrib["cx"]) - badge_x) < 0.2
        assert abs(float(circle.attrib["cy"]) - badge_y) < 0.2
        badges[edge_idx] = (badge_x, badge_y, radius)

    assert set(badges) == {0, 1, 2, 3, 4, 5, 6}
    badge_radius = 9.0
    assert all(radius == badge_radius for _x, _y, radius in badges.values())

    # Lane tracks and their badges are separated for multiple lanes: full
    # badge diameter plus clearance is reserved between neighboring lanes.
    for lower_lane, upper_lane in zip(sorted_lanes, sorted_lanes[1:]):
        assert upper_lane - lower_lane >= 2.0 * badge_radius + 4.0

    for edge_idx in long_edge_indices:
        badge_x, badge_y, radius = badges[edge_idx]
        lane_y = float(
            next(
                path.attrib["data-lane-y"]
                for path in long_paths
                if int(path.attrib["data-edge-index"]) == edge_idx
            )
        )
        assert abs(badge_y - lane_y) < 0.2
        assert badge_y - radius > header_bottom + 2.0
        assert badge_y + radius < min_node_y - 4.0

    # No badge (including adjacent-edge badges) intersects a node rectangle,
    # another badge, the header band or the legend band.
    badge_items = list(badges.items())
    for edge_idx, (badge_x, badge_y, radius) in badge_items:
        for node_id, rect in nodes.items():
            assert not _circle_overlaps_rect(badge_x, badge_y, radius, rect), (
                edge_idx,
                node_id,
                (badge_x, badge_y, radius),
                rect,
            )
        assert badge_y - radius > header_bottom + 2.0
    for i, (_idx_a, (ax, ay, ar)) in enumerate(badge_items):
        for _idx_b, (bx, by, br) in badge_items[i + 1 :]:
            assert (ax - bx) ** 2 + (ay - by) ** 2 >= (ar + br) ** 2, (
                (ax, ay, ar),
                (bx, by, br),
            )

    legend_title = root.find(".//s:text[@class='legend-title']", _NS)
    legend_lines = root.findall(".//s:text[@class='edge-legend']", _NS)
    legend_footer = root.find(".//s:text[@class='legend-footer']", _NS)
    assert legend_title is not None and legend_footer is not None
    assert len(legend_lines) == len(answer.edges)
    legend_text_elements = [legend_title, *legend_lines, legend_footer]
    legend_top = min(
        float(element.attrib["y"]) - float(element.attrib.get("font-size", "10"))
        for element in legend_text_elements
    )

    # Everything in the graph area (paths and badges) ends above the legend;
    # the legend begins below all nodes and badges.
    for path in edge_paths:
        points = _points(path.attrib["d"])
        assert min(y for _x, y in points) > header_bottom + 2.0
        assert max(y for _x, y in points) < legend_top - 4.0
    for _edge_idx, (badge_x, badge_y, radius) in badges.items():
        assert badge_y + radius <= legend_top - 4.0
    assert legend_top > max_node_bottom + 8.0
    assert legend_top > max(badge_y + radius for _x, badge_y, radius in badges.values()) + 4.0
    assert float(legend_title.attrib["y"]) < float(legend_lines[0].attrib["y"])
    assert float(legend_lines[-1].attrib["y"]) < float(legend_footer.attrib["y"])
