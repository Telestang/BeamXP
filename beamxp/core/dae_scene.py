"""COLLADA scene transforms shared by geometry indexing and drawing."""
import math
from xml.etree import ElementTree as ET

import numpy as np


def node_local_matrix(node: ET.Element) -> np.ndarray:
    matrix = np.eye(4)
    for child in node:
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "matrix":
            vals = np.asarray((child.text or "").split(), dtype=float)
            if vals.size == 16:
                matrix = matrix @ vals.reshape(4, 4)
        elif tag == "translate":
            vals = np.asarray((child.text or "").split(), dtype=float)
            if vals.size == 3:
                step = np.eye(4)
                step[:3, 3] = vals
                matrix = matrix @ step
        elif tag == "rotate":
            vals = np.asarray((child.text or "").split(), dtype=float)
            if vals.size == 4:
                x, y, z, angle = vals
                norm = math.sqrt(x * x + y * y + z * z) or 1.0
                x, y, z = x / norm, y / norm, z / norm
                c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
                C = 1 - c
                step = np.eye(4)
                step[:3, :3] = [
                    [x * x * C + c, x * y * C - z * s, x * z * C + y * s],
                    [y * x * C + z * s, y * y * C + c, y * z * C - x * s],
                    [z * x * C - y * s, z * y * C + x * s, z * z * C + c],
                ]
                matrix = matrix @ step
        elif tag == "scale":
            vals = np.asarray((child.text or "").split(), dtype=float)
            if vals.size == 3:
                matrix = matrix @ np.diag([vals[0], vals[1], vals[2], 1.0])
    return matrix


def geometry_nodes(root):
    """Yield document-order nodes and their geometry in the composed scene frame."""
    nodes = root.findall(".//{*}node")
    nested = set(root.findall(".//{*}node/{*}node"))
    frames = {}

    def visit(node, parent):
        local = node_local_matrix(node)
        world = parent @ local
        instances = []
        for child in node:
            tag = child.tag.rsplit("}", 1)[-1]
            if tag == "instance_geometry":
                instances.append((child, world))
            elif tag == "node":
                instances.extend(visit(child, world))
        frames[node] = (local, world, instances)
        return instances

    for node in nodes:
        if node not in nested:
            visit(node, np.eye(4))
    for node in nodes:
        yield node, *frames[node]
