"""
utils/obj_loader.py
===================
Minimal Wavefront .obj loader.

Supports:
  - vertex positions  (v  x y z)
  - triangular faces  (f  i j k)
  - polygonal faces   (f  i j k l ...)  — fan-triangulated automatically
  - face indices with texture / normal refs  (f v/t/n  ...)  — extras ignored

Does NOT support:
  - object / group tags, materials, normals, or texture coordinates

Returns
-------
vertices : np.ndarray  shape (N, 3)  float32
faces    : np.ndarray  shape (M, 3)  int32   (0-based indices)
"""

from __future__ import annotations

import numpy as np


def load_obj(path: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Load a Wavefront .obj file and return vertex and face arrays.

    Parameters
    ----------
    path : str
        Filesystem path to the .obj file.

    Returns
    -------
    vertices : np.ndarray  shape (N, 3)  float32
    faces    : np.ndarray  shape (M, 3)  int32  (0-based)

    Raises
    ------
    FileNotFoundError  if the file does not exist.
    ValueError         if no geometry is found.
    """
    vertices: list[list[float]] = []
    faces:    list[list[int]]   = []

    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            parts = line.split()
            tag   = parts[0]

            if tag == "v":
                # Vertex position  (may have 4th homogeneous coord — ignore it)
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])

            elif tag == "f":
                # Parse indices; each token may be  v  or  v/t  or  v/t/n
                raw_indices = [int(tok.split("/")[0]) for tok in parts[1:]]

                # Convert from 1-based (positive) or relative (negative) to 0-based
                n_verts = len(vertices)
                indices = [
                    idx - 1 if idx > 0 else n_verts + idx
                    for idx in raw_indices
                ]

                # Fan-triangulate polygons  (already triangles → one iteration)
                for i in range(1, len(indices) - 1):
                    faces.append([indices[0], indices[i], indices[i + 1]])

    if not vertices:
        raise ValueError(f"No vertices found in .obj file: {path}")
    if not faces:
        raise ValueError(f"No faces found in .obj file: {path}")

    return (
        np.array(vertices, dtype=np.float32),
        np.array(faces,    dtype=np.int32),
    )
