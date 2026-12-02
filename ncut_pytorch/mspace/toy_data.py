"""Toy point sets on the edges of 3D shapes, used to test and illustrate M-space."""

import numpy as np

__all__ = ["make_cube_points", "make_tetrahedron_points", "make_sidebyside_points"]


def _cube_geometry(side_length=0.8):
    """Return corners (8x3) and edges (12x2 int) of a cube centered in unit cube."""
    center = np.array([0.5, 0.5, 0.5])
    h = side_length / 2
    # 8 corners
    corners = np.array([
        [-h, -h, -h],  # 0 bottom-front-left
        [ h, -h, -h],  # 1 bottom-front-right
        [ h,  h, -h],  # 2 bottom-back-right
        [-h,  h, -h],  # 3 bottom-back-left
        [-h, -h,  h],  # 4 top-front-left
        [ h, -h,  h],  # 5 top-front-right
        [ h,  h,  h],  # 6 top-back-right
        [-h,  h,  h],  # 7 top-back-left
    ]) + center
    # 12 edges (index pairs into corners)
    edges = np.array([
        [0, 1], [1, 2], [2, 3], [3, 0],  # bottom face
        [4, 5], [5, 6], [6, 7], [7, 4],  # top face
        [0, 4], [1, 5], [2, 6], [3, 7],  # vertical
    ])
    return corners, edges


def make_cube_points(n_points=2400, noise_std=0.0, has_holes=True, side_length=0.8):
    """Generate points along the edges of a cube (no faces).

    Args:
        n_points: Number of points to generate (distributed across 12 edges).
        noise_std: Standard deviation of Gaussian noise (0 for no noise).
        has_holes: If True, exclude the middle third of each edge.
        side_length: Length of each cube edge.

    Returns:
        points: (n_points, 3) array of 3D points.
    """
    corners, edges = _cube_geometry(side_length)
    n_edges = len(edges)

    # Distribute points across edges evenly
    points_per_edge = n_points // n_edges
    remainder = n_points % n_edges

    points = []
    for i in range(n_edges):
        start = corners[edges[i, 0]]
        end = corners[edges[i, 1]]
        n = points_per_edge + (1 if i < remainder else 0)

        if has_holes:
            # Points on first third and last third (exclude middle third)
            n1 = n // 2
            n2 = n - n1
            t1 = np.linspace(0, 1 / 3, n1)
            t2 = np.linspace(2 / 3, 1, n2)
            t = np.concatenate([t1, t2])
        else:
            t = np.linspace(0, 1, n)

        edge_points = start[np.newaxis, :] + t[:, np.newaxis] * (end - start)[np.newaxis, :]
        points.append(edge_points)

    points = np.vstack(points)

    if noise_std > 0:
        noise = np.random.normal(0, noise_std, points.shape)
        points += noise

    return points


def _tetrahedron_geometry(side_length=0.8):
    """Return vertices (4x3) and edges (6x2 int) of a regular tetrahedron
    centered in the unit cube.

    Uses an upright parameterization with a horizontal triangular base and
    one apex pointing upward, then scales the widest axis to side_length and
    centers it inside [0,1]^3.
    """
    sqrt3 = np.sqrt(3.0)
    height = np.sqrt(2.0 / 3.0)

    raw = np.array([
        [-0.5, -sqrt3 / 6.0, -height / 2.0],
        [0.5, -sqrt3 / 6.0, -height / 2.0],
        [0.0, sqrt3 / 3.0, -height / 2.0],
        [0.0, 0.0, height / 2.0],
    ])

    edges = np.array([
        [0, 1], [0, 2], [0, 3],
        [1, 2], [1, 3], [2, 3],
    ], dtype=int)

    scale = side_length / np.ptp(raw, axis=0).max()
    vertices = raw * scale + 0.5

    return vertices, edges


def make_tetrahedron_points(n_points=1200, noise_std=0.0, has_holes=True, side_length=0.8):
    """Generate points along the edges of a regular tetrahedron (no faces).

    Args:
        n_points: Number of points to generate (distributed across 6 edges).
        noise_std: Standard deviation of Gaussian noise (0 for no noise).
        has_holes: If True, exclude the middle third of each edge.
        side_length: Maximum extent of the tetrahedron along its widest axis.

    Returns:
        points: (n_points, 3) array of 3D points.
    """
    vertices, edges = _tetrahedron_geometry(side_length)
    n_edges = len(edges)

    points_per_edge = n_points // n_edges
    remainder = n_points % n_edges

    points = []
    for i in range(n_edges):
        start = vertices[edges[i, 0]]
        end = vertices[edges[i, 1]]
        n = points_per_edge + (1 if i < remainder else 0)

        if has_holes:
            n1 = n // 2
            n2 = n - n1
            t1 = np.linspace(0, 1 / 3, n1)
            t2 = np.linspace(2 / 3, 1, n2)
            t = np.concatenate([t1, t2])
        else:
            t = np.linspace(0, 1, n)

        edge_points = start[np.newaxis, :] + t[:, np.newaxis] * (end - start)[np.newaxis, :]
        points.append(edge_points)

    points = np.vstack(points)

    if noise_std > 0:
        noise = np.random.normal(0, noise_std, points.shape)
        points += noise

    return points


def make_sidebyside_points(n_points: int = 3600, noise_std: float = 0.02, has_holes: bool = True) -> np.ndarray:
    """Generate a 3D side-by-side scene: a cube (left) and a tetrahedron (right).

    Both shapes are scaled down and offset along x so they sit side-by-side
    inside [0, 1]^3 without overlapping. y and z are compressed toward the
    center.

    Args:
        n_points: Total number of points (cube gets 2/3, tetrahedron gets 1/3).
        noise_std: Standard deviation of Gaussian noise (0 for no noise).
        has_holes: If True, exclude the middle third of each edge.

    Returns:
        points: (n_points, 3) array of 3D points.
    """
    n_cube = (2 * n_points) // 3
    n_tetra = n_points - n_cube

    cube_points = make_cube_points(
        n_points=n_cube,
        noise_std=noise_std,
        has_holes=has_holes,
    ).copy()
    tetra_points = make_tetrahedron_points(
        n_points=n_tetra,
        noise_std=noise_std,
        has_holes=has_holes,
    ).copy()

    # Cube: compress to left half along x, center y and z
    cube_points[:, 0] = cube_points[:, 0] * 0.5
    cube_points[:, 1] = (cube_points[:, 1] - 0.5) * 0.5 + 0.5
    cube_points[:, 2] = (cube_points[:, 2] - 0.5) * 0.5 + 0.5

    # Tetrahedron: compress to right half along x, center y and z
    tetra_points[:, 0] = tetra_points[:, 0] * 0.5 + 0.5
    tetra_points[:, 1] = (tetra_points[:, 1] - 0.5) * 0.5 + 0.5
    tetra_points[:, 2] = (tetra_points[:, 2] - 0.5) * 0.5 + 0.5

    return np.concatenate([cube_points, tetra_points], axis=0)
