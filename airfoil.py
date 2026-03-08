"""
NACA airfoil geometry and unstructured mesh generation.

Generates NACA 4-digit series airfoils using the standard thickness
distribution formula (Abbott & von Doenhoff, 1959). Creates triangular
unstructured meshes around the airfoil suitable for GNN input.

The NACA 4-digit formula for thickness distribution:
    y_t = 5*t * [0.2969*sqrt(x) - 0.1260*x - 0.3516*x^2 + 0.2843*x^3 - 0.1015*x^4]
where t is the maximum thickness as a fraction of chord.

For cambered airfoils (e.g., NACA 2412):
    - First digit (m): maximum camber as fraction of chord (0.02)
    - Second digit (p): location of max camber in tenths of chord (0.4)
    - Last two digits (t): max thickness as fraction of chord (0.12)

Author: Samarjith Biswas
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.spatial import Delaunay


@dataclass
class AirfoilMesh:
    """Unstructured mesh around an airfoil."""
    nodes: np.ndarray           # (N_nodes, 2) — x, y coordinates
    triangles: np.ndarray       # (N_triangles, 3) — node index triplets
    edges: np.ndarray           # (N_edges, 2) — unique edges [sender, receiver]
    boundary_mask: np.ndarray   # (N_nodes,) — 0=interior, 1=airfoil, 2=farfield
    airfoil_nodes: np.ndarray   # Indices of nodes on the airfoil surface
    n_nodes: int
    n_edges: int


def naca4_airfoil(
    digits: str = "0012",
    n_points: int = 100,
    closed_te: bool = True,
) -> np.ndarray:
    """Generate NACA 4-digit airfoil coordinates.

    Args:
        digits: 4-character string (e.g., "0012", "2412", "4415")
        n_points: Number of points per surface (total = 2*n_points - 1)
        closed_te: Close the trailing edge (sharp TE)

    Returns:
        Airfoil coordinates (N, 2), ordered from TE upper → LE → TE lower
    """
    m = int(digits[0]) / 100  # Max camber
    p = int(digits[1]) / 10   # Location of max camber
    t = int(digits[2:]) / 100 # Max thickness

    # Cosine spacing for better LE resolution (Glauert transformation)
    beta = np.linspace(0, np.pi, n_points)
    x = 0.5 * (1 - np.cos(beta))

    # Thickness distribution (NACA formula, Abbott & von Doenhoff 1959)
    # Modified last coefficient for closed TE: -0.1036 instead of -0.1015
    a4 = -0.1036 if closed_te else -0.1015
    y_t = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2
                    + 0.2843 * x**3 + a4 * x**4)

    if m == 0 and p == 0:
        # Symmetric airfoil
        x_upper = x
        y_upper = y_t
        x_lower = x
        y_lower = -y_t
    else:
        # Cambered airfoil
        y_c = np.where(
            x <= p,
            m / (p**2 + 1e-10) * (2 * p * x - x**2),
            m / ((1 - p)**2 + 1e-10) * ((1 - 2 * p) + 2 * p * x - x**2),
        )
        dy_c = np.where(
            x <= p,
            2 * m / (p**2 + 1e-10) * (p - x),
            2 * m / ((1 - p)**2 + 1e-10) * (p - x),
        )
        theta = np.arctan(dy_c)

        x_upper = x - y_t * np.sin(theta)
        y_upper = y_c + y_t * np.cos(theta)
        x_lower = x + y_t * np.sin(theta)
        y_lower = y_c - y_t * np.cos(theta)

    # Combine: upper surface (TE→LE) + lower surface (LE→TE)
    coords_upper = np.column_stack([x_upper[::-1], y_upper[::-1]])
    coords_lower = np.column_stack([x_lower[1:], y_lower[1:]])  # Skip LE (duplicate)
    coords = np.vstack([coords_upper, coords_lower])

    return coords.astype(np.float64)


def generate_mesh_around_airfoil(
    airfoil_coords: np.ndarray,
    domain_radius: float = 5.0,
    n_farfield: int = 60,
    n_interior: int = 300,
    seed: int = 42,
) -> AirfoilMesh:
    """Generate unstructured triangular mesh around an airfoil.

    Creates a circular farfield domain with the airfoil at center,
    filled with Delaunay triangulation. Interior points are distributed
    with higher density near the airfoil surface.

    Args:
        airfoil_coords: Airfoil surface points (N_surface, 2)
        domain_radius: Farfield boundary radius (in chord lengths)
        n_farfield: Points on the farfield circle
        n_interior: Additional interior points
        seed: Random seed

    Returns:
        AirfoilMesh with nodes, edges, triangles, and boundary info
    """
    rng = np.random.RandomState(seed)

    # Farfield boundary (circular)
    theta_ff = np.linspace(0, 2 * np.pi, n_farfield, endpoint=False)
    farfield_pts = np.column_stack([
        domain_radius * np.cos(theta_ff) + 0.5,  # Center at mid-chord
        domain_radius * np.sin(theta_ff),
    ])

    # Interior points with density biased toward airfoil
    interior_pts = []
    for _ in range(n_interior):
        # Sample distance from airfoil center with exponential bias
        r = rng.exponential(scale=domain_radius * 0.3)
        r = min(r, domain_radius * 0.95)
        angle = rng.uniform(0, 2 * np.pi)
        px = 0.5 + r * np.cos(angle)
        py = r * np.sin(angle)

        # Reject if inside airfoil (simplified check)
        dist_to_airfoil = np.min(np.sqrt(
            (airfoil_coords[:, 0] - px)**2 + (airfoil_coords[:, 1] - py)**2
        ))
        if dist_to_airfoil > 0.02 and np.sqrt((px - 0.5)**2 + py**2) < domain_radius * 0.95:
            interior_pts.append([px, py])

    interior_pts = np.array(interior_pts) if interior_pts else np.zeros((0, 2))

    # Combine all points
    n_airfoil = len(airfoil_coords)
    n_ff = len(farfield_pts)
    n_int = len(interior_pts)

    all_points = np.vstack([airfoil_coords, farfield_pts, interior_pts])

    # Boundary mask: 0=interior, 1=airfoil, 2=farfield
    boundary_mask = np.zeros(len(all_points), dtype=np.int32)
    boundary_mask[:n_airfoil] = 1
    boundary_mask[n_airfoil:n_airfoil + n_ff] = 2

    # Delaunay triangulation
    tri = Delaunay(all_points)
    triangles = tri.simplices

    # Extract unique edges from triangles
    edge_set = set()
    for t in triangles:
        for i in range(3):
            e = tuple(sorted([t[i], t[(i + 1) % 3]]))
            edge_set.add(e)

    edges_unique = np.array(list(edge_set))
    # Make bidirectional (for message passing in both directions)
    edges_bidir = np.vstack([edges_unique, edges_unique[:, ::-1]])

    airfoil_node_indices = np.arange(n_airfoil)

    return AirfoilMesh(
        nodes=all_points.astype(np.float32),
        triangles=triangles,
        edges=edges_bidir,
        boundary_mask=boundary_mask,
        airfoil_nodes=airfoil_node_indices,
        n_nodes=len(all_points),
        n_edges=len(edges_bidir),
    )


def compute_edge_features(mesh: AirfoilMesh) -> np.ndarray:
    """Compute edge features: relative position and distance.

    Args:
        mesh: AirfoilMesh

    Returns:
        Edge features (N_edges, 3): [dx, dy, |d|]
    """
    senders = mesh.edges[:, 0]
    receivers = mesh.edges[:, 1]

    dx = mesh.nodes[receivers, 0] - mesh.nodes[senders, 0]
    dy = mesh.nodes[receivers, 1] - mesh.nodes[senders, 1]
    dist = np.sqrt(dx**2 + dy**2)

    return np.column_stack([dx, dy, dist]).astype(np.float32)


def compute_node_features(
    mesh: AirfoilMesh,
    angle_of_attack_deg: float = 0.0,
    u_inf: float = 1.0,
) -> np.ndarray:
    """Compute input node features.

    Args:
        mesh: AirfoilMesh
        angle_of_attack_deg: Angle of attack [degrees]
        u_inf: Freestream velocity magnitude

    Returns:
        Node features (N_nodes, 6): [x, y, boundary_type, u_x, u_y, aoa]
    """
    aoa_rad = np.radians(angle_of_attack_deg)
    ux = u_inf * np.cos(aoa_rad)
    uy = u_inf * np.sin(aoa_rad)

    n = mesh.n_nodes
    features = np.zeros((n, 6), dtype=np.float32)
    features[:, 0] = mesh.nodes[:, 0]  # x coordinate
    features[:, 1] = mesh.nodes[:, 1]  # y coordinate
    features[:, 2] = mesh.boundary_mask.astype(np.float32) / 4.0  # Normalized boundary type
    features[:, 3] = ux  # Freestream u_x (broadcast to all nodes)
    features[:, 4] = uy  # Freestream u_y
    features[:, 5] = angle_of_attack_deg / 20.0  # Normalized AoA

    return features
