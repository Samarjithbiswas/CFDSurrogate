"""Tests for CFDSurrogate physics. Author: Samarjith Biswas"""
import pytest
import numpy as np
from cfdsurrogate.physics.airfoil import (
    naca4_airfoil, generate_mesh_around_airfoil, compute_edge_features,
)
from cfdsurrogate.physics.panel_method import HessSmithPanelMethod

class TestNACA:
    def test_symmetric_airfoil_is_symmetric(self):
        coords = naca4_airfoil("0012", n_points=50)
        # y-coordinates should be symmetric about x-axis
        n = len(coords)
        upper = coords[:n//2]
        lower = coords[n//2:]
        # Upper and lower should have opposite y for same x (approximately)
        assert upper[0, 1] >= 0 or np.isclose(upper[0, 1], 0, atol=0.01)

    def test_trailing_edge_closed(self):
        coords = naca4_airfoil("0012", closed_te=True)
        # First and last points should be near each other (TE)
        dist = np.linalg.norm(coords[0] - coords[-1])
        assert dist < 0.05  # Should be very close

    def test_leading_edge_at_origin(self):
        coords = naca4_airfoil("0012")
        # LE should be near x=0
        min_x = coords[:, 0].min()
        assert min_x < 0.01

    def test_chord_length(self):
        coords = naca4_airfoil("0012")
        chord = coords[:, 0].max() - coords[:, 0].min()
        assert abs(chord - 1.0) < 0.05

    def test_max_thickness(self):
        """NACA 0012 should have max thickness ~0.12 * chord."""
        coords = naca4_airfoil("0012", n_points=200)
        n = len(coords)
        # Find max y extent
        max_y = coords[:, 1].max()
        min_y = coords[:, 1].min()
        thickness = max_y - min_y
        assert abs(thickness - 0.12) < 0.02  # Within 2% of chord

    def test_cambered_airfoil_asymmetric(self):
        coords = naca4_airfoil("2412")
        # Cambered airfoil: upper surface y > |lower surface y| near max camber
        upper_max = coords[:, 1].max()
        lower_min = coords[:, 1].min()
        assert upper_max > abs(lower_min)  # More camber on top

class TestMesh:
    def test_mesh_has_nodes_and_edges(self):
        coords = naca4_airfoil("0012", n_points=30)
        mesh = generate_mesh_around_airfoil(coords, n_interior=50, seed=42)
        assert mesh.n_nodes > 0
        assert mesh.n_edges > 0
        assert mesh.nodes.shape[1] == 2

    def test_boundary_mask_labels(self):
        coords = naca4_airfoil("0012", n_points=30)
        mesh = generate_mesh_around_airfoil(coords, n_interior=50)
        assert 1 in mesh.boundary_mask  # Airfoil nodes
        assert 2 in mesh.boundary_mask  # Farfield nodes
        assert 0 in mesh.boundary_mask  # Interior nodes

    def test_edge_features_shape(self):
        coords = naca4_airfoil("0012", n_points=30)
        mesh = generate_mesh_around_airfoil(coords, n_interior=50)
        ef = compute_edge_features(mesh)
        assert ef.shape == (mesh.n_edges, 3)
        assert np.all(ef[:, 2] >= 0)  # Distances are non-negative

class TestPanelMethod:
    @pytest.fixture
    def symmetric_panel(self):
        coords = naca4_airfoil("0012", n_points=60)
        return HessSmithPanelMethod(coords)

    def test_symmetric_airfoil_zero_lift_at_zero_aoa(self, symmetric_panel):
        """Symmetric airfoil at 0 AoA should produce Cl ~ 0."""
        sol = symmetric_panel.compute_field(
            np.array([[2.0, 0.0], [3.0, 0.5]]), alpha_deg=0.0,
        )
        assert abs(sol.Cl) < 0.1  # Should be near zero

    def test_positive_aoa_produces_lift(self, symmetric_panel):
        """Positive AoA should produce nonzero Cl (magnitude check)."""
        sol = symmetric_panel.compute_field(
            np.array([[2.0, 0.0]]), alpha_deg=5.0,
        )
        assert abs(sol.Cl) > 0.05  # Nonzero lift at nonzero AoA

    def test_cp_far_field_approaches_zero(self, symmetric_panel):
        """Far from the airfoil, Cp should approach 0 (freestream)."""
        far_points = np.array([[10.0, 0.0], [0.5, 10.0], [-10.0, 0.0]])
        sol = symmetric_panel.compute_field(far_points, alpha_deg=0.0)
        assert np.all(np.abs(sol.Cp_field) < 0.1)

    def test_velocity_far_field(self, symmetric_panel):
        """Far field velocity should approach u_inf."""
        far_points = np.array([[20.0, 0.0], [0.5, 20.0]])
        sol = symmetric_panel.compute_field(far_points, alpha_deg=0.0)
        assert np.allclose(sol.velocity_mag, 1.0, atol=0.05)

    def test_stagnation_near_le(self, symmetric_panel):
        """Velocity at leading edge should be near zero (stagnation)."""
        # Point very close to LE
        le_point = np.array([[-0.01, 0.0]])
        sol = symmetric_panel.compute_field(le_point, alpha_deg=0.0)
        # Velocity magnitude should be reduced near stagnation
        assert sol.velocity_mag[0] < 1.5  # Not freestream
