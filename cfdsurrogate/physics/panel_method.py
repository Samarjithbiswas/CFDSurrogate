"""
Panel Method solver for 2D potential flow around airfoils.

Implements the Hess-Smith panel method (Hess & Smith, 1967) which
solves the inviscid, incompressible potential flow by distributing
sources and a single vortex on the airfoil surface panels.

The method solves for:
1. Source strengths σ_j on each panel (satisfy no-penetration BC)
2. A single vortex strength γ (satisfy Kutta condition at TE)

Then computes the velocity and pressure coefficient at any field point.

Cp = 1 - (V/V_inf)^2  (Bernoulli's equation for incompressible flow)

This provides the ground truth for training CFDSurrogate.

Reference: Katz & Plotkin, "Low-Speed Aerodynamics" (2001), Ch. 11.

Author: Samarjith Biswas
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class PanelSolution:
    """Solution from panel method."""
    Cp_surface: np.ndarray       # Pressure coefficient on airfoil surface
    Cp_field: np.ndarray         # Cp at all mesh nodes
    velocity_x: np.ndarray       # u/u_inf at all mesh nodes
    velocity_y: np.ndarray       # v/u_inf at all mesh nodes
    velocity_mag: np.ndarray     # |V|/u_inf at all mesh nodes
    Cl: float                    # Lift coefficient
    panel_strengths: np.ndarray  # Source strengths on panels


class HessSmithPanelMethod:
    """Hess-Smith panel method for 2D inviscid flow.

    Uses constant-strength source panels + constant-strength vortex panels.
    The source strengths satisfy no-penetration (V_n = 0 on surface),
    and the vortex strength satisfies the Kutta condition at the trailing edge.

    Args:
        airfoil_coords: (N, 2) airfoil surface coordinates (ordered)
    """

    def __init__(self, airfoil_coords: np.ndarray):
        self.coords = airfoil_coords
        self.n_panels = len(airfoil_coords) - 1

        # Panel geometry
        self.xm = np.zeros(self.n_panels)  # Panel midpoints
        self.ym = np.zeros(self.n_panels)
        self.dx = np.zeros(self.n_panels)
        self.dy = np.zeros(self.n_panels)
        self.length = np.zeros(self.n_panels)
        self.theta = np.zeros(self.n_panels)  # Panel angle
        self.nx = np.zeros(self.n_panels)  # Normal x-component
        self.ny = np.zeros(self.n_panels)  # Normal y-component

        for i in range(self.n_panels):
            self.dx[i] = airfoil_coords[i + 1, 0] - airfoil_coords[i, 0]
            self.dy[i] = airfoil_coords[i + 1, 1] - airfoil_coords[i, 1]
            self.length[i] = np.sqrt(self.dx[i]**2 + self.dy[i]**2)
            self.theta[i] = np.arctan2(self.dy[i], self.dx[i])
            self.xm[i] = 0.5 * (airfoil_coords[i, 0] + airfoil_coords[i + 1, 0])
            self.ym[i] = 0.5 * (airfoil_coords[i, 1] + airfoil_coords[i + 1, 1])
            # Outward normal (rotate tangent 90° clockwise)
            self.nx[i] = self.dy[i] / self.length[i]
            self.ny[i] = -self.dx[i] / self.length[i]

    def _source_velocity(
        self, xp: np.ndarray, yp: np.ndarray, panel_idx: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Velocity induced by unit-strength source panel at field points.

        For a constant-strength source panel, the induced velocity at
        point (xp, yp) is computed by integrating the Green's function
        along the panel.

        Args:
            xp, yp: Field point coordinates (can be arrays)
            panel_idx: Index of the source panel

        Returns:
            (u, v) velocity components
        """
        # Transform to panel-local coordinates
        x1, y1 = self.coords[panel_idx]
        cos_t = np.cos(self.theta[panel_idx])
        sin_t = np.sin(self.theta[panel_idx])

        # Rotate to panel frame
        xt = (xp - x1) * cos_t + (yp - y1) * sin_t
        yt = -(xp - x1) * sin_t + (yp - y1) * cos_t
        L = self.length[panel_idx]

        # Velocity in panel frame (from constant source distribution)
        r1_sq = xt**2 + yt**2 + 1e-20
        r2_sq = (xt - L)**2 + yt**2 + 1e-20

        u_local = 0.5 / (2 * np.pi) * np.log(r2_sq / r1_sq)
        v_local = 1.0 / (2 * np.pi) * (np.arctan2(yt, xt - L) - np.arctan2(yt, xt))

        # Rotate back to global frame
        u = u_local * cos_t - v_local * sin_t
        v = u_local * sin_t + v_local * cos_t

        return u, v

    def _vortex_velocity(
        self, xp: np.ndarray, yp: np.ndarray, panel_idx: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Velocity induced by unit-strength vortex panel at field points."""
        x1, y1 = self.coords[panel_idx]
        cos_t = np.cos(self.theta[panel_idx])
        sin_t = np.sin(self.theta[panel_idx])

        xt = (xp - x1) * cos_t + (yp - y1) * sin_t
        yt = -(xp - x1) * sin_t + (yp - y1) * cos_t
        L = self.length[panel_idx]

        r1_sq = xt**2 + yt**2 + 1e-20
        r2_sq = (xt - L)**2 + yt**2 + 1e-20

        # Vortex panel (perpendicular to source panel velocity)
        u_local = 1.0 / (2 * np.pi) * (np.arctan2(yt, xt - L) - np.arctan2(yt, xt))
        v_local = -0.5 / (2 * np.pi) * np.log(r2_sq / r1_sq)

        u = u_local * cos_t - v_local * sin_t
        v = u_local * sin_t + v_local * cos_t

        return u, v

    def solve(self, alpha_deg: float = 0.0, u_inf: float = 1.0) -> np.ndarray:
        """Solve for panel source strengths and vortex strength.

        Builds the influence coefficient matrix and solves:
            [A_source  A_vortex] [sigma] = [RHS]
            [Kutta condition   ] [gamma]   [   ]

        Args:
            alpha_deg: Angle of attack [degrees]
            u_inf: Freestream velocity

        Returns:
            Solution vector [sigma_1, ..., sigma_N, gamma]
        """
        N = self.n_panels
        alpha = np.radians(alpha_deg)
        u_x = u_inf * np.cos(alpha)
        u_y = u_inf * np.sin(alpha)

        # Build influence matrix (N+1 x N+1)
        A = np.zeros((N + 1, N + 1))
        rhs = np.zeros(N + 1)

        for i in range(N):
            for j in range(N):
                # Source influence on panel i from panel j (normal component)
                us, vs = self._source_velocity(
                    np.array([self.xm[i]]), np.array([self.ym[i]]), j
                )
                A[i, j] = us[0] * self.nx[i] + vs[0] * self.ny[i]

                # Vortex influence (all panels share same gamma)
                uv, vv = self._vortex_velocity(
                    np.array([self.xm[i]]), np.array([self.ym[i]]), j
                )
                A[i, N] += uv[0] * self.nx[i] + vv[0] * self.ny[i]

            # RHS: -V_inf · n_i
            rhs[i] = -(u_x * self.nx[i] + u_y * self.ny[i])

        # Kutta condition: tangential velocity at TE panels must be equal and opposite
        # V_t(panel_0) + V_t(panel_{N-1}) = 0
        for j in range(N):
            # Tangential source influence on first and last panels
            us0, vs0 = self._source_velocity(
                np.array([self.xm[0]]), np.array([self.ym[0]]), j
            )
            usN, vsN = self._source_velocity(
                np.array([self.xm[N-1]]), np.array([self.ym[N-1]]), j
            )
            tx0 = np.cos(self.theta[0])
            ty0 = np.sin(self.theta[0])
            txN = np.cos(self.theta[N-1])
            tyN = np.sin(self.theta[N-1])

            A[N, j] = (us0[0]*tx0 + vs0[0]*ty0) + (usN[0]*txN + vsN[0]*tyN)

            # Vortex tangential influence
            uv0, vv0 = self._vortex_velocity(
                np.array([self.xm[0]]), np.array([self.ym[0]]), j
            )
            uvN, vvN = self._vortex_velocity(
                np.array([self.xm[N-1]]), np.array([self.ym[N-1]]), j
            )
            A[N, N] += (uv0[0]*tx0 + vv0[0]*ty0) + (uvN[0]*txN + vvN[0]*tyN)

        rhs[N] = -(u_x*(np.cos(self.theta[0]) + np.cos(self.theta[N-1]))
                    + u_y*(np.sin(self.theta[0]) + np.sin(self.theta[N-1])))

        # Solve linear system
        solution = np.linalg.solve(A, rhs)
        return solution

    def compute_field(
        self,
        field_points: np.ndarray,
        alpha_deg: float = 0.0,
        u_inf: float = 1.0,
    ) -> PanelSolution:
        """Compute velocity and pressure at arbitrary field points.

        Args:
            field_points: (M, 2) coordinates of evaluation points
            alpha_deg: Angle of attack [degrees]
            u_inf: Freestream velocity

        Returns:
            PanelSolution with Cp, velocity, and Cl
        """
        solution = self.solve(alpha_deg, u_inf)
        sigma = solution[:-1]  # Source strengths
        gamma = solution[-1]   # Vortex strength

        alpha = np.radians(alpha_deg)
        u_x_inf = u_inf * np.cos(alpha)
        u_y_inf = u_inf * np.sin(alpha)

        M = len(field_points)
        u_field = np.full(M, u_x_inf)
        v_field = np.full(M, u_y_inf)

        xp = field_points[:, 0]
        yp = field_points[:, 1]

        for j in range(self.n_panels):
            us, vs = self._source_velocity(xp, yp, j)
            uv, vv = self._vortex_velocity(xp, yp, j)
            u_field += sigma[j] * us + gamma * uv
            v_field += sigma[j] * vs + gamma * vv

        V_mag = np.sqrt(u_field**2 + v_field**2)
        Cp = 1.0 - (V_mag / u_inf)**2

        # Surface Cp (at panel midpoints)
        Cp_surface = np.zeros(self.n_panels)
        for i in range(self.n_panels):
            u_s = u_x_inf
            v_s = u_y_inf
            for j in range(self.n_panels):
                us, vs = self._source_velocity(
                    np.array([self.xm[i]]), np.array([self.ym[i]]), j
                )
                uv, vv = self._vortex_velocity(
                    np.array([self.xm[i]]), np.array([self.ym[i]]), j
                )
                u_s += sigma[j] * us[0] + gamma * uv[0]
                v_s += sigma[j] * vs[0] + gamma * vv[0]
            Cp_surface[i] = 1.0 - (u_s**2 + v_s**2) / u_inf**2

        # Lift coefficient from Kutta-Joukowski: L = rho * V_inf * Gamma
        # Gamma = gamma * sum(panel_lengths)
        total_circulation = gamma * self.length.sum()
        Cl = 2 * total_circulation / (u_inf * 1.0)  # Chord = 1

        return PanelSolution(
            Cp_surface=Cp_surface,
            Cp_field=Cp.astype(np.float32),
            velocity_x=(u_field / u_inf).astype(np.float32),
            velocity_y=(v_field / u_inf).astype(np.float32),
            velocity_mag=(V_mag / u_inf).astype(np.float32),
            Cl=float(Cl),
            panel_strengths=sigma,
        )
