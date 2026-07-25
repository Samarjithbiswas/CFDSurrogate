# CFDSurrogate

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Graph Neural Network Surrogate for Computational Fluid Dynamics**

CFDSurrogate predicts steady-state aerodynamic flow fields (pressure coefficient, velocity) around 2D airfoils using a message-passing GNN on unstructured meshes — replacing traditional CFD solvers with millisecond-scale inference while generalizing across airfoil shapes, angles of attack, and mesh resolutions.

---

## Approach

Inspired by MeshGraphNets (Pfaff et al., ICLR 2021), CFDSurrogate uses an **Encode-Process-Decode** architecture that operates directly on unstructured triangular meshes:

```
Mesh Graph (nodes + edges)
    → Encoder MLPs (node/edge embeddings)
    → Processor (M rounds of message passing with residual connections)
    → Decoder MLP (predicted Cp, u, v at each node)
```

Key design choices:
- **Message passing on mesh edges**: captures local flow gradients (boundary layers, shocks)
- **15 message-passing rounds**: sufficient for information propagation across typical airfoil meshes
- **Residual connections**: stable training for deep GNN processors
- **Boundary-type encoding**: nodes carry information about whether they are interior, wall, inlet, or farfield

## Physics

Training data is generated using the **Hess-Smith panel method** (Katz & Plotkin, 2001) — a classical inviscid, incompressible flow solver that distributes source + vortex singularities on the airfoil surface. This provides:

- Pressure coefficient Cp = 1 - (V/V∞)² from Bernoulli's equation
- Velocity field (u, v) throughout the domain
- Lift coefficient Cl from the Kutta-Joukowski theorem

Airfoil geometries use the **NACA 4-digit series** (Abbott & von Doenhoff, 1959) with correct thickness distribution and camber line formulas.

## Key Features

- **Correct GNN architecture**: Encode-Process-Decode with M rounds of edge→node message passing
- **Unstructured mesh support**: operates on Delaunay triangulations, not regular grids
- **NACA 4-digit airfoil generator**: exact Abbott & von Doenhoff thickness formula with cosine spacing
- **Hess-Smith panel method**: analytical flow solver (no external CFD software needed)
- **Generalization**: train on NACA 0012, predict on NACA 4415 at unseen AoA

## Installation

```bash
git clone https://github.com/Samarjithbiswas/CFDSurrogate.git
cd CFDSurrogate
pip install -e .
```

## Quick Start

```bash
# Generate training data
python data/generate_dataset.py --n_samples 500

# Train
python -c "
from cfdsurrogate.training.trainer import GNNTrainer, TrainingConfig
trainer = GNNTrainer(TrainingConfig(epochs=100))
trainer.fit('data/airfoil_graphs.npz')
trainer.save()
"
```

## References

- Pfaff, T., Fortunato, M., Sanchez-Gonzalez, A., & Battaglia, P. (2021). Learning Mesh-Based Simulation with Graph Networks. *ICLR 2021* (Outstanding Paper Award).
- Katz, J. & Plotkin, A. (2001). *Low-Speed Aerodynamics*. Cambridge University Press.
- Abbott, I.H. & von Doenhoff, A.E. (1959). *Theory of Wing Sections*. Dover.

## Author

**Samarjith Biswas, Ph.D.**
Research Scientist III, University of Arizona, New Frontiers of Sound (NewFoS) Center
