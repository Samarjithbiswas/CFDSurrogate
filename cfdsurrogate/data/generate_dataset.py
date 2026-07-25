"""
Generate training data: mesh + panel method solutions for various airfoils and AoAs.
Usage: python data/generate_dataset.py --n_samples 500
Author: Samarjith Biswas
"""
from __future__ import annotations
import argparse, logging, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cfdsurrogate.physics.airfoil import (
    naca4_airfoil, generate_mesh_around_airfoil,
    compute_edge_features, compute_node_features,
)
from cfdsurrogate.physics.panel_method import HessSmithPanelMethod

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger(__name__)

AIRFOIL_CODES = ["0006", "0009", "0012", "0015", "0018", "0021",
                 "2412", "2415", "4412", "4415", "6412"]
AOA_RANGE = (-5.0, 10.0)

def generate_dataset(n_samples: int = 500, seed: int = 42):
    rng = np.random.RandomState(seed)
    graphs = []
    start = time.time()
    for i in range(n_samples):
        code = rng.choice(AIRFOIL_CODES)
        aoa = rng.uniform(*AOA_RANGE)
        try:
            coords = naca4_airfoil(code, n_points=60)
            mesh = generate_mesh_around_airfoil(coords, n_interior=200, seed=seed+i)
            nf = compute_node_features(mesh, aoa)
            ef = compute_edge_features(mesh)
            panel = HessSmithPanelMethod(coords)
            sol = panel.compute_field(mesh.nodes, aoa)
            targets = np.column_stack([sol.Cp_field, sol.velocity_x, sol.velocity_y])
            graphs.append({
                "node_features": nf, "edge_features": ef,
                "senders": mesh.edges[:, 0], "receivers": mesh.edges[:, 1],
                "targets": targets, "airfoil": code, "aoa": aoa, "Cl": sol.Cl,
            })
        except Exception as e:
            logger.debug(f"Sample {i} failed: {e}")
        if (i+1) % 50 == 0:
            logger.info(f"{i+1}/{n_samples} ({(i+1)/(time.time()-start):.1f}/s)")
    logger.info(f"Generated {len(graphs)} graphs in {time.time()-start:.1f}s")
    return graphs

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_samples", type=int, default=500)
    parser.add_argument("--output", type=str, default="data/airfoil_graphs.npz")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    graphs = generate_dataset(args.n_samples, args.seed)
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, graphs=np.array(graphs, dtype=object))
    logger.info(f"Saved {len(graphs)} graphs to {out}")

if __name__ == "__main__":
    main()
