"""Showcase & verification script for all 9 authentic Guastavino & Catalan stair topologies.

Run:
    python examples/stereotomy/02_guastavino_stair_atlas.py
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "tools", "tiling"))
if TOOLS_ROOT not in sys.path:
    sys.path.insert(0, TOOLS_ROOT)

from stereotomy.guastavino_stairs import build_all_guastavino_stairs

if __name__ == "__main__":
    print("=== Guastavino & Catalan Timbrel-Vaulted Staircase Atlas (9 Authentic Topologies) ===")
    stairs = build_all_guastavino_stairs(log=print)
    total_blocks = sum(len(s.all_bricks) for s in stairs)
    total_cols = sum(s.collisions for s in stairs)
    print(f"\nTotal: {total_blocks} masonry blocks across {len(stairs)} stair topologies, {total_cols} collisions.")
