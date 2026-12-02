"""Unit tests for all 9 authentic Guastavino & Catalan stair topologies."""

from __future__ import annotations

import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TOOLS_TILING = os.path.join(REPO_ROOT, "tools", "tiling")
if TOOLS_TILING not in sys.path:
    sys.path.insert(0, TOOLS_TILING)

from stereotomy.guastavino_stairs import build_all_guastavino_stairs


def test_all_9_guastavino_stairs():
    stairs = build_all_guastavino_stairs(log=None)
    assert len(stairs) == 9
    for st in stairs:
        assert len(st.all_bricks) > 150, f"{st.key} produced too few blocks"
        assert st.collisions == 0, f"{st.key} has {st.collisions} collisions"
        assert 0.56 <= st.blondel_m <= 0.72, f"{st.key} Blondel {st.blondel_m:.3f} out of range"
        for srf in st.surfaces:
            n = srf.normal(0.5, 0.5)
            assert n[2] > 0.0, f"{st.key} soffit normal not pointing outward (+z): {n}"
    print(f"ALL 9 GUASTAVINO STAIR TOPOLOGIES PASSED ({sum(len(s.all_bricks) for s in stairs)} blocks, 0 collisions)!")


if __name__ == "__main__":
    test_all_9_guastavino_stairs()
