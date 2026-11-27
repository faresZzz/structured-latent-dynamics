"""Arm naming for Phase F runs (PROTOCOL.md 29.2).

Kept free of torch so figure modules (``sld.viz``) and the reading script share one
definition of which arm a run belongs to.
"""

from __future__ import annotations


def arm_of(cfg: dict) -> str:
    """The 29.2 arm name of a run, from its own resolved config."""
    fam = cfg["family"]
    if fam == "mlp":
        return "off-noVIC" if cfg.get("w_var", 1.0) == 0 and cfg.get("w_cov", 1.0) == 0 else "off"
    if fam in ("ham", "ham_d"):
        return {"ham": "ham", "ham_d": "ham-D"}[fam]
    if fam.endswith("_k"):
        bb = fam[: -len("_k")]
        if cfg.get("lift") == "frozen":
            return f"koop-oracle-{cfg.get('radius')}"
        name = f"koop-{cfg.get('radius')}"
        if cfg.get("w_var", 1.0) == 0 and cfg.get("w_cov", 1.0) == 0:
            name += "-noVIC"
        return name if bb == "mlp" else f"{bb}:{name}"
    return fam
