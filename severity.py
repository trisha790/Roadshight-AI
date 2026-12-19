"""Transparent heuristic visual-extent estimates (not engineering ratings)."""


def estimate_visual_severity(area_percent: float, edge_density_percent: float) -> str:
    """Classify relative visual extent using box area and region edge density.

    Edge density is a small modifier to the area bands; it never implies depth.
    Thresholds are illustrative and should be calibrated for deployment data.
    """
    adjusted_area = area_percent * (1.15 if edge_density_percent >= 30 else 1.0)
    if adjusted_area < 2.0:
        return "Low"
    if adjusted_area < 6.0:
        return "Medium"
    return "High"
