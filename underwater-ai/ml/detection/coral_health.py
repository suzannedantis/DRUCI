"""
Coral & Marine Ecosystem Health Scorer.
Uses detected species counts + ratios to estimate reef health.
No extra model needed — purely rule-based post-processing.
"""

HEALTH_WEIGHTS = {
    "starfish":     -2.0,   # Crown-of-thorns starfish = coral killer
    "holothurian":  +1.5,   # Sea cucumbers = healthy reef indicator
    "echinus":       0.0,   # Sea urchins: neutral (overabundance = bad)
    "scallop":      +1.0,   # Scallops = clean water indicator
    "fish":         +1.5,   # Fish diversity = healthy reef
    "crab":         +0.5,
    "waterweeds":   -0.5,   # Excessive algae = nutrient runoff
}

RISK_THRESHOLDS = {
    "starfish_invasion": 3,     # >3 starfish = invasion risk
    "urchin_barren":     5,     # >5 urchins = urchin barren risk
}

def score_reef_health(detections: list) -> dict:
    """
    Args:
        detections: list of dicts with 'class' and 'confidence' keys

    Returns:
        health_score (0–100), risk_flags, species_summary, recommendation
    """
    # Count species
    species_count = {}
    for det in detections:
        cls = det["class"]
        species_count[cls] = species_count.get(cls, 0) + 1

    # Compute weighted score
    raw_score = 50.0  # Neutral baseline
    for species, count in species_count.items():
        weight = HEALTH_WEIGHTS.get(species, 0.0)
        raw_score += weight * count

    health_score = max(0, min(100, raw_score))

    # Risk flags
    risk_flags = []
    if species_count.get("starfish", 0) >= RISK_THRESHOLDS["starfish_invasion"]:
        risk_flags.append("⚠️ Crown-of-Thorns starfish invasion detected")
    if species_count.get("echinus", 0) >= RISK_THRESHOLDS["urchin_barren"]:
        risk_flags.append("⚠️ Sea urchin overabundance — urchin barren risk")
    if species_count.get("waterweeds", 0) > 2:
        risk_flags.append("⚠️ Excessive algae — potential nutrient pollution")

    # Health category
    if health_score >= 75:
        category, color = "Healthy", "green"
    elif health_score >= 50:
        category, color = "Moderate", "yellow"
    elif health_score >= 25:
        category, color = "Stressed", "orange"
    else:
        category, color = "Critical", "red"

    recommendation = {
        "Healthy":  "Continue monitoring. Ecosystem appears balanced.",
        "Moderate": "Investigate nutrient levels. Monitor for invasive species.",
        "Stressed": "Intervention recommended. Check water quality parameters.",
        "Critical": "Urgent intervention required. Alert marine biologists.",
    }[category]

    return {
        "health_score": round(health_score, 1),
        "category": category,
        "color": color,
        "species_count": species_count,
        "total_organisms": len(detections),
        "risk_flags": risk_flags,
        "recommendation": recommendation
    }