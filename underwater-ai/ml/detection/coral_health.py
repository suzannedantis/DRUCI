"""
Coral Reef Health Diagnostic & Actionable Intervention Engine (Benthic Pathology Assessment).
Calculates biological reef health scores, mortality indexes, thermal stress prevalence,
and generates structured, domain-specific conservation action plans (Immediate, Medium-Term, Long-Term).
"""

def score_reef_health(detections: list) -> dict:
    """
    Args:
        detections: list of dicts with 'class' and 'confidence' (and optional 'bbox') keys

    Returns:
        Comprehensive ecological assessment dictionary with:
        - health_score (0–100)
        - category, color, priority_level
        - detailed composition metrics (healthy, bleached, dead ratios)
        - diagnostic indicators (Benthic Mortality Index, Bleaching Prevalence Index)
        - primary_diagnosis
        - risk_flags
        - structured action_plan (immediate, medium_term, long_term)
    """
    species_count = {
        "healthy_coral": 0,
        "bleached_coral": 0,
        "dead_coral": 0
    }

    for det in detections:
        cls = det.get("class", "").lower().replace(" ", "_")
        if "healthy" in cls:
            species_count["healthy_coral"] += 1
        elif "bleach" in cls:
            species_count["bleached_coral"] += 1
        elif "dead" in cls:
            species_count["dead_coral"] += 1
        else:
            species_count[cls] = species_count.get(cls, 0) + 1

    total_corals = species_count["healthy_coral"] + species_count["bleached_coral"] + species_count["dead_coral"]

    if total_corals == 0:
        return {
            "health_score": 50.0,
            "category": "No Benthic Corals Detected",
            "color": "gray",
            "priority_level": "Monitoring",
            "species_count": species_count,
            "total_organisms": len(detections),
            "healthy_ratio": 0.0,
            "bleached_ratio": 0.0,
            "dead_ratio": 0.0,
            "benthic_mortality_index": 0.0,
            "bleaching_prevalence_index": 0.0,
            "risk_flags": ["ℹ️ No diagnostic coral colonies detected in the current field of view."],
            "primary_diagnosis": "The scanned image does not contain identifiable coral structures. Scene consists predominantly of open water, pelagic fauna, or uncolonized sediment.",
            "recommendation": "Adjust ROV/diver camera angle towards benthic substrate with high reef rugosity.",
            "action_plan": {
                "immediate_actions": ["Reposition survey transect to locate contiguous reef framework."],
                "medium_term_interventions": ["Cross-reference GPS bathymetry with satellite benthic habitat maps."],
                "long_term_resilience": ["Establish permanent photo-quadrat stations for longitudinal monitoring."]
            }
        }

    h_count = species_count["healthy_coral"]
    b_count = species_count["bleached_coral"]
    d_count = species_count["dead_coral"]

    h_ratio = h_count / total_corals
    b_ratio = b_count / total_corals
    d_ratio = d_count / total_corals

    # Benthic Mortality Index (BMI) = Dead / (Dead + Healthy)
    bmi = (d_count / (d_count + h_count)) if (d_count + h_count) > 0 else 0.0
    
    # Bleaching Prevalence Index (BPI) = Bleached / (Bleached + Healthy)
    bpi = (b_count / (b_count + h_count)) if (b_count + h_count) > 0 else 0.0

    # Composite Health Score: Healthy=100%, Bleached=25%, Dead=-15%
    raw_score = (h_ratio * 100.0) + (b_ratio * 25.0) - (d_ratio * 15.0)
    health_score = max(0.0, min(100.0, raw_score))

    risk_flags = []
    immediate_actions = []
    medium_term_interventions = []
    long_term_resilience = []

    # Category and Action Plan Formulation
    if b_ratio >= 0.40 or (b_count >= 3 and b_ratio >= 0.25):
        # Acute Bleaching Crisis
        category = "Acute Thermal Bleaching Event"
        color = "orange"
        priority_level = "High / Emergency"
        primary_diagnosis = (
            f"Severe bleaching alert: {b_count} bleached lesion(s) constitute {b_ratio*100:.1f}% of observed coral colonies. "
            f"Symbiodiniaceae photosynthetic density is drastically depleted, leaving white calcium carbonate skeletons exposed. "
            f"Immediate thermal stress response is required to prevent mass mortality and algal takeover."
        )
        risk_flags.append(f"🚨 Acute Bleaching Alert: {b_count} colonies ({b_ratio*100:.1f}%) exhibiting active pigment loss.")
        if d_count > 0:
            risk_flags.append(f"⚠️ Secondary Mortality: {d_count} dead rubble patches detected ({d_ratio*100:.1f}%).")

        immediate_actions = [
            "Deploy surface shade cloths or solar reflection curtains over vulnerable nursery colonies (reduces irradiance stress by 30-50%).",
            "Verify NOAA Coral Reef Watch Degree Heating Weeks (DHW); if DHW > 4, trigger regional Marine Protected Area (MPA) alert.",
            "Implement temporary 14-day localized moratorium on tourist snorkeling, scuba diving, and boat motor wakes to minimize mechanical stress."
        ]
        medium_term_interventions = [
            "Conduct Pulse-Amplitude Modulation (PAM) fluorometry surveys to measure photosynthetic yield (Fv/Fm) of stressed corals.",
            "Take biopsy cores from surviving unbleached colonies to identify heat-tolerant clades (e.g., Durusdinium trenchii).",
            "Deploy automated cold-water upwelling / localized bubble aerators if tidal currents allow."
        ]
        long_term_resilience = [
            "Initiate micro-fragmentation and land-based nursery acclimation for thermally resilient coral genotypes.",
            "Enhance herbivorous fish populations (Parrotfish, Surgeonfish) through fishing restrictions to prevent turf algae colonization on dying corals.",
            "Establish automated sensor buoys for continuous SST, pH, and dissolved oxygen telemetry."
        ]

    elif d_ratio >= 0.45 or (d_count >= 3 and bmi >= 0.50):
        # Critical Reef Collapse / Rubble
        category = "Critical / Severe Reef Collapse"
        color = "red"
        priority_level = "Critical Intervention"
        primary_diagnosis = (
            f"Severe reef degradation: Dead coral skeletons and rubble comprise {d_ratio*100:.1f}% of colonies (Benthic Mortality Index: {bmi*100:.1f}%). "
            f"Structural complexity (rugosity) is actively collapsing, leading to habitat loss for reef fish and rapid bioerosion by cyanobacteria and turf algae."
        )
        risk_flags.append(f"🛑 Severe Mortality: {d_count} dead coral patches detected (BMI: {bmi*100:.1f}%).")
        risk_flags.append("⚠️ Structural Erosion Risk: Loss of 3D reef framework and fish nursery shelter.")

        immediate_actions = [
            "Issue emergency reef restoration notice to local marine conservation authorities.",
            "Assess substrate stability: determine whether rubble fields are shifting and grinding surviving recruits.",
            "Enforce strict vessel anchoring bans; install permanent mooring buoys to prevent chain destruction."
        ]
        medium_term_interventions = [
            "Deploy Reef Stars / hexagonal steel restoration matrices over shifting rubble fields to stabilize the benthic floor.",
            "Initiate manual macroalgal culling and herbivore enhancement to clear competitive space for natural larval recruitment.",
            "Outplant fast-growing branching acroporids from regional gene banks onto consolidated substrate."
        ]
        long_term_resilience = [
            "Implement watershed catchment management to halt agricultural sediment runoff and coastal chemical discharge.",
            "Construct artificial modular bio-rock / 3D-printed calcium carbonate reef structures to rebuild lost three-dimensional architecture.",
            "Conduct annual photogrammetry and acoustic reef monitoring to track community recovery."
        ]

    elif h_ratio >= 0.70 and b_ratio < 0.15 and d_ratio < 0.20:
        # Healthy, Thriving Reef
        category = "Healthy & Resilient Reef"
        color = "green"
        priority_level = "Routine Conservation"
        primary_diagnosis = (
            f"Optimal ecological state: {h_count} living colonies comprise {h_ratio*100:.1f}% of benthic cover. "
            f"High tissue pigmentation indicates active calcification and symbiotic dinoflagellate stability. "
            f"Benthic mortality is minimal ({d_ratio*100:.1f}%), indicating strong ecological equilibrium."
        )
        risk_flags.append("✅ Thriving Living Coral Cover: High structural rugosity and natural calcification capacity.")
        if b_count > 0:
            risk_flags.append(f"ℹ️ Isolated Stress: {b_count} bleached colony observed ({b_ratio*100:.1f}%); within natural tolerance threshold.")

        immediate_actions = [
            "Log survey transect data and photographic baseline into global coral reef monitoring database (GCRMN / Reef Check).",
            "Verify water clarity and light attenuation (Secchi depth > 15m target).",
            "Maintain standard marine park patrol schedules against illegal harvesting."
        ]
        medium_term_interventions = [
            "Conduct seasonal coral spawning monitoring (gamete bundle collection for cryopreservation).",
            "Perform semi-annual benthic belt transects to detect early invasive crown-of-thorns starfish (COTS) outbreaks.",
            "Engage local community and citizen science divers for ongoing reef stewardship."
        ]
        long_term_resilience = [
            "Designate zone as an IUCN Category Ia Strict Nature Reserve or high-protection replenishment sanctuary.",
            "Protect contiguous mangrove and seagrass buffer zones that filter terrestrial sedimentation.",
            "Maintain genetic library of local resilient coral mother colonies."
        ]

    else:
        # Moderate / Vulnerable Reef Stress
        category = "Moderate Reef Stress"
        color = "yellow"
        priority_level = "Elevated Monitoring"
        primary_diagnosis = (
            f"Mixed benthic health: Living coral cover is {h_ratio*100:.1f}%, with {b_ratio*100:.1f}% bleaching and {d_ratio*100:.1f}% mortality. "
            f"The ecosystem is in a transitional phase between recovery and potential degradation. Active management can tip the balance toward full recovery."
        )
        risk_flags.append(f"⚠️ Moderate Vulnerability: Combined stress & mortality impacts {(b_ratio + d_ratio)*100:.1f}% of reef surface.")

        immediate_actions = [
            "Increase monitoring frequency from monthly to bi-weekly surveys.",
            "Inspect water column for local turbidity spikes or freshwater runoff plumes after heavy precipitation.",
            "Check for localized coral disease lesions (Black Band, White Syndrome) on colony margins."
        ]
        medium_term_interventions = [
            "Implement targeted coral pruning: clip diseased or dead branches to prevent systemic necrosis across the colony.",
            "Install temperature loggers at multiple depth stratifications (5m, 10m, 15m) to identify depth-refugia.",
            "Conduct targeted COTS (Crown-of-Thorns Starfish) manual removal if densities exceed 15 per hectare."
        ]
        long_term_resilience = [
            "Strengthen local water quality regulations addressing sewage treatment and coastal development runoff.",
            "Support natural coral recruitment by maintaining clean crustose coralline algae (CCA) substrates.",
            "Establish multi-stakeholder coral reef resilience committee."
        ]

    recommendation = {
        "Healthy & Resilient Reef": "Ecosystem exhibits robust calcification. Continue baseline ecological monitoring.",
        "Moderate Reef Stress": "Early stress indicators observed. Track local SST and enforce localized protection.",
        "Acute Thermal Bleaching Event": "Significant bleaching underway. Urgent cooling/shading intervention required.",
        "Critical / Severe Reef Collapse": "Severe coral mortality. Immediate conservation intervention and substrate stabilization required."
    }.get(category, "Continue monitoring.")

    return {
        "health_score": round(health_score, 1),
        "category": category,
        "color": color,
        "priority_level": priority_level,
        "species_count": species_count,
        "total_organisms": total_corals,
        "healthy_ratio": round(h_ratio, 3),
        "bleached_ratio": round(b_ratio, 3),
        "dead_ratio": round(d_ratio, 3),
        "benthic_mortality_index": round(bmi, 3),
        "bleaching_prevalence_index": round(bpi, 3),
        "risk_flags": risk_flags,
        "primary_diagnosis": primary_diagnosis,
        "recommendation": recommendation,
        "action_plan": {
            "immediate_actions": immediate_actions,
            "medium_term_interventions": medium_term_interventions,
            "long_term_resilience": long_term_resilience
        }
    }