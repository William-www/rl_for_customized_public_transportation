def calculate_tiered_fare(ideal_distance_km):
    """
    Calculates the fare for a single passenger based on a tiered pricing model.
    This model is designed for a customized bus service, balancing affordability and profitability.

    Args:
        ideal_distance_km (float): The ideal shortest-path distance for the passenger's journey in km.

    Returns:
        float: The calculated fare for the journey.
    """
    # Tier 1: Base fare for short trips
    if 0 < ideal_distance_km <= 5:
        return 6.0
    
    # Tier 2: Mid-range trips with a standard per-km rate
    elif 5 < ideal_distance_km <= 20:
        base_fare_tier1 = 6.0
        distance_in_tier2 = ideal_distance_km - 5
        fare_tier2 = distance_in_tier2 * 0.8
        return base_fare_tier1 + fare_tier2
        
    # Tier 3: Long-distance trips with a reduced per-km rate
    elif ideal_distance_km > 20:
        base_fare_tier1 = 6.0
        fare_tier2 = (20 - 5) * 0.8  # Fare for the entire Tier 2 segment
        distance_in_tier3 = ideal_distance_km - 20
        fare_tier3 = distance_in_tier3 * 0.5
        return base_fare_tier1 + fare_tier2 + fare_tier3
        
    # If distance is zero or negative, fare is zero.
    return 0.0 