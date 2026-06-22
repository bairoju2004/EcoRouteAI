"""
optimizer.py
------------
Step 6 of EcoRoute AI pipeline.

Purpose:
    - Generate multiple candidate routes between an origin and destination using OSMnx
    - Score each candidate using: predicted emission + hazard penalty + travel time
    - Select the lowest-score route as the "EcoRoute AI recommended route"
    - Also return the baseline (shortest/fastest) route for comparison

Run:
    python src/optimizer.py
"""

import osmnx as ox
import networkx as nx
import joblib

# Weights for the weighted-sum multi-objective score (tune these later / expose as dashboard sliders)
WEIGHTS = {
    "emission": 0.5,
    "hazard": 0.3,
    "time": 0.2,
}


def get_graph(place_name):
    """Download (or load cached) road network graph for a given place."""
    return ox.graph_from_place(place_name, network_type="drive")


def get_baseline_route(G, orig_node, dest_node):
    """Shortest path by distance - this is the 'before' comparison route."""
    return nx.shortest_path(G, orig_node, dest_node, weight="length")


def score_route(G, route, emission_model=None, hazard_lookup=None):
    """
    Compute a weighted score for a route.
    emission_model: trained model from train_model.py (loaded via joblib)
    hazard_lookup: dict mapping edge -> hazard score from nlp_module.py
    """
    total_length = sum(
        ox.utils_graph.get_route_edge_attributes(G, route, "length")
    )
    # TODO: replace with real predicted emission once model + features are wired in
    predicted_emission = total_length * 0.0002  # placeholder rough estimate

    # TODO: replace with real hazard lookup once NLP tagging is integrated
    hazard_penalty = 0.0

    travel_time = total_length / 1000 * 2  # placeholder: assume avg speed

    score = (
        WEIGHTS["emission"] * predicted_emission
        + WEIGHTS["hazard"] * hazard_penalty
        + WEIGHTS["time"] * travel_time
    )
    return score, predicted_emission, travel_time


def get_optimized_route(G, orig_node, dest_node, k=3):
    """Generate k candidate paths, score each, return the best (lowest-score) route."""
    candidates = list(
        ox.routing.k_shortest_paths(G, orig_node, dest_node, k=k, weight="length")
    )
    scored = [(route, score_route(G, route)) for route in candidates]
    best_route, best_score_info = min(scored, key=lambda x: x[1][0])
    return best_route, best_score_info


if __name__ == "__main__":
    print("optimizer.py stub - requires a graph from get_graph('Your City Name') to test.")
    print("Example usage once data is ready:")
    print("  G = get_graph('Bandung, Indonesia')")
    print("  baseline = get_baseline_route(G, orig_node, dest_node)")
    print("  best_route, info = get_optimized_route(G, orig_node, dest_node)")
