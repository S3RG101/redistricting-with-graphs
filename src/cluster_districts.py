"""
cluster_districts.py   (pipeline step 4)

Groups the 144 New York PUMAs into 26 districts so that:
  * each district is ONE connected piece on the map, and
  * PUMAs in the same district have similar community profiles, and
  * district populations are as equal as whole PUMAs allow.

Every clustering method goes through the SAME steps, so that the method is
the only thing that differs between results (see "What stays fixed between
experiments" in the README):

  1. Clustering (--method), which does not look at population:
     * agglomerative: scikit-learn AgglomerativeClustering (Ward linkage) with
       a connectivity matrix, so only neighboring groups can ever be merged.
       Uses the PCA profile vectors; every district is connected by construction.
     * spectral: scikit-learn SpectralClustering on the step 3 similarity
       graph (edge weight = profile similarity, only between neighbors). It
       cuts the graph where similarity is low. Districts are usually, but not
       always, connected.
  2. Contiguity repair: any district in several pieces keeps its most
     populated piece; each other piece joins the neighboring district it is
     most similar to. Does nothing when every district is already connected.
  3. Population balance: balance_population repeatedly moves one border PUMA
     to a neighboring district when that makes populations more equal (or
     passes PUMAs along a chain of districts when no single move helps),
     without ever splitting a district, until every district is within the
     tolerance or nothing helps.

Representations (--representation, see src/puma_profiles.py): every step
that makes a decision (clustering, repair) uses the chosen representation's
profiles and similarity graph. Every score is ALSO measured in the fixed
reference space (results/puma_feature_means.csv: each PUMA's mean of all 178
feature columns), which does not depend on the representation, so results of
different representations can be compared.

Inputs:  results/puma_profiles[_<representation>].csv (step 2),
         results/puma_edges[_<representation>].csv (step 3),
         results/puma_feature_means.csv (step 2, reference space for scoring)
Output:  results/districts_<method>[_<representation>].csv with one row per PUMA:
    PUMA, population, district_raw, district
    (district_raw = straight from the clustering, district = after repair and balancing;
     no suffix for the default pca representation)

Usage (run from the project root folder, with .venv activated):
    python src\\cluster_districts.py
    python src\\cluster_districts.py --method spectral
    python src\\cluster_districts.py --method spectral --representation umap
    python src\\cluster_districts.py --tolerance 0.10
"""

import argparse

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.cluster import AgglomerativeClustering, SpectralClustering

from features import field_of_feature
from puma_graph import (find_connected_pieces, load_edges, load_feature_means, load_profiles,
                        neighbors_from_edges, profile_columns, reweight_edges)
from puma_profiles import DEFAULT_REPRESENTATION, REPRESENTATIONS, RESULTS_DIR, representation_suffix


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# New York's number of congressional districts (2020 apportionment)
NUMBER_OF_DISTRICTS = 26

# Balancing stops once every district is within +-5% of the ideal population
POPULATION_TOLERANCE = 0.05

# Clustering methods that can be chosen with --method
METHODS = ["agglomerative", "spectral"]
DEFAULT_METHOD = "agglomerative"

# Seed for methods with a random part (spectral). Agglomerative ignores it.
RANDOM_STATE = 0


def output_path(method, representation=DEFAULT_REPRESENTATION):
    """
    Path of the district CSV for one method and representation, e.g.
    results/districts_spectral.csv (pca) or results/districts_spectral_umap.csv.
    """
    return RESULTS_DIR / ("districts_" + method + representation_suffix(representation) + ".csv")


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------

def build_connectivity_matrix(pumas, neighbors):
    """Sparse 0/1 matrix: entry (i, j) = 1 if PUMA i and PUMA j are neighbors."""
    position = {}
    for index, puma in enumerate(pumas):
        position[puma] = index

    rows = []
    columns = []
    for puma in pumas:
        for neighbor in neighbors[puma]:
            rows.append(position[puma])
            columns.append(position[neighbor])

    values = np.ones(len(rows))
    return csr_matrix((values, (rows, columns)), shape=(len(pumas), len(pumas)))


def build_similarity_matrix(pumas, edges):
    """
    Sparse symmetric matrix: entry (i, j) = similarity of PUMA i and PUMA j
    (column "similarity" of the step 3 edge table) if they are neighbors, else 0.
    """
    position = {}
    for index, puma in enumerate(pumas):
        position[puma] = index

    rows = []
    columns = []
    values = []
    for puma_a, puma_b, similarity in zip(edges["PUMA_A"], edges["PUMA_B"], edges["similarity"]):
        # Each edge is listed once in the table; put it in both (A, B) and (B, A)
        rows.append(position[puma_a])
        columns.append(position[puma_b])
        values.append(similarity)
        rows.append(position[puma_b])
        columns.append(position[puma_a])
        values.append(similarity)

    return csr_matrix((values, (rows, columns)), shape=(len(pumas), len(pumas)))


def cluster_agglomerative(pumas, vectors, neighbors, number_of_districts):
    """
    Ward agglomerative clustering, allowed to merge only neighboring groups.
    Returns a Series PUMA -> district number.
    """
    connectivity = build_connectivity_matrix(pumas, neighbors)
    model = AgglomerativeClustering(
        n_clusters=number_of_districts,
        connectivity=connectivity,
        linkage="ward",
    )
    labels = model.fit_predict(vectors)
    return pd.Series(labels, index=pumas)


def cluster_spectral(pumas, edges, number_of_districts, random_state=RANDOM_STATE):
    """
    Spectral clustering of the PUMA similarity graph from step 3.

    It looks for the split into number_of_districts groups that cuts as little
    similarity as possible (normalized cut), relative to each group's size.
    Only neighbors have an edge, so a cut always runs along PUMA borders.
    assign_labels="cluster_qr" turns the spectral embedding into labels
    without k-means, so the result does not depend on random starting points.
    Returns a Series PUMA -> district number.
    """
    similarity = build_similarity_matrix(pumas, edges)
    model = SpectralClustering(
        n_clusters=number_of_districts,
        affinity="precomputed",     # use our similarity graph as it is
        assign_labels="cluster_qr",
        random_state=random_state,
    )
    labels = model.fit_predict(similarity)

    found = len(set(labels))
    if found != number_of_districts:
        raise ValueError("Spectral clustering found " + str(found) + " districts instead of "
                         + str(number_of_districts))
    return pd.Series(labels, index=pumas)


def cluster(method, pumas, vectors, neighbors, edges, number_of_districts, random_state=RANDOM_STATE):
    """Run one clustering method (a name from METHODS). Returns a Series PUMA -> district number."""
    if method == "agglomerative":
        return cluster_agglomerative(pumas, vectors, neighbors, number_of_districts)
    if method == "spectral":
        return cluster_spectral(pumas, edges, number_of_districts, random_state)
    raise ValueError("Unknown clustering method: " + str(method))


# ---------------------------------------------------------------------------
# Contiguity repair
# ---------------------------------------------------------------------------

def similarity_lookup(edges):
    """Dict (PUMA_A, PUMA_B) -> similarity, with both orders of every edge."""
    lookup = {}
    for puma_a, puma_b, similarity in zip(edges["PUMA_A"], edges["PUMA_B"], edges["similarity"]):
        lookup[(puma_a, puma_b)] = similarity
        lookup[(puma_b, puma_a)] = similarity
    return lookup


def repair_contiguity(assignment, neighbors, edges, population):
    """
    Make every district one connected piece.

    For each district made of several pieces, the piece with the most people
    stays. Every other piece joins the neighboring district it shares the
    most similarity with (sum of the edge similarities across the border).
    Pieces always move whole, so this never creates new pieces, and the
    number of districts does not change.

    Returns (new assignment Series, number of PUMAs moved).
    Districts that are already connected are left untouched, so for an
    assignment that is already connected this changes nothing.
    """
    assignment = assignment.copy()
    similarity = similarity_lookup(edges)
    pumas_moved = 0

    while True:
        moved_a_piece = False

        for district in sorted(assignment.unique()):
            pieces = find_connected_pieces(members_of(assignment, district), neighbors)
            if len(pieces) <= 1:
                continue

            # Keep the most populated piece; sorted() of the PUMAs breaks ties the same way every run
            pieces.sort(key=lambda piece: (population[list(piece)].sum(), sorted(piece)), reverse=True)

            for piece in pieces[1:]:
                # Total similarity from this piece to each neighboring district
                border_similarity = {}
                for puma in piece:
                    for neighbor in neighbors[puma]:
                        other_district = assignment[neighbor]
                        if neighbor in piece or other_district == district:
                            continue
                        border_similarity[other_district] = (border_similarity.get(other_district, 0.0)
                                                             + similarity[(puma, neighbor)])

                # Most similar neighboring district (lowest number on a tie)
                best = sorted(border_similarity, key=lambda other: (-border_similarity[other], other))[0]
                for puma in piece:
                    assignment[puma] = best
                    pumas_moved = pumas_moved + 1
                moved_a_piece = True

        if not moved_a_piece:
            break

    return assignment, pumas_moved


# ---------------------------------------------------------------------------
# Population balancing
# ---------------------------------------------------------------------------

def members_of(assignment, district):
    """List of PUMAs currently assigned to a district."""
    return list(assignment.index[assignment == district])


def stays_connected_without(assignment, district, removed_puma, neighbors):
    """True if the district is still one piece (and not empty) after removing removed_puma."""
    remaining = []
    for puma in members_of(assignment, district):
        if puma != removed_puma:
            remaining.append(puma)
    if len(remaining) == 0:
        return False
    return len(find_connected_pieces(remaining, neighbors)) == 1


def squared_deviation_total(assignment, population, ideal, districts):
    """Sum of (district population - ideal)^2 over the given districts."""
    district_population = population.groupby(assignment).sum()
    total = 0.0
    for district in districts:
        total = total + (district_population[district] - ideal) ** 2
    return total


def find_best_single_move(assignment, neighbors, population, ideal):
    """
    Look at every border PUMA and every neighboring district it could join.
    Return the (puma, destination) move that most reduces the sum of squared
    population deviations, or None if no move reduces it.
    A move is only allowed if the district it leaves stays in one piece.
    """
    district_population = population.groupby(assignment).sum()
    best_gain = 0.0
    best_move = None

    for puma in assignment.index:
        source = assignment[puma]

        # Districts this PUMA borders (other than its own)
        destinations = set()
        for neighbor in neighbors[puma]:
            if assignment[neighbor] != source:
                destinations.add(assignment[neighbor])

        puma_population = population[puma]
        source_population = district_population[source]

        for destination in destinations:
            destination_population = district_population[destination]

            # Squared deviations of the two districts before and after the move
            before = (source_population - ideal) ** 2 + (destination_population - ideal) ** 2
            after = ((source_population - puma_population - ideal) ** 2
                     + (destination_population + puma_population - ideal) ** 2)
            gain = before - after

            if gain > best_gain:
                # Only check connectivity for moves that would be the new best (it is the slow part)
                if stays_connected_without(assignment, source, puma, neighbors):
                    best_gain = gain
                    best_move = (puma, destination)

    return best_move


def district_neighbors(assignment, neighbors):
    """Dict district -> set of districts it shares a border with."""
    result = {}
    for district in assignment.unique():
        result[district] = set()
    for puma in assignment.index:
        for neighbor in neighbors[puma]:
            if assignment[neighbor] != assignment[puma]:
                result[assignment[puma]].add(assignment[neighbor])
    return result


def shortest_district_paths(start, adjacent_districts):
    """
    Breadth-first search over districts. Returns a dict district -> path
    (list of districts from start to that district), nearest districts first.
    """
    paths = {start: [start]}
    queue = [start]
    while len(queue) > 0:
        current = queue.pop(0)
        for neighbor in sorted(adjacent_districts[current]):
            if neighbor not in paths:
                paths[neighbor] = paths[current] + [neighbor]
                queue.append(neighbor)
    return paths


def find_chain_move(assignment, neighbors, population, ideal):
    """
    Used when no single move helps, typically because an overpopulated
    district only borders other overpopulated districts.

    For an overpopulated district A and an underpopulated district Z, follow
    the shortest chain of neighboring districts A -> B -> ... -> Z and pass
    one border PUMA along each link (A gives one to B, B gives one to C, ...).
    The net effect moves population from A toward Z.

    Returns the new assignment if some chain reduces the sum of squared
    population deviations, otherwise None.
    """
    district_population = population.groupby(assignment).sum()
    deviation = district_population - ideal
    adjacent_districts = district_neighbors(assignment, neighbors)

    # Try the most overpopulated districts first
    overpopulated = list(deviation[deviation > 0].sort_values(ascending=False).index)

    for start in overpopulated:
        paths = shortest_district_paths(start, adjacent_districts)

        # Try underpopulated districts, nearest first
        for target, path in paths.items():
            if deviation[target] >= 0 or len(path) < 3:
                continue  # need an underpopulated target; chains of 2 are single moves

            # Simulate passing one PUMA along every link of the chain
            trial = assignment.copy()
            chain_works = True
            for link in range(len(path) - 1):
                giver = path[link]
                receiver = path[link + 1]

                # Border PUMAs of the giver that touch the receiver and can leave safely
                candidates = []
                for puma in members_of(trial, giver):
                    touches_receiver = False
                    for neighbor in neighbors[puma]:
                        if trial[neighbor] == receiver:
                            touches_receiver = True
                    if touches_receiver and stays_connected_without(trial, giver, puma, neighbors):
                        candidates.append(puma)

                if len(candidates) == 0:
                    chain_works = False
                    break

                # How many people the giver has above the ideal right now
                # (including anything it just received earlier in this chain)
                giver_population = population[members_of(trial, giver)].sum()
                giver_excess = giver_population - ideal

                # Pass the PUMA whose population is closest to that excess
                candidates.sort(key=lambda puma: abs(population[puma] - giver_excess))
                trial[candidates[0]] = receiver

            if not chain_works:
                continue

            before = squared_deviation_total(assignment, population, ideal, path)
            after = squared_deviation_total(trial, population, ideal, path)
            if after < before:
                return trial

    return None


def balance_population(assignment, neighbors, population, tolerance, max_steps=1000):
    """
    Greedy local search that makes district populations more equal while
    keeping every district in one piece. At each step:
      1. make the best single PUMA move, if one reduces
         sum over districts of (population - ideal)^2;
      2. otherwise try a chain move (see find_chain_move).
    Stops when all districts are within the tolerance, or nothing helps.
    Every step strictly lowers the sum of squares, so it cannot loop forever.
    Returns (new assignment Series, single moves made, chain moves made).
    """
    assignment = assignment.copy()
    ideal = population.sum() / assignment.nunique()
    single_moves = 0
    chain_moves = 0

    for step in range(max_steps):
        district_population = population.groupby(assignment).sum()
        worst_deviation = ((district_population - ideal).abs() / ideal).max()
        if worst_deviation <= tolerance:
            break

        # 1. Best single move
        move = find_best_single_move(assignment, neighbors, population, ideal)
        if move is not None:
            puma, destination = move
            assignment[puma] = destination
            single_moves = single_moves + 1
            continue

        # 2. Chain move
        new_assignment = find_chain_move(assignment, neighbors, population, ideal)
        if new_assignment is None:
            break
        assignment = new_assignment
        chain_moves = chain_moves + 1

    return assignment, single_moves, chain_moves


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def profile_variance_explained(assignment, vectors, population):
    """
    How well the districts group similar PUMAs, from 0 to 1 (like R^2):
        1 - (variation of profiles inside districts) / (total variation of profiles)
    Every PUMA counts in proportion to its population. Higher = more similar
    communities inside each district.
    """
    weights = population[vectors.index].to_numpy()
    values = vectors.to_numpy()

    # Total variation around the statewide average profile
    overall_mean = np.average(values, axis=0, weights=weights)
    total = np.sum(weights * np.sum((values - overall_mean) ** 2, axis=1))

    # Variation around each district's own average profile
    within = 0.0
    for district in assignment.unique():
        is_member = (assignment[vectors.index] == district).to_numpy()
        member_values = values[is_member]
        member_weights = weights[is_member]
        district_mean = np.average(member_values, axis=0, weights=member_weights)
        within = within + np.sum(member_weights * np.sum((member_values - district_mean) ** 2, axis=1))

    return 1.0 - within / total


def variance_explained_per_field(assignment, vectors, population):
    """
    Like profile_variance_explained, but separately for every field of the
    reference space (all the columns of one field, e.g. the 23 SOCP columns,
    count together). Returns a dict field -> value from 0 to 1.
    Lets a field with few columns (e.g. AGEP) count as much as one with many
    (e.g. ANC1P) when the values are averaged.
    """
    weights = population[vectors.index].to_numpy()
    values = vectors.to_numpy()
    overall_mean = np.average(values, axis=0, weights=weights)

    # Total and within-district variation of every column
    total_per_column = np.sum(weights[:, None] * (values - overall_mean) ** 2, axis=0)
    within_per_column = np.zeros(values.shape[1])
    for district in assignment.unique():
        is_member = (assignment[vectors.index] == district).to_numpy()
        member_values = values[is_member]
        member_weights = weights[is_member]
        district_mean = np.average(member_values, axis=0, weights=member_weights)
        within_per_column = within_per_column + np.sum(
            member_weights[:, None] * (member_values - district_mean) ** 2, axis=0)

    # Add the columns of each field together
    total_per_field = {}
    within_per_field = {}
    for column, total, within in zip(vectors.columns, total_per_column, within_per_column):
        field = field_of_feature(column)
        total_per_field[field] = total_per_field.get(field, 0.0) + total
        within_per_field[field] = within_per_field.get(field, 0.0) + within

    result = {}
    for field in total_per_field:
        result[field] = 1.0 - within_per_field[field] / total_per_field[field]
    return result


def similarity_cut(assignment, edges):
    """
    Share of the graph's total edge similarity that crosses district borders,
    from 0 to 1. Lower = fewer pairs of similar neighbors were split apart.
    (This is close to what spectral clustering optimizes, just as profile
    variance explained is what Ward optimizes, so both are always reported.)
    """
    district_a = assignment[edges["PUMA_A"]].to_numpy()
    district_b = assignment[edges["PUMA_B"]].to_numpy()
    crosses_border = district_a != district_b
    return edges["similarity"][crosses_border].sum() / edges["similarity"].sum()


def load_reference(edges):
    """
    The fixed reference space used to score every representation:
      * "vectors": each PUMA's mean of all feature columns (results/puma_feature_means.csv)
      * "edges":   the same neighbor edges, with similarities measured between
                   those vectors (same rule as step 3: sigma = median neighbor distance)
    """
    feature_means = load_feature_means()
    return {
        "vectors": feature_means[profile_columns(feature_means)],
        "edges": reweight_edges(edges, feature_means),
    }


def evaluate(assignment, neighbors, population, vectors, edges, reference=None):
    """
    The key quality numbers of an assignment, as a dict:
        districts, split_districts, worst_deviation (0.05 = 5%),
        profile_variance_explained (0-1), similarity_cut (0-1)
    The last two are measured in the representation's own space and graph,
    so they can only be compared between results of the SAME representation.

    With a reference (from load_reference), also adds the scores in the
    fixed reference space, which CAN be compared across representations:
        reference_variance_explained (0-1, all feature columns together),
        mean_field_variance_explained (0-1, average over fields),
        reference_similarity_cut (0-1)
    """
    ideal = population.sum() / assignment.nunique()
    district_population = population.groupby(assignment).sum()
    deviation = (district_population - ideal) / ideal

    # Check that every district is one connected piece
    disconnected = 0
    for district in assignment.unique():
        if len(find_connected_pieces(members_of(assignment, district), neighbors)) > 1:
            disconnected = disconnected + 1

    scores = {
        "districts": assignment.nunique(),
        "split_districts": disconnected,
        "worst_deviation": deviation.abs().max(),
        "profile_variance_explained": profile_variance_explained(assignment, vectors, population),
        "similarity_cut": similarity_cut(assignment, edges),
    }

    if reference is not None:
        per_field = variance_explained_per_field(assignment, reference["vectors"], population)
        scores["reference_variance_explained"] = profile_variance_explained(
            assignment, reference["vectors"], population)
        scores["mean_field_variance_explained"] = float(np.mean(list(per_field.values())))
        scores["reference_similarity_cut"] = similarity_cut(assignment, reference["edges"])
    return scores


def summarize(stage_name, assignment, neighbors, population, vectors, edges, reference=None):
    """Print the key quality numbers of an assignment (a second line for the reference space)."""
    scores = evaluate(assignment, neighbors, population, vectors, edges, reference)
    print("  " + stage_name.ljust(18)
          + "districts " + str(scores["districts"]).rjust(3)
          + " | split districts " + str(scores["split_districts"]).rjust(2)
          + " | worst pop. deviation " + ("%+.1f%%" % (100 * scores["worst_deviation"])).rjust(7)
          + " | profile variance explained " + ("%.1f%%" % (100 * scores["profile_variance_explained"])).rjust(6)
          + " | similarity cut " + ("%.1f%%" % (100 * scores["similarity_cut"])).rjust(6))
    if reference is not None:
        print("  " + "".ljust(18) + "reference space:"
              + " variance explained " + ("%.1f%%" % (100 * scores["reference_variance_explained"])).rjust(6)
              + " | mean over fields " + ("%.1f%%" % (100 * scores["mean_field_variance_explained"])).rjust(6)
              + " | similarity cut " + ("%.1f%%" % (100 * scores["reference_similarity_cut"])).rjust(6))


def print_district_table(assignment, population):
    """Print each district's number of PUMAs, population, and deviation from the ideal."""
    ideal = population.sum() / assignment.nunique()
    print()
    print("  Ideal population per district:", int(round(ideal)))
    print("  " + "district".ljust(10) + "PUMAs".rjust(6) + "population".rjust(12) + "deviation".rjust(11))
    for district in sorted(assignment.unique()):
        members = members_of(assignment, district)
        district_population = population[members].sum()
        deviation = (district_population - ideal) / ideal
        print("  " + str(district).ljust(10) + str(len(members)).rjust(6)
              + str(int(district_population)).rjust(12) + ("%+.1f%%" % (100 * deviation)).rjust(11))


def renumber_districts(assignment):
    """
    Renumber districts 1, 2, 3, ... in the order they first appear when PUMAs
    are sorted by code (low codes are western NY, high codes are NYC/Long Island).
    """
    new_numbers = {}
    for puma in sorted(assignment.index):
        old = assignment[puma]
        if old not in new_numbers:
            new_numbers[old] = len(new_numbers) + 1
    return assignment.map(new_numbers)


# ---------------------------------------------------------------------------
# The full step 4 pipeline (shared by every method)
# ---------------------------------------------------------------------------

def load_inputs(representation=DEFAULT_REPRESENTATION):
    """
    Load the step 2 and 3 results of one representation.
    Returns (pumas, vectors, population, neighbors, edges).
    """
    profiles = load_profiles(representation)
    edges = load_edges(representation)
    neighbors = neighbors_from_edges(edges)

    pumas = list(profiles.index)
    vectors = profiles[profile_columns(profiles)]
    population = profiles["population"]
    return pumas, vectors, population, neighbors, edges


def build_districts(method, pumas, vectors, population, neighbors, edges,
                    number_of_districts=NUMBER_OF_DISTRICTS, tolerance=POPULATION_TOLERANCE,
                    random_state=RANDOM_STATE):
    """
    Run the same three steps for any method: cluster -> repair contiguity -> balance population.
    Returns a dict with the assignment after each step ("raw", "repaired",
    "balanced") and how many changes each step made.
    """
    raw = cluster(method, pumas, vectors.to_numpy(), neighbors, edges, number_of_districts, random_state)
    repaired, repair_moves = repair_contiguity(raw, neighbors, edges, population)
    balanced, single_moves, chain_moves = balance_population(repaired, neighbors, population, tolerance)
    return {
        "raw": raw,
        "repaired": repaired,
        "balanced": balanced,
        "repair_moves": repair_moves,
        "single_moves": single_moves,
        "chain_moves": chain_moves,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    """Load the step 2 and 3 results, cluster, repair, balance, evaluate, and save."""
    parser = argparse.ArgumentParser(description="Group PUMAs into contiguous, population-balanced districts.")
    parser.add_argument("--method", default=DEFAULT_METHOD, choices=METHODS,
                        help="Clustering method (default: agglomerative)")
    parser.add_argument("--representation", default=DEFAULT_REPRESENTATION, choices=REPRESENTATIONS,
                        help="Which PUMA profiles and similarity graph to cluster (default: pca)")
    parser.add_argument("--districts", type=int, default=NUMBER_OF_DISTRICTS,
                        help="Number of districts (default: 26)")
    parser.add_argument("--tolerance", type=float, default=POPULATION_TOLERANCE,
                        help="Allowed population deviation, e.g. 0.05 = +-5%% (default: 0.05)")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE,
                        help="Random seed for methods that use one (default: 0)")
    arguments = parser.parse_args()

    pumas, vectors, population, neighbors, edges = load_inputs(arguments.representation)
    reference = load_reference(edges)

    print("Method:", arguments.method, "| representation:", arguments.representation,
          "| PUMAs:", len(pumas), "| districts:", arguments.districts,
          "| population tolerance: +-" + str(round(100 * arguments.tolerance, 1)) + "%")
    print()

    result = build_districts(arguments.method, pumas, vectors, population, neighbors, edges,
                             arguments.districts, arguments.tolerance, arguments.seed)
    raw = result["raw"]
    balanced = result["balanced"]

    summarize("raw clustering", raw, neighbors, population, vectors, edges, reference)
    summarize("after repair", result["repaired"], neighbors, population, vectors, edges, reference)
    summarize("after balancing", balanced, neighbors, population, vectors, edges, reference)
    print("  (repair moved", result["repair_moves"], "PUMAs; balancing made", result["single_moves"],
          "single moves and", result["chain_moves"], "chain moves)")

    # Consistent district numbers 1..26 for both stages
    final = renumber_districts(balanced)
    print_district_table(final, population)

    # Save one row per PUMA with both stages
    table = pd.DataFrame({
        "population": population[pumas],
        "district_raw": renumber_districts(raw),
        "district": final,
    })
    table.index.name = "PUMA"
    path = output_path(arguments.method, arguments.representation)
    table.to_csv(path)
    print()
    print("  Saved:", path)


# Run main() only when this file is executed directly (not when imported)
if __name__ == "__main__":
    main()
