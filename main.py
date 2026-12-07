"""CSS 330 project: international connectivity in the 2014 OpenFlights network."""

from pathlib import Path
from random import Random
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


PROJECT = Path(__file__).resolve().parent
OUTPUT = PROJECT / "output"
ROUTE_COLUMNS = [
    "airline_code", "airline_id", "origin_code", "origin_openflights_id",
    "destination_code", "destination_openflights_id", "codeshare", "stops", "equipment",
]
AIRPORT_FIELDS = ["airport_id", "name", "country", "lat", "lon"]
REMOVAL_COUNTS = [0, 1, 5, 10, 20]
RANDOM_TRIALS = 100


def load_data():
    # Preserve "NA": it is Namibia's country code. Only these markers mean missing.
    options = {"keep_default_na": False, "na_values": ["", r"\N"]}
    routes_file = PROJECT / "routes.dat"
    airports_file = PROJECT / "airports.csv"
    archive = PROJECT / "air_routes_raw.zip"
    if routes_file.is_file() and airports_file.is_file():
        routes = pd.read_csv(routes_file, header=None, names=ROUTE_COLUMNS, **options)
        airports = pd.read_csv(airports_file, **options)
    elif archive.is_file():
        with ZipFile(archive) as raw_files:
            with raw_files.open("routes.dat") as file:
                routes = pd.read_csv(file, header=None, names=ROUTE_COLUMNS, **options)
            with raw_files.open("airports.csv") as file:
                airports = pd.read_csv(file, **options)
    else:
        raise SystemExit("Put air_routes_raw.zip or both raw files next to main.py.")
    return routes, airports


def normalize_code(series):
    return series.astype("string").str.strip().str.upper()


def clean_and_merge(routes, airports):
    audit = {
        "raw_route_records": len(routes),
        "raw_airport_records": len(airports),
        "raw_routes_with_any_missing_field": routes.isna().any(axis=1).sum(),
        "raw_airports_missing_iata": airports["iata_code"].isna().sum(),
        "raw_airports_missing_icao": airports["icao_code"].isna().sum(),
        "exact_duplicate_source_route_records_removed": routes.duplicated().sum(),
    }

    routes = routes.drop_duplicates().copy()
    for field in ["origin_code", "destination_code", "airline_code"]:
        routes[field] = normalize_code(routes[field])
    routes["stops"] = pd.to_numeric(routes["stops"], errors="coerce")
    non_stop = routes["stops"].eq(0)
    audit["nonzero_or_missing_stops_removed"] = (~non_stop).sum()
    routes = routes.loc[non_stop].copy()

    airports = airports.rename(columns={
        "id": "airport_id", "iso_country": "country",
        "latitude_deg": "lat", "longitude_deg": "lon",
    }).copy()
    airports["country"] = normalize_code(airports["country"])
    for coordinate in ["lat", "lon"]:
        airports[coordinate] = pd.to_numeric(airports[coordinate], errors="coerce")
    coordinates_valid = airports["lat"].between(-90, 90) & airports["lon"].between(-180, 180)
    audit["airport_rows_with_invalid_coordinates"] = (~coordinates_valid).sum()

    # Match code systems by format. An ambiguous code is excluded from the lookup.
    code_tables = []
    for field, pattern in [("iata_code", r"[A-Z]{3}"), ("icao_code", r"[A-Z0-9]{4}")]:
        airport_codes = normalize_code(airports[field])
        valid_code = airport_codes.str.fullmatch(pattern, na=False)
        codes = airports.loc[valid_code, AIRPORT_FIELDS].copy()
        codes["code"] = airport_codes.loc[valid_code]
        codes = codes.drop_duplicates(["code", "airport_id"])
        ambiguous = codes["code"].duplicated(keep=False)
        audit[f"ambiguous_{field}s_excluded"] = codes.loc[ambiguous, "code"].nunique()
        code_tables.append(codes.loc[~ambiguous])

    lookup = pd.concat(code_tables, ignore_index=True)
    merged = routes
    for side in ["origin", "destination"]:
        source_code = f"{side}_code"
        match_code = f"{side}_match_code"
        # In 2014 IST meant Ataturk. Match its ICAO code in the newer directory.
        historical_ist = merged[source_code].eq("IST").fillna(False)
        audit[f"{side}_ist_records_matched_to_ataturk"] = historical_ist.sum()
        merged[match_code] = merged[source_code].mask(historical_ist, "LTBA")
        side_lookup = lookup.add_prefix(f"{side}_").rename(columns={source_code: match_code})
        merged = merged.merge(side_lookup, on=match_code, how="left", validate="many_to_one")

    has_both = merged[["origin_airport_id", "destination_airport_id"]].notna().all(axis=1)
    audit["route_records_without_both_airports_removed"] = (~has_both).sum()
    merged = merged.loc[has_both].copy()
    valid = (
        merged["origin_lat"].between(-90, 90)
        & merged["destination_lat"].between(-90, 90)
        & merged["origin_lon"].between(-180, 180)
        & merged["destination_lon"].between(-180, 180)
        & merged["origin_country"].str.fullmatch(r"[A-Z]{2}", na=False)
        & merged["destination_country"].str.fullmatch(r"[A-Z]{2}", na=False)
    )
    audit["route_records_with_missing_country_or_invalid_coordinates_removed"] = (~valid).sum()
    merged = merged.loc[valid].copy()
    same_airport = merged["origin_airport_id"].eq(merged["destination_airport_id"])
    audit["self_routes_removed"] = same_airport.sum()
    merged = merged.loc[~same_airport].copy()
    for side in ["origin", "destination"]:
        merged[f"{side}_airport_id"] = merged[f"{side}_airport_id"].astype("int64")
    audit["matched_nonstop_route_records_before_grouping"] = len(merged)
    return merged, audit


def build_route_table(merged):
    # One row per directed airport pair. Reverse directions remain separate.
    keys = ["origin_airport_id", "destination_airport_id"]
    geography = [
        f"{side}_{field}"
        for side in ["origin", "destination"]
        for field in ["name", "country", "lat", "lon"]
    ]
    routes = merged.groupby(keys, as_index=False).agg(
        **{field: (field, "first") for field in geography},
        origin_code=("origin_code", "min"),
        destination_code=("destination_code", "min"),
        airline_codes=("airline_code", "nunique"),
        source_records=("airline_code", "size"),
    )
    routes["route_id"] = (
        routes["origin_airport_id"].astype(str) + "-" + routes["destination_airport_id"].astype(str)
    )
    routes["route_type"] = np.where(
        routes["origin_country"].eq(routes["destination_country"]), "Domestic", "International"
    )

    # Haversine formula estimates straight-line distance along Earth's surface.
    lat1, lon1, lat2, lon2 = [
        np.radians(routes[column].to_numpy())
        for column in ["origin_lat", "origin_lon", "destination_lat", "destination_lon"]
    ]
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    routes["distance_km"] = 6371 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    return routes


def summarize(routes):
    international = routes.loc[routes["route_type"].eq("International")]
    hubs = routes.groupby("origin_airport_id", as_index=False).agg(
        airport=("origin_name", "first"),
        country=("origin_country", "first"),
        destinations=("destination_airport_id", "nunique"),
    )
    foreign_countries = international.groupby("origin_airport_id")["destination_country"].nunique()
    hubs["foreign_countries"] = hubs["origin_airport_id"].map(foreign_countries).fillna(0).astype(int)
    hubs = hubs.sort_values(
        ["foreign_countries", "destinations", "origin_airport_id"], ascending=[False, False, True]
    )
    routes.groupby("route_type")["distance_km"].describe().to_csv(OUTPUT / "distance_summary.csv")
    pd.pivot_table(
        routes, index="origin_country", columns="route_type",
        values="route_id", aggfunc="count", fill_value=0,
    ).to_csv(OUTPUT / "country_route_pivot.csv")
    # For correlation, use routes with at least one known airline code.
    correlation_data = routes.loc[routes["airline_codes"].gt(0), ["distance_km", "airline_codes"]]
    correlation = correlation_data.corr(method="pearson")
    correlation.to_csv(OUTPUT / "correlation.csv")
    return hubs, correlation.iloc[0, 1], len(correlation_data)


def largest_component(graph, removed):
    """Count airports in the largest connected group after removing selected nodes."""
    seen = set(removed)
    largest = 0
    for airport in graph:
        if airport in seen:
            continue
        stack = [airport]
        seen.add(airport)
        size = 0
        while stack:
            current = stack.pop()
            size += 1
            for neighbor in graph[current]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)
        largest = max(largest, size)
    return largest


def simulate_removals(routes):
    # For connectivity, an edge in either direction links the two airports.
    graph = {}
    for origin, destination in routes[["origin_airport_id", "destination_airport_id"]].itertuples(index=False, name=None):
        graph.setdefault(origin, set()).add(destination)
        graph.setdefault(destination, set()).add(origin)

    airports = sorted(graph)
    ranked = sorted(airports, key=lambda airport: (-len(graph[airport]), airport))
    random = Random(330)
    rows = []
    for count in REMOVAL_COUNTS:
        if count >= len(airports):
            break
        targeted = largest_component(graph, set(ranked[:count]))
        baseline = [
            largest_component(graph, set(random.sample(airports, count)))
            for _ in range(RANDOM_TRIALS)
        ] if count else [targeted]
        rows.append({
            "removed_airports": count,
            "targeted_pct": 100 * targeted / len(airports),
            "random_mean_pct": 100 * np.mean(baseline) / len(airports),
            "random_p05_pct": 100 * np.percentile(baseline, 5) / len(airports),
            "random_p95_pct": 100 * np.percentile(baseline, 95) / len(airports),
        })
    return pd.DataFrame(rows), ranked


def save_charts(routes, hubs, simulation):
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=hubs.head(10), x="foreign_countries", y="airport", color="#287972", ax=ax)
    ax.set(title="Airports by number of countries reached in 2014",
           xlabel="Foreign destination countries", ylabel="")
    fig.tight_layout()
    fig.savefig(OUTPUT / "top_hubs.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(data=routes, x="distance_km", hue="route_type", bins=35,
                 stat="percent", common_norm=False, element="step", fill=False, ax=ax)
    ax.set(title="Domestic and international route distances", xlabel="Distance (km)",
           ylabel="Share of routes within each type (%)")
    fig.tight_layout()
    fig.savefig(OUTPUT / "distance_distribution.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    removed = simulation["removed_airports"].to_numpy()
    ax.plot(removed, simulation["targeted_pct"], "o-", color="#9C3528", label="Highest-degree airports")
    ax.plot(removed, simulation["random_mean_pct"], "o-", color="#216481", label="Random removal mean")
    ax.fill_between(removed, simulation["random_p05_pct"], simulation["random_p95_pct"],
                    color="#216481", alpha=0.18, label="Random 5th–95th percentiles")
    lowest_pct = simulation[["targeted_pct", "random_p05_pct"]].min().min()
    ax.set(title="Connectivity after simulated airport removals",
           xlabel="Airports removed", ylabel="Largest group (% of original airports)",
           ylim=(max(0, np.floor(lowest_pct) - 1), 100.3))
    ax.set_xticks(removed)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(OUTPUT / "network_simulation.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    airline_data = routes.loc[routes["airline_codes"].gt(0)]
    ax.scatter(airline_data["distance_km"], airline_data["airline_codes"],
               alpha=0.18, s=9, color="#216481")
    ax.set(title="Distance and distinct airline codes per route",
           xlabel="Distance (km)", ylabel="Distinct airline codes")
    fig.tight_layout()
    fig.savefig(OUTPUT / "distance_vs_airlines.png", dpi=160)
    plt.close(fig)


def main():
    routes_raw, airports_raw = load_data()
    merged, audit = clean_and_merge(routes_raw, airports_raw)
    if merged.empty:
        raise SystemExit("No valid routes remained. Check that both original datasets are present.")

    OUTPUT.mkdir(exist_ok=True)
    routes = build_route_table(merged)
    audit["unique_directed_routes"] = len(routes)
    audit["extra_carrier_records_collapsed_into_airport_pairs"] = len(merged) - len(routes)
    pd.Series(audit, name="count").rename_axis("step").to_csv(OUTPUT / "cleaning_log.csv")
    routes.to_csv(OUTPUT / "routes_clean.csv", index=False, float_format="%.6f")

    hubs, correlation, correlation_n = summarize(routes)
    hubs.to_csv(OUTPUT / "airport_summary.csv", index=False)
    simulation, ranked = simulate_removals(routes)
    simulation.to_csv(OUTPUT / "network_simulation.csv", index=False, float_format="%.4f")

    origin_names = routes.set_index("origin_airport_id")["origin_name"].to_dict()
    destination_names = routes.set_index("destination_airport_id")["destination_name"].to_dict()
    airport_names = destination_names | origin_names
    save_charts(routes, hubs, simulation)

    international = routes.loc[routes["route_type"].eq("International")]
    countries = set(routes["origin_country"]) | set(routes["destination_country"])
    main_hub = hubs.iloc[0]
    scenario = simulation.iloc[-1]
    notes = [
        f"Raw records - routes: {len(routes_raw):,}; airports: {len(airports_raw):,}",
        f"Matched non-stop source records: {len(merged):,}",
        f"Unique directed routes: {len(routes):,}",
        f"Airports in the network: {len(ranked):,}; country/territory codes: {len(countries):,}",
        f"International routes: {len(international):,} ({len(international) / len(routes):.1%})",
        f"Domestic median distance: {routes.loc[routes['route_type'].eq('Domestic'), 'distance_km'].median():,.0f} km",
        f"International median distance: {international['distance_km'].median():,.0f} km",
        f"Top airport: {main_hub['airport']} ({main_hub['foreign_countries']} foreign countries)",
        f"Pearson r, distance vs distinct airline codes: {correlation:.3f} (n={correlation_n:,})",
        f"Original network's largest group: {simulation.iloc[0]['targeted_pct']:.2f}%",
        f"Example highest-degree airport: {airport_names[ranked[0]]}",
        f"After removing {int(scenario['removed_airports'])} airports:",
        f"  Highest-degree removal: {scenario['targeted_pct']:.2f}% of original airports in largest group",
        f"  Random removal mean: {scenario['random_mean_pct']:.2f}% of original airports in largest group",
    ]
    results = "\n".join(notes)
    (OUTPUT / "project_results.txt").write_text(results + "\n", encoding="utf-8")
    print(results)
    print(f"\nResults saved in {OUTPUT}")


if __name__ == "__main__":
    main()
