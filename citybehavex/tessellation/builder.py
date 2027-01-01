from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
import typer
from fastmob.network import haversine_m_batch

from citybehavex.tessellation.overture import fetch_with_overture_release_fallback
from citybehavex.tessellation.taxonomy import resolve_categories

_CATEGORY_CSV = Path(__file__).parents[1] / "category" / "unique_categories.csv"
_POI_RELEVANCE_RADIUS_M = 500.0
_POI_RELEVANCE_DEGREE_WINDOW = 0.0045
_POI_RELEVANCE_DISTANCE_BATCH_SIZE = 1_000_000


def normalize_purpose_label(value: object) -> str:
    """Collapse category-level purpose labels to the simulator's 3-purpose contract."""
    if isinstance(value, str):
        purpose = value.strip().upper()
        if purpose in {"HOME", "WORK"}:
            return purpose
    return "OTHER"


def load_category_mapping() -> dict[str, str]:
    mapping_df = pd.read_csv(_CATEGORY_CSV)
    mapping_df["purpose"] = mapping_df["purpose"].map(normalize_purpose_label)
    return dict(zip(mapping_df["primary_category"], mapping_df["purpose"]))


def build_tessellation(
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    resolution: int,
    enrich_overture: bool,
    overture_release: str,
    min_poi_count: int = 1,
) -> pd.DataFrame:
    bbox_wkt = (
        f"POLYGON(({min_lon} {min_lat}, {max_lon} {min_lat}, "
        f"{max_lon} {max_lat}, {min_lon} {max_lat}, {min_lon} {min_lat}))"
    )

    if enrich_overture:
        def query(release: str) -> pd.DataFrame:
            typer.echo(
                f"Fetching H3 cells (res={resolution}) and enriching with "
                f"Overture Maps {release} POI data ..."
            )
            return duckdb.sql(f"""
                INSTALL spatial;  LOAD spatial;
                INSTALL h3 FROM community;  LOAD h3;
                SET s3_region = 'us-west-2';

                WITH grouped_pois AS (
                    SELECT
                        h3_latlng_to_cell_string(
                            ST_Y(geometry), ST_X(geometry), {resolution}
                        ) AS h3_str,
                        COUNT(*) AS total_poi_count
                    FROM read_parquet(
                        's3://overturemaps-us-west-2/release/{release}/theme=places/type=place/*',
                        filename=true, hive_partitioning=1
                    )
                    WHERE bbox.xmin BETWEEN {min_lon} AND {max_lon}
                      AND bbox.ymin BETWEEN {min_lat} AND {max_lat}
                    GROUP BY h3_str
                    HAVING COUNT(*) >= {min_poi_count}
                )
                SELECT
                    h3_str                                          AS tile_id,
                    h3_cell_to_lat(h3_string_to_h3(h3_str))       AS lat,
                    h3_cell_to_lng(h3_string_to_h3(h3_str))       AS lng,
                    h3_cell_to_boundary_wkt(h3_string_to_h3(h3_str)) AS cell_polygon_wkt,
                    total_poi_count
                FROM grouped_pois
                ORDER BY total_poi_count DESC
            """).df()

        df = fetch_with_overture_release_fallback(overture_release, query)
    else:
        typer.echo(f"Generating H3 tessellation (res={resolution}) from bbox ...")
        df = duckdb.sql(f"""
            INSTALL h3 FROM community;  LOAD h3;

            WITH cells AS (
                SELECT UNNEST(
                    h3_polygon_wkt_to_cells('{bbox_wkt}', {resolution})
                ) AS h3_cell
            )
            SELECT
                h3_h3_to_string(h3_cell)         AS tile_id,
                h3_cell_to_lat(h3_cell)          AS lat,
                h3_cell_to_lng(h3_cell)          AS lng,
                h3_cell_to_boundary_wkt(h3_cell) AS cell_polygon_wkt,
                1                                AS total_poi_count
            FROM cells
            ORDER BY h3_cell
        """).df()

    if min_poi_count > 0:
        df = df[df["total_poi_count"] >= min_poi_count].reset_index(drop=True)
    return df


def build_poi_tessellation(
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    overture_release: str,
) -> pd.DataFrame:
    def query(release: str) -> pd.DataFrame:
        typer.echo(
            f"Fetching individual POIs from Overture Maps {release} "
            "and computing 500 m relevance ..."
        )
        source = (
            f"read_parquet('s3://overturemaps-us-west-2/release/{release}/theme=places/type=place/*', "
            "filename=true, hive_partitioning=1)"
        )
        duckdb.sql("INSTALL spatial;  LOAD spatial;  SET s3_region = 'us-west-2';")
        duckdb.sql("INSTALL httpfs; LOAD httpfs; SET http_timeout = 120; SET http_retries = 8;")
        columns = {row[0] for row in duckdb.sql(f"DESCRIBE SELECT * FROM {source}").fetchall()}
        category_sql = (
            "categories.primary AS category"
            if "categories" in columns
            else 'taxonomy."primary" AS "primary", taxonomy.hierarchy AS hierarchy, '
            "basic_category AS basic, taxonomy.alternates AS alternates"
        )
        return duckdb.sql(f"""
            SELECT
                id                        AS poi_id,
                ST_Y(geometry)            AS lat,
                ST_X(geometry)            AS lng,
                {category_sql}
            FROM {source}
            WHERE bbox.xmin BETWEEN {min_lon} AND {max_lon}
              AND bbox.ymin BETWEEN {min_lat} AND {max_lat}
        """).df()

    raw_pois = fetch_with_overture_release_fallback(overture_release, query)

    if raw_pois.empty:
        df = pd.DataFrame(columns=["tile_id", "lat", "lng", "category", "relevance"])
        df["purpose"] = pd.Series(dtype=object)
        return df

    category_map = load_category_mapping()
    if "primary" in raw_pois.columns:  # post-"categories" schema
        raw_pois["category"] = resolve_categories(raw_pois, set(category_map))
        raw_pois = raw_pois.drop(columns=["primary", "hierarchy", "basic", "alternates"])

    con = duckdb.connect()
    try:
        con.register("raw_pois", raw_pois)
        candidate_pairs = con.sql(f"""
            SELECT
                p1.poi_id AS source_id,
                p1.lat    AS source_lat,
                p1.lng    AS source_lng,
                p2.lat    AS candidate_lat,
                p2.lng    AS candidate_lng
            FROM raw_pois p1
            JOIN raw_pois p2
                ON  p1.poi_id != p2.poi_id
                AND ABS(p2.lat - p1.lat) <= {_POI_RELEVANCE_DEGREE_WINDOW}
                AND ABS(p2.lng - p1.lng) <= {_POI_RELEVANCE_DEGREE_WINDOW}
        """).df()
    finally:
        con.close()

    relevance = pd.Series(0, index=raw_pois["poi_id"], dtype="int64")
    for start in range(0, len(candidate_pairs), _POI_RELEVANCE_DISTANCE_BATCH_SIZE):
        batch = candidate_pairs.iloc[start : start + _POI_RELEVANCE_DISTANCE_BATCH_SIZE]
        within_radius = (
            haversine_m_batch(
                batch["source_lat"].to_numpy(),
                batch["source_lng"].to_numpy(),
                batch["candidate_lat"].to_numpy(),
                batch["candidate_lng"].to_numpy(),
            )
            <= _POI_RELEVANCE_RADIUS_M
        )
        counts = batch.loc[within_radius, "source_id"].value_counts()
        relevance.loc[counts.index] += counts.astype("int64")

    df = raw_pois.rename(columns={"poi_id": "tile_id"}).copy()
    df["relevance"] = df["tile_id"].map(relevance).fillna(0).astype("int64")
    df = df.sort_values("relevance", ascending=False).reset_index(drop=True)
    df["purpose"] = df["category"].map(category_map).fillna("OTHER")
    return df


def purpose_distribution(tessellation_df: pd.DataFrame) -> dict[str, float]:
    if "purpose" not in tessellation_df.columns or len(tessellation_df) == 0:
        return {}
    purposes = tessellation_df["purpose"].map(normalize_purpose_label)
    counts = purposes.value_counts(normalize=True)
    return {str(key): float(value) for key, value in counts.items()}
