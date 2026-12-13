"""GeoPackage 1.2, Parquet, WGS84 GeoJSON, 3D Stem GeoJSON/PLY, CSV, LZW GeoTIFF, and HTML QA/QC writers."""

from __future__ import annotations

import base64
import csv
import html
import io
import json
import math
import sqlite3
import struct
from pathlib import Path
from typing import Any

import numpy as np


def compute_bayesian_field_priority(
    height_m: float,
    ci95_width_m: float,
    slope_deg: float = 0.0,
    *,
    is_multiepoch: bool = False,
) -> dict[str, float]:
    """Compute Gaussian tail P(H>=95m), P(H>=90m), and Bayesian Expected Information Gain (EIG) score."""
    mu = float(height_m)
    sigma_eff = max(0.25, float(ci95_width_m) / 3.919928)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    p_ge95 = 0.5 * math.erfc((95.0 - mu) / (sigma_eff * (1.0 / inv_sqrt2)))
    p_ge90 = 0.5 * math.erfc((90.0 - mu) / (sigma_eff * (1.0 / inv_sqrt2)))
    # Shannon binary entropy around P(H>=90m) * variance reduction under field RTK/hypsometer survey (sigma_field~0.25m)
    p_clip = min(0.999, max(0.001, p_ge90))
    entropy = -(p_clip * math.log2(p_clip) + (1.0 - p_clip) * math.log2(1.0 - p_clip))
    var_gain = max(0.0, 0.5 * math.log((sigma_eff * sigma_eff + 0.0625) / 0.0625))
    epoch_mult = 0.72 if is_multiepoch else 1.35
    slope_mult = 1.0 + max(0.0, float(slope_deg) - 15.0) / 45.0
    eig = var_gain * (0.25 + 0.75 * p_ge90 + 0.35 * entropy) * epoch_mult * slope_mult
    return {
        'p_record_ge95m': round(float(p_ge95), 4),
        'p_record_ge90m': round(float(p_ge90), 4),
        'bayesian_eig_score': round(float(eig), 4),
    }


CSV_COLUMNS = [
    'tree_id',
    'tile_id',
    'height_m',
    'height_raw_m',
    'h_high_side_m',
    'h_low_side_m',
    'tip_bias_m',
    'nadir_height_m',
    'nadir_height_corr_m',
    'apex_x_m',
    'apex_y_m',
    'apex_z_m',
    'root_x_m',
    'root_y_m',
    'root_gz_m',
    'ci95_lo_m',
    'ci95_hi_m',
    'ci95_width_m',
    'sigma_phys_m',
    'sigma_dtm_m',
    'sigma_tip_m',
    'slope_deg',
    'crop_slope_deg',
    'lean_m',
    'lean_deg',
    'traced_stem_arc_length_m',
    'traced_max_bow_m',
    'plumb_refutation_log_bf',
    'stem_observability_score',
    'p_record_ge95m',
    'p_record_ge90m',
    'bayesian_eig_score',
    'n_stem_hits',
    'n_passes',
    'n_epochs',
    'verdict',
    'changed_by_graph',
    'ptv3_used',
    'panoptic_used',
    'mondrian_stratum',
    'h_mid_m',
    'h_high_m',
    'h_low_m',
    'stem_length_3d_m',
    'n_nontree_excluded_pts',
    'apex_lon',
    'apex_lat',
    'root_lon',
    'root_lat',
    'species_class',
    'species_prob_conifer',
    'species_prob_broadleaf',
    'dbh_cm',
    'dbh_ci95_lo_cm',
    'dbh_ci95_hi_cm',
    'dbh_sigma_cm',
    'dbh_source',
    'dbh_ransac_valid',
    'crown_eq_diam_m',
    'crown_max_span_m',
    'crown_area_m2',
    'crown_volume_m3',
    'crown_base_height_m',
    'agb_kg',
    'agb_ci95_lo_kg',
    'agb_ci95_hi_kg',
    'carbon_kg',
    'carbon_ci95_lo_kg',
    'carbon_ci95_hi_kg',
    'spire_guard_rescued',
]


def _tree_attr_dict(rec: dict[str, Any]) -> dict[str, Any]:
    ci = rec.get('posterior_height_ci95_m', [0.0, 0.0])
    dbh_ci = rec.get('dbh_ci95_cm', [0.0, 0.0])
    if not isinstance(dbh_ci, (list, tuple)) or len(dbh_ci) < 2:
        dbh_ci = [0.0, 0.0]
    agb_ci = rec.get('agb_ci95_kg', [0.0, 0.0])
    if not isinstance(agb_ci, (list, tuple)) or len(agb_ci) < 2:
        agb_ci = [0.0, 0.0]
    car_ci = rec.get('carbon_ci95_kg', [0.0, 0.0])
    if not isinstance(car_ci, (list, tuple)) or len(car_ci) < 2:
        car_ci = [0.0, 0.0]
    axy = rec.get('apex_xy', [0.0, 0.0])
    rxy = rec.get('root_xy', axy)
    gdiag = rec.get('graph_diag', {})
    changed = int(bool(rec.get('changed_by_graph', gdiag.get('changed_by_graph', False))))
    h_val = float(rec.get('height_m', 0.0))
    ciw_val = float(rec.get('posterior_height_ci95_width_m', ci[1] - ci[0]))
    slp_val = float(rec.get('slope_deg', 0.0))
    n_epochs = int(rec.get('n_epochs', 1))
    bfp = compute_bayesian_field_priority(h_val, ciw_val, slp_val, is_multiepoch=(n_epochs >= 2))
    return {
        'tree_id': str(rec.get('tree_id', '')),
        'tile_id': str(rec.get('tile_id', 'r000_c000')),
        'height_m': round(h_val, 4),
        'height_raw_m': round(float(rec.get('height_raw_m', h_val)), 4),
        'h_high_side_m': round(float(rec.get('h_high_side_m', h_val)), 4),
        'h_low_side_m': round(float(rec.get('h_low_side_m', h_val)), 4),
        'tip_bias_m': round(float(rec.get('tip_bias_m', 0.0)), 4),
        'nadir_height_m': round(float(rec.get('nadir_height_m', 0.0)), 4),
        'nadir_height_corr_m': round(float(rec.get('nadir_height_corr_m', 0.0)), 4),
        'apex_x_m': round(float(axy[0]), 4),
        'apex_y_m': round(float(axy[1]), 4),
        'apex_z_m': round(float(rec.get('apex_z', 0.0)), 4),
        'root_x_m': round(float(rxy[0]), 4),
        'root_y_m': round(float(rxy[1]), 4),
        'root_gz_m': round(float(rec.get('root_gz_m', 0.0)), 4),
        'ci95_lo_m': round(float(ci[0]), 4),
        'ci95_hi_m': round(float(ci[1]), 4),
        'ci95_width_m': round(ciw_val, 4),
        'sigma_phys_m': round(float(rec.get('sigma_phys_m', 0.0)), 4),
        'sigma_dtm_m': round(float(rec.get('sigma_dtm_m', 0.0)), 4),
        'sigma_tip_m': round(float(rec.get('sigma_tip_m', 0.0)), 4),
        'slope_deg': round(slp_val, 3),
        'crop_slope_deg': round(float(rec.get('crop_slope_deg', slp_val)), 3),
        'lean_m': round(float(rec.get('lean_m', 0.0)), 4),
        'lean_deg': round(float(rec.get('lean_deg') or 0.0), 3),
        'traced_stem_arc_length_m': round(float(rec.get('traced_stem_arc_length_m', 0.0)), 4),
        'traced_max_bow_m': round(float(rec.get('traced_max_bow_m', 0.0)), 4),
        'plumb_refutation_log_bf': round(float(rec.get('plumb_refutation_log_bf', 0.0)), 3),
        'stem_observability_score': round(float(rec.get('stem_observability_score', 0.0)), 4),
        'p_record_ge95m': bfp['p_record_ge95m'],
        'p_record_ge90m': bfp['p_record_ge90m'],
        'bayesian_eig_score': bfp['bayesian_eig_score'],
        'n_stem_hits': int(rec.get('n_stem_hits', 0)),
        'n_passes': int(rec.get('n_passes', 1)),
        'n_epochs': n_epochs,
        'verdict': str(rec.get('tomography_verdict', 'unknown')),
        'changed_by_graph': changed,
        'ptv3_used': int(bool(rec.get('ptv3_used', False))),
        'panoptic_used': int(bool(rec.get('panoptic_used', False))),
        'mondrian_stratum': str(rec.get('mondrian_stratum', '')),
        'h_mid_m': round(float(rec.get('h_mid_m', h_val)), 4),
        'h_high_m': round(float(rec.get('h_high_m', rec.get('h_high_side_m', h_val))), 4),
        'h_low_m': round(float(rec.get('h_low_m', rec.get('h_low_side_m', h_val))), 4),
        'stem_length_3d_m': round(float(rec.get('stem_length_3d_m', rec.get('traced_stem_arc_length_m', h_val))), 4),
        'n_nontree_excluded_pts': int(rec.get('n_nontree_excluded_pts', 0)),
        'apex_lon': rec.get('apex_lon', ''),
        'apex_lat': rec.get('apex_lat', ''),
        'root_lon': rec.get('root_lon', ''),
        'root_lat': rec.get('root_lat', ''),
        'species_class': str(rec.get('species_class', 'unknown')),
        'species_prob_conifer': round(float(rec.get('species_prob_conifer', 0.5)), 4),
        'species_prob_broadleaf': round(float(rec.get('species_prob_broadleaf', 0.5)), 4),
        'dbh_cm': round(float(rec.get('dbh_cm', 0.0)), 2),
        'dbh_ci95_lo_cm': round(float(dbh_ci[0]), 2),
        'dbh_ci95_hi_cm': round(float(dbh_ci[1]), 2),
        'dbh_sigma_cm': round(float(rec.get('dbh_sigma_cm', 0.0)), 2),
        'dbh_source': str(rec.get('dbh_source', '')),
        'dbh_ransac_valid': int(bool(rec.get('dbh_ransac_valid', False))),
        'crown_eq_diam_m': round(float(rec.get('crown_eq_diam_m', 0.0)), 2),
        'crown_max_span_m': round(float(rec.get('crown_max_span_m', 0.0)), 2),
        'crown_area_m2': round(float(rec.get('crown_area_m2', 0.0)), 2),
        'crown_volume_m3': round(float(rec.get('crown_volume_m3', 0.0)), 1),
        'crown_base_height_m': round(float(rec.get('crown_base_height_m', 0.0)), 2),
        'agb_kg': round(float(rec.get('agb_kg', 0.0)), 1),
        'agb_ci95_lo_kg': round(float(agb_ci[0]), 1),
        'agb_ci95_hi_kg': round(float(agb_ci[1]), 1),
        'carbon_kg': round(float(rec.get('carbon_kg', 0.0)), 1),
        'carbon_ci95_lo_kg': round(float(car_ci[0]), 1),
        'carbon_ci95_hi_kg': round(float(car_ci[1]), 1),
        'spire_guard_rescued': int(bool(rec.get('spire_guard_rescued', False))),
    }


def _make_gpkg_geom_blob(geom: Any, srs_id: int) -> bytes:
    """Encode a Shapely geometry into OGC GeoPackage 1.2 binary header + little-endian WKB."""
    import shapely

    minx, miny, maxx, maxy = geom.bounds
    flags = (1 << 1) | 1
    header = b'GP\x00' + struct.pack('<Bi4d', flags, int(srs_id), float(minx), float(maxx), float(miny), float(maxy))
    wkb = shapely.to_wkb(geom, byte_order=1, include_srid=False)
    return header + wkb


def _crown_polygon_from_tree(rec: dict[str, Any]) -> Any:
    from shapely.geometry import MultiPoint, Point

    axy = rec.get('apex_xy', [0.0, 0.0])
    crown_xy = rec.get('crown_hull_xy')
    if crown_xy is not None and len(crown_xy) >= 3:
        hull = MultiPoint([(float(x), float(y)) for x, y in crown_xy]).convex_hull
        if hull.geom_type == 'Polygon' and hull.area > 0.25:
            return hull
    h = max(6.0, float(rec.get('height_m', 15.0)))
    r_crown = min(9.5, max(1.8, 0.11 * h))
    return Point(float(axy[0]), float(axy[1])).buffer(r_crown, resolution=12)


def _stem_linestring_from_tree(rec: dict[str, Any]) -> Any:
    from shapely.geometry import LineString

    curve = rec.get('traced_curve_xyz')
    if curve is not None:
        arr = np.asarray(curve, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[0] >= 2 and arr.shape[1] >= 3 and np.isfinite(arr[:, :3]).all():
            return LineString([(float(p[0]), float(p[1]), float(p[2])) for p in arr])
    axy = rec.get('apex_xy', [0.0, 0.0])
    rxy = rec.get('root_xy', axy)
    az = float(rec.get('apex_z', 0.0))
    rz = float(rec.get('root_gz_m', 0.0))
    return LineString([(float(axy[0]), float(axy[1]), az), (float(rxy[0]), float(rxy[1]), rz)])


def write_geopackage(
    out_path: str | Path,
    trees: list[dict[str, Any]],
    *,
    crs_wkt: str | None = None,
    epsg: int | None = None,
) -> Path:
    """Write an OGC GeoPackage 1.2 (`trees_apices`, `trees_bases`, `trees_stems`, `trees_crowns`)."""
    from shapely.geometry import Point

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        p.unlink()

    if epsg is not None and int(epsg) > 0:
        srs_id = int(epsg)
        org = 'EPSG'
        org_id = int(epsg)
        srs_name = f'EPSG:{srs_id}'
        srs_def = crs_wkt or ''
    else:
        srs_id = -1
        org = 'NONE'
        org_id = -1
        srs_name = 'Undefined cartesian SRS'
        srs_def = crs_wkt or 'undefined'

    conn = sqlite3.connect(str(p))
    try:
        cur = conn.cursor()
        cur.execute('PRAGMA application_id = 0x47504B47')
        cur.execute('PRAGMA user_version = 10200')

        cur.execute(
            """
            CREATE TABLE gpkg_spatial_ref_sys (
                srs_name TEXT NOT NULL,
                srs_id INTEGER NOT NULL PRIMARY KEY,
                organization TEXT NOT NULL,
                organization_coordsys_id INTEGER NOT NULL,
                definition TEXT NOT NULL,
                description TEXT
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE gpkg_contents (
                table_name TEXT NOT NULL PRIMARY KEY,
                data_type TEXT NOT NULL,
                identifier TEXT UNIQUE,
                description TEXT DEFAULT '',
                last_change DATETIME NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                min_x DOUBLE, min_y DOUBLE, max_x DOUBLE, max_y DOUBLE,
                srs_id INTEGER,
                CONSTRAINT fk_gc_srs FOREIGN KEY (srs_id) REFERENCES gpkg_spatial_ref_sys(srs_id)
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE gpkg_geometry_columns (
                table_name TEXT NOT NULL,
                column_name TEXT NOT NULL,
                geometry_type_name TEXT NOT NULL,
                srs_id INTEGER NOT NULL,
                z TINYINT NOT NULL,
                m TINYINT NOT NULL,
                CONSTRAINT pk_geom_cols PRIMARY KEY (table_name, column_name)
            )
            """
        )

        srs_rows = [
            ('Undefined cartesian SRS', -1, 'NONE', -1, 'undefined', 'undefined cartesian coordinate reference system'),
            ('Undefined geographic SRS', 0, 'NONE', 0, 'undefined', 'undefined geographic coordinate reference system'),
            ('WGS 84 geodetic', 4326, 'EPSG', 4326, 'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]]', 'longitude/latitude in WGS84'),
        ]
        if srs_id not in (-1, 0, 4326):
            srs_rows.append((srs_name, srs_id, org, org_id, srs_def, srs_name))
        cur.executemany(
            'INSERT OR REPLACE INTO gpkg_spatial_ref_sys VALUES (?, ?, ?, ?, ?, ?)',
            srs_rows,
        )

        attr_defs = (
            'tree_id TEXT, tile_id TEXT, height_m REAL, height_raw_m REAL, h_high_side_m REAL, h_low_side_m REAL, tip_bias_m REAL, '
            'apex_x_m REAL, apex_y_m REAL, apex_z_m REAL, root_x_m REAL, root_y_m REAL, root_gz_m REAL, '
            'ci95_lo_m REAL, ci95_hi_m REAL, ci95_width_m REAL, sigma_phys_m REAL, sigma_dtm_m REAL, '
            'slope_deg REAL, lean_m REAL, lean_deg REAL, p_record_ge95m REAL, bayesian_eig_score REAL, '
            'n_stem_hits INTEGER, n_passes INTEGER, verdict TEXT, changed_by_graph INTEGER, ptv3_used INTEGER, '
            'species_class TEXT, dbh_cm REAL, crown_eq_diam_m REAL, crown_area_m2 REAL, agb_kg REAL, carbon_kg REAL'
        )
        insert_cols = (
            'geom, tree_id, tile_id, height_m, height_raw_m, h_high_side_m, h_low_side_m, tip_bias_m, '
            'apex_x_m, apex_y_m, apex_z_m, root_x_m, root_y_m, root_gz_m, '
            'ci95_lo_m, ci95_hi_m, ci95_width_m, sigma_phys_m, sigma_dtm_m, '
            'slope_deg, lean_m, lean_deg, p_record_ge95m, bayesian_eig_score, '
            'n_stem_hits, n_passes, verdict, changed_by_graph, ptv3_used, '
            'species_class, dbh_cm, crown_eq_diam_m, crown_area_m2, agb_kg, carbon_kg'
        )
        placeholders = ','.join(['?'] * 35)
        layers = [
            ('trees_apices', 'POINT', 1),
            ('trees_bases', 'POINT', 1),
            ('trees_stems', 'LINESTRING', 1),
            ('trees_crowns', 'POLYGON', 0),
        ]

        for tbl, gtype, zflag in layers:
            cur.execute(f'CREATE TABLE {tbl} (fid INTEGER PRIMARY KEY AUTOINCREMENT, geom BLOB, {attr_defs})')
            minx = miny = maxx = maxy = None
            rows_to_insert = []
            for rec in trees:
                a = _tree_attr_dict(rec)
                if tbl == 'trees_apices':
                    geom = Point(a['apex_x_m'], a['apex_y_m'], a['apex_z_m'])
                elif tbl == 'trees_bases':
                    geom = Point(a['root_x_m'], a['root_y_m'], a['root_gz_m'])
                elif tbl == 'trees_stems':
                    geom = _stem_linestring_from_tree(rec)
                else:
                    geom = _crown_polygon_from_tree(rec)

                gx0, gy0, gx1, gy1 = geom.bounds
                minx = gx0 if minx is None else min(minx, gx0)
                miny = gy0 if miny is None else min(miny, gy0)
                maxx = gx1 if maxx is None else max(maxx, gx1)
                maxy = gy1 if maxy is None else max(maxy, gy1)

                blob = sqlite3.Binary(_make_gpkg_geom_blob(geom, srs_id))
                rows_to_insert.append((
                    blob, a['tree_id'], a['tile_id'], a['height_m'], a['height_raw_m'], a['h_high_side_m'], a['h_low_side_m'], a['tip_bias_m'],
                    a['apex_x_m'], a['apex_y_m'], a['apex_z_m'], a['root_x_m'], a['root_y_m'], a['root_gz_m'],
                    a['ci95_lo_m'], a['ci95_hi_m'], a['ci95_width_m'], a['sigma_phys_m'], a['sigma_dtm_m'],
                    a['slope_deg'], a['lean_m'], a['lean_deg'], a['p_record_ge95m'], a['bayesian_eig_score'],
                    a['n_stem_hits'], a['n_passes'], a['verdict'], a['changed_by_graph'], a['ptv3_used'],
                    a['species_class'], a['dbh_cm'], a['crown_eq_diam_m'], a['crown_area_m2'], a['agb_kg'], a['carbon_kg'],
                ))

            if rows_to_insert:
                cur.executemany(f'INSERT INTO {tbl} ({insert_cols}) VALUES ({placeholders})', rows_to_insert)

            cur.execute(
                'INSERT INTO gpkg_contents (table_name, data_type, identifier, description, min_x, min_y, max_x, max_y, srs_id) '
                'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
                (tbl, 'features', tbl, f'stemtrace {tbl}', minx, miny, maxx, maxy, srs_id),
            )
            cur.execute(
                'INSERT INTO gpkg_geometry_columns (table_name, column_name, geometry_type_name, srs_id, z, m) '
                'VALUES (?, ?, ?, ?, ?, ?)',
                (tbl, 'geom', gtype, srs_id, zflag, 0),
            )
        conn.commit()
    finally:
        conn.close()
    return p


def _build_wgs84_transformer(crs_wkt: str | None, epsg: int | None):
    if crs_wkt is None and epsg is None:
        return None
    from pyproj import CRS, Transformer

    src = CRS.from_epsg(int(epsg)) if (epsg is not None and int(epsg) > 0) else CRS.from_wkt(str(crs_wkt))
    wgs84 = CRS.from_epsg(4326)
    if src == wgs84:
        return None
    return Transformer.from_crs(src, wgs84, always_xy=True)


def _enrich_geo_rows(
    trees: list[dict[str, Any]],
    *,
    crs_wkt: str | None = None,
    epsg: int | None = None,
) -> list[dict[str, Any]]:
    tr = _build_wgs84_transformer(crs_wkt, epsg)
    has_geo = (crs_wkt is not None or epsg is not None)
    rows = []
    for rec in trees:
        row = _tree_attr_dict(rec)
        if has_geo:
            if tr is not None:
                alon, alat = tr.transform(row['apex_x_m'], row['apex_y_m'])
                rlon, rlat = tr.transform(row['root_x_m'], row['root_y_m'])
            else:
                alon, alat = row['apex_x_m'], row['apex_y_m']
                rlon, rlat = row['root_x_m'], row['root_y_m']
            row['apex_lon'] = round(float(alon), 7)
            row['apex_lat'] = round(float(alat), 7)
            row['root_lon'] = round(float(rlon), 7)
            row['root_lat'] = round(float(rlat), 7)
        rows.append(row)
    return rows


def write_geojson(
    out_path: str | Path,
    trees: list[dict[str, Any]],
    *,
    crs_wkt: str | None = None,
    epsg: int | None = None,
) -> Path:
    """Write RFC 7946 GeoJSON with WGS84 + native coordinates, collar H, conformal CI95, and Bayesian priority."""
    from shapely.geometry import Point, mapping
    from shapely.ops import transform as shp_transform

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tr = _build_wgs84_transformer(crs_wkt, epsg)

    def _proj(geom: Any) -> Any:
        return geom if tr is None else shp_transform(lambda x, y, z=None: tr.transform(x, y) if z is None else (*tr.transform(x, y), z), geom)

    features: list[dict[str, Any]] = []
    rows = _enrich_geo_rows(trees, crs_wkt=crs_wkt, epsg=epsg)
    for rec, a in zip(trees, rows):
        base_props = {
            k: a[k] for k in (
                'tree_id', 'tile_id', 'height_m', 'height_raw_m', 'h_high_side_m', 'h_low_side_m', 'tip_bias_m',
                'apex_x_m', 'apex_y_m', 'apex_z_m', 'root_x_m', 'root_y_m', 'root_gz_m',
                'apex_lon', 'apex_lat', 'root_lon', 'root_lat',
                'ci95_lo_m', 'ci95_hi_m', 'ci95_width_m', 'sigma_phys_m', 'sigma_dtm_m',
                'slope_deg', 'lean_m', 'lean_deg', 'traced_stem_arc_length_m', 'traced_max_bow_m',
                'stem_observability_score', 'p_record_ge95m', 'bayesian_eig_score', 'verdict', 'changed_by_graph',
                'species_class', 'species_prob_conifer', 'species_prob_broadleaf',
                'dbh_cm', 'dbh_ci95_lo_cm', 'dbh_ci95_hi_cm', 'dbh_source',
                'crown_eq_diam_m', 'crown_area_m2', 'crown_volume_m3', 'crown_base_height_m',
                'agb_kg', 'carbon_kg', 'spire_guard_rescued',
            )
        }
        geoms = [
            ('crown', _crown_polygon_from_tree(rec)),
            ('stem', _stem_linestring_from_tree(rec)),
            ('apex', Point(a['apex_x_m'], a['apex_y_m'], a['apex_z_m'])),
            ('base', Point(a['root_x_m'], a['root_y_m'], a['root_gz_m'])),
        ]
        for layer_name, g in geoms:
            gp = _proj(g)
            features.append({
                'type': 'Feature',
                'id': f"{a['tree_id']}_{layer_name}",
                'geometry': mapping(gp),
                'properties': {**base_props, 'layer': layer_name},
            })

    payload = {
        'type': 'FeatureCollection',
        'name': 'stemtrace_trees_wgs84',
        'crs_source': f'EPSG:{epsg}' if epsg else (crs_wkt[:80] if crs_wkt else 'local_cartesian'),
        'features': features,
    }
    p.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    return p


def write_stems_3d_geojson(
    out_path: str | Path,
    trees: list[dict[str, Any]],
    *,
    crs_wkt: str | None = None,
    epsg: int | None = None,
) -> Path:
    """Write 3D trunk centerline LineStrings (`stems_3d.geojson`) cleanly viewable in QGIS / GIS viewers."""
    from shapely.geometry import mapping
    from shapely.ops import transform as shp_transform

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tr = _build_wgs84_transformer(crs_wkt, epsg)
    rows = _enrich_geo_rows(trees, crs_wkt=crs_wkt, epsg=epsg)

    def _proj(geom: Any) -> Any:
        return geom if tr is None else shp_transform(lambda x, y, z=None: tr.transform(x, y) if z is None else (*tr.transform(x, y), z), geom)

    features = []
    for rec, a in zip(trees, rows):
        g = _proj(_stem_linestring_from_tree(rec))
        features.append({
            'type': 'Feature',
            'id': a['tree_id'],
            'geometry': mapping(g),
            'properties': a,
        })
    p.write_text(json.dumps({'type': 'FeatureCollection', 'name': 'stems_3d', 'features': features}, indent=2), encoding='utf-8')
    return p


def write_stems_3d_ply(
    out_path: str | Path,
    trees: list[dict[str, Any]],
) -> Path:
    """Write 3D trunk centerlines with RGB color and polyline edge connectivity (`stems_3d.ply`)."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    verts: list[tuple[float, float, float, int, int, int]] = []
    edges: list[tuple[int, int]] = []
    for rec in trees:
        line = _stem_linestring_from_tree(rec)
        coords = list(line.coords)
        base_idx = len(verts)
        for j, pt in enumerate(coords):
            x, y, z = float(pt[0]), float(pt[1]), float(pt[2]) if len(pt) >= 3 else 0.0
            if j == 0:
                rgb = (34, 197, 94)      # root base: emerald
            elif j == len(coords) - 1:
                rgb = (56, 189, 248)     # crown apex: sky blue
            else:
                rgb = (250, 204, 21)     # bole spline: gold
            verts.append((x, y, z, *rgb))
            if j > 0:
                edges.append((base_idx + j - 1, base_idx + j))

    lines = [
        'ply',
        'format ascii 1.0',
        f'element vertex {len(verts)}',
        'property double x',
        'property double y',
        'property double z',
        'property uchar red',
        'property uchar green',
        'property uchar blue',
        f'element edge {len(edges)}',
        'property int vertex1',
        'property int vertex2',
        'end_header',
    ]
    for x, y, z, r, g, b in verts:
        lines.append(f'{x:.4f} {y:.4f} {z:.4f} {r} {g} {b}')
    for v1, v2 in edges:
        lines.append(f'{v1} {v2}')
    p.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return p


def write_parquet(
    out_path: str | Path,
    trees: list[dict[str, Any]],
    *,
    crs_wkt: str | None = None,
    epsg: int | None = None,
) -> Path:
    """Write column-typed Apache Parquet inventory (`trees.parquet`) via pyarrow."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    rows = _enrich_geo_rows(trees, crs_wkt=crs_wkt, epsg=epsg)

    float_cols = {
        'height_m', 'height_raw_m', 'h_high_side_m', 'h_low_side_m', 'tip_bias_m',
        'nadir_height_m', 'nadir_height_corr_m', 'apex_x_m', 'apex_y_m', 'apex_z_m',
        'root_x_m', 'root_y_m', 'root_gz_m', 'ci95_lo_m', 'ci95_hi_m', 'ci95_width_m',
        'sigma_phys_m', 'sigma_dtm_m', 'sigma_tip_m', 'slope_deg', 'crop_slope_deg',
        'lean_m', 'lean_deg', 'traced_stem_arc_length_m', 'traced_max_bow_m',
        'plumb_refutation_log_bf', 'stem_observability_score', 'p_record_ge95m',
        'p_record_ge90m', 'bayesian_eig_score', 'apex_lon', 'apex_lat', 'root_lon', 'root_lat',
        'species_prob_conifer', 'species_prob_broadleaf', 'dbh_cm', 'dbh_ci95_lo_cm',
        'dbh_ci95_hi_cm', 'dbh_sigma_cm', 'crown_eq_diam_m', 'crown_max_span_m',
        'crown_area_m2', 'crown_volume_m3', 'crown_base_height_m', 'agb_kg',
        'agb_ci95_lo_kg', 'agb_ci95_hi_kg', 'carbon_kg', 'carbon_ci95_lo_kg',
        'carbon_ci95_hi_kg',
    }
    int_cols = {'n_stem_hits', 'n_passes', 'n_epochs', 'changed_by_graph', 'ptv3_used', 'dbh_ransac_valid', 'spire_guard_rescued'}

    arrays = []
    fields = []
    for col in CSV_COLUMNS:
        if col in float_cols:
            vals = [float(r[col]) if r[col] != '' else None for r in rows]
            arrays.append(pa.array(vals, type=pa.float64()))
            fields.append(pa.field(col, pa.float64()))
        elif col in int_cols:
            vals = [int(r[col]) for r in rows]
            arrays.append(pa.array(vals, type=pa.int64()))
            fields.append(pa.field(col, pa.int64()))
        else:
            vals = [str(r[col]) for r in rows]
            arrays.append(pa.array(vals, type=pa.string()))
            fields.append(pa.field(col, pa.string()))

    tbl = pa.Table.from_arrays(arrays, schema=pa.schema(fields))
    pq.write_table(tbl, str(p), compression='snappy')
    return p


def write_csv(
    out_path: str | Path,
    trees: list[dict[str, Any]],
    *,
    crs_wkt: str | None = None,
    epsg: int | None = None,
) -> Path:
    """Write flat tree inventory CSV with uncertainty intervals, Bayesian EIG, and optional WGS84 coords."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    rows = _enrich_geo_rows(trees, crs_wkt=crs_wkt, epsg=epsg)

    with p.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return p


def write_geotiffs(
    out_dir: str | Path,
    *,
    chm_grid: np.ndarray,
    dtm_grid: np.ndarray,
    dtm_sigma_grid: np.ndarray,
    xmin: float,
    ymax: float,
    dxy: float,
    crs_wkt: str | None = None,
    epsg: int | None = None,
) -> dict[str, Path]:
    """Write North-up float32 LZW-compressed GeoTIFFs (`chm.tif`, `dtm.tif`, `dtm_sigma.tif`)."""
    import rasterio
    from rasterio.crs import CRS
    from rasterio.transform import Affine

    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    if epsg is not None and int(epsg) > 0:
        rcrs = CRS.from_epsg(int(epsg))
    elif crs_wkt:
        rcrs = CRS.from_wkt(str(crs_wkt))
    else:
        rcrs = None

    transform = Affine.translation(float(xmin), float(ymax)) * Affine.scale(float(dxy), -float(dxy))
    nodata = -9999.0
    outputs: dict[str, Path] = {}
    for fname, arr in (('chm.tif', chm_grid), ('dtm.tif', dtm_grid), ('dtm_sigma.tif', dtm_sigma_grid)):
        fp = d / fname
        data = np.asarray(arr, dtype=np.float32)
        clean = np.where(np.isfinite(data), data, np.float32(nodata))
        h, w = clean.shape
        with rasterio.open(
            fp,
            'w',
            driver='GTiff',
            height=h,
            width=w,
            count=1,
            dtype='float32',
            crs=rcrs,
            transform=transform,
            compress='lzw',
            nodata=nodata,
        ) as dst:
            dst.write(clean, 1)
        outputs[fname] = fp
    return outputs


def _render_qa_preview_png_b64(
    chm_grid: np.ndarray | None,
    trees: list[dict[str, Any]],
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
    rejected_structures: list[dict[str, Any]] | None = None,
) -> str:
    """Render a compact dark-mode QA overview plot into base64 PNG for single-file HTML."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=130, facecolor='#0b1120')
    for ax in axes:
        ax.set_facecolor('#111827')
        for sp in ax.spines.values():
            sp.set_color('#334155')
        ax.tick_params(colors='#cbd5e1', labelsize=8)

    ax0, ax1 = axes
    if chm_grid is not None and chm_grid.size > 0:
        chm_show = np.where(np.isfinite(chm_grid) & (chm_grid > -100.0), np.clip(chm_grid, 0.0, None), np.nan)
        ax0.imshow(chm_show, extent=[xmin, xmax, ymin, ymax], origin='upper', cmap='viridis', alpha=0.88)
    for rec in trees:
        axy = rec.get('apex_xy', [0.0, 0.0])
        rxy = rec.get('root_xy', axy)
        ax0.plot([axy[0], rxy[0]], [axy[1], rxy[1]], color='#f97316', lw=1.6, alpha=0.9)
        ax0.scatter([axy[0]], [axy[1]], s=24, c='#38bdf8', edgecolors='#0f172a', linewidths=0.6, zorder=4)
        ax0.scatter([rxy[0]], [rxy[1]], s=20, marker='x', c='#f97316', zorder=4)
    annotation_structures = []
    for structure in rejected_structures or []:
        top_xyz = structure.get('top_xyz', structure.get('centroid_xyz'))
        if top_xyz is None or len(top_xyz) < 2:
            continue
        ax0.scatter(
            [float(top_xyz[0])], [float(top_xyz[1])], s=52, marker='s',
            facecolors='none', edgecolors='#fbbf24', linewidths=1.6, zorder=5,
        )
        annotation_structures.append((structure, top_xyz))
    tallest_labels = sorted(
        annotation_structures,
        key=lambda item: -float(item[0].get('height_m') or 0.0),
    )[:8]
    for structure, top_xyz in tallest_labels:
        class_name = str(structure.get('class_name', 'Structure'))
        x, y = float(top_xyz[0]), float(top_xyz[1])
        on_right = x > (xmin + xmax) / 2
        ax0.annotate(
            f'Rejected {class_name}', (x, y),
            xytext=(-6, 6) if on_right else (6, 6), textcoords='offset points',
            ha='right' if on_right else 'left', clip_on=True,
            color='#fde68a', fontsize=8, weight='bold',
            bbox=dict(boxstyle='round,pad=0.2', fc='#0b1120', ec='#334155', lw=0.6, alpha=0.88),
            zorder=6,
        )
    from matplotlib.lines import Line2D

    ax0.legend(
        handles=[
            Line2D([0], [0], marker='o', color='none', markerfacecolor='#38bdf8', markeredgecolor='#0f172a', markersize=6, label='Tree apex'),
            Line2D([0], [0], marker='x', color='#f97316', linestyle='None', markersize=6, label='Modeled root'),
            Line2D([0], [0], color='#f97316', lw=1.6, label='Apex-to-root lean'),
            Line2D([0], [0], marker='s', color='#fbbf24', markerfacecolor='none', linestyle='None', markersize=7, label='Rejected structure'),
        ],
        loc='best', fontsize=7, facecolor='#111827', edgecolor='#334155', labelcolor='#e2e8f0',
    )
    ax0.set_title('Canopy, Traced Trees & Rejected Structures', color='#f8fafc', fontsize=10, pad=8)
    ax0.set_xlabel('Easting / X (m)', color='#94a3b8', fontsize=8)
    ax0.set_ylabel('Northing / Y (m)', color='#94a3b8', fontsize=8)
    ax0.set_aspect('equal', adjustable='box')

    heights = np.array([float(t.get('height_m', 0.0)) for t in trees], dtype=np.float64)
    ciws = np.array([float(t.get('posterior_height_ci95_width_m', 0.0)) for t in trees], dtype=np.float64)
    slopes = np.array([float(t.get('slope_deg', 0.0)) for t in trees], dtype=np.float64)
    if len(heights):
        sc = ax1.scatter(slopes, heights, c=ciws, cmap='plasma', s=42, edgecolors='#e2e8f0', linewidths=0.4)
        cbar = fig.colorbar(sc, ax=ax1, fraction=0.046, pad=0.04)
        cbar.set_label('95% CI Width (m)', color='#cbd5e1', fontsize=8)
        cbar.ax.tick_params(colors='#cbd5e1', labelsize=7)
    ax1.set_title('Tree Height vs. Local Slope (color = CI95 Width)', color='#f8fafc', fontsize=10, pad=8)
    ax1.set_xlabel('Root Slope (deg)', color='#94a3b8', fontsize=8)
    ax1.set_ylabel('Traced Height (m)', color='#94a3b8', fontsize=8)
    ax1.grid(True, color='#1e293b', linestyle='--', alpha=0.7)

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format='png', facecolor='#0b1120', bbox_inches='tight')
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode('ascii')


def write_qa_html(
    out_path: str | Path,
    trees: list[dict[str, Any]],
    *,
    source_name: str,
    runtime_s: float,
    n_tiles: int,
    chm_grid: np.ndarray | None = None,
    bounds_xy: tuple[float, float, float, float] = (0.0, 0.0, 40.0, 40.0),
    cqr_used: bool = False,
    rejected_structures: list[dict[str, Any]] | None = None,
) -> Path:
    """Write a self-contained interactive HTML QA report with tree filters and rejected structures."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    xmin, ymin, xmax, ymax = bounds_xy
    structures = rejected_structures or []
    img_b64 = _render_qa_preview_png_b64(chm_grid, trees, xmin, ymin, xmax, ymax, structures)

    n_trees = len(trees)
    has_v3 = any(
        float(t.get('dbh_cm') or 0.0) > 0.0 or str(t.get('species_class') or '') in ('conifer', 'broadleaf')
        for t in trees
    )
    heights = np.array([float(t.get('height_m', 0.0)) for t in trees], dtype=np.float64) if n_trees else np.zeros(1)
    ciws = np.array([float(t.get('posterior_height_ci95_width_m', 0.0)) for t in trees], dtype=np.float64) if n_trees else np.zeros(1)
    slopes = np.array([float(t.get('slope_deg', 0.0)) for t in trees], dtype=np.float64) if n_trees else np.zeros(1)
    n_leaners = sum(1 for t in trees if abs(float(t.get('lean_deg') or 0.0)) >= 5.0)
    n_graph = sum(1 for t in trees if bool(t.get('changed_by_graph', t.get('graph_diag', {}).get('changed_by_graph', False))))
    sorted_structures = sorted(structures, key=lambda s: -float(s.get('height_m') or 0.0))
    tallest = max(trees, key=lambda r: float(r.get('height_m', 0.0))) if trees else None
    max_rejected_h = max((float(s.get('height_m') or 0.0) for s in sorted_structures), default=0.0)

    if tallest is not None:
        top = _tree_attr_dict(tallest)
        v3_hero_line = (
            f"\n      <p>Species: {html.escape(top['species_class'])} &middot; DBH {top['dbh_cm']:.1f} cm &middot; Crown {top['crown_eq_diam_m']:.1f} m &middot; AGB {top['agb_kg']:.0f} kg</p>"
            if has_v3 else ''
        )
        tallest_html = f"""
    <div class="hero-copy">
      <div class="eyebrow">Tallest verified tree</div>
      <div class="hero-height">{top['height_m']:.2f}<span> m</span></div>
      <p><strong>{html.escape(top['tree_id'])}</strong> &middot; 95% interval [{top['ci95_lo_m']:.2f}, {top['ci95_hi_m']:.2f}] m</p>
      <p>Slope {top['slope_deg']:.1f}&deg; &middot; Lean {top['lean_deg']:.1f}&deg; &middot; {html.escape(top['verdict'].replace('_', ' '))}</p>{v3_hero_line}
    </div>"""
    else:
        tallest_html = '<div class="hero-copy"><div class="eyebrow">Tallest verified tree</div><p>No tree passed the current filters.</p></div>'

    rows_html = []
    for rec in sorted(trees, key=lambda r: -float(r.get('height_m', 0.0)))[:250]:
        a = _tree_attr_dict(rec)
        search_raw = f"{a['tree_id']} {a['verdict']} {a['verdict'].replace('_', ' ')}"
        if has_v3:
            search_raw = f"{search_raw} {a['species_class']}"
        search_text = html.escape(search_raw.lower(), quote=True)
        v3_attrs = (
            f' data-species="{html.escape(a["species_class"], quote=True)}" '
            f'data-dbh="{a["dbh_cm"]:.2f}" data-crown="{a["crown_eq_diam_m"]:.2f}" '
            f'data-agb="{a["agb_kg"]:.1f}"'
            if has_v3 else ''
        )
        v3_cells = (
            f"<td>{html.escape(a['species_class'])}</td>"
            f"<td class=\"numeric\">{a['dbh_cm']:.1f}</td>"
            f"<td class=\"numeric\">{a['crown_eq_diam_m']:.1f}</td>"
            f"<td class=\"numeric\">{a['agb_kg']:.0f}</td>"
            if has_v3 else ''
        )
        rows_html.append(
            f'<tr data-tree-row data-tree-id="{html.escape(a["tree_id"], quote=True)}" '
            f'data-height="{a["height_m"]:.4f}" data-ci-width="{a["ci95_width_m"]:.4f}" '
            f'data-slope="{a["slope_deg"]:.3f}" data-lean="{a["lean_deg"]:.3f}" '
            f'data-priority="{a["bayesian_eig_score"]:.4f}" data-ground-sigma="{a["sigma_dtm_m"]:.4f}" '
            f'data-assessment="{html.escape(a["verdict"], quote=True)}"{v3_attrs} data-search="{search_text}">'
            f"<td><strong>{html.escape(a['tree_id'])}</strong></td>"
            f"<td class=\"numeric\">{a['height_m']:.2f}</td>"
            f"{v3_cells}"
            f"<td class=\"numeric\">[{a['ci95_lo_m']:.2f}, {a['ci95_hi_m']:.2f}]</td>"
            f"<td class=\"numeric\">{a['ci95_width_m']:.2f}</td>"
            f"<td class=\"numeric\">{a['slope_deg']:.1f}&deg;</td>"
            f"<td class=\"numeric\">{a['lean_m']:.2f} m ({a['lean_deg']:.1f}&deg;)</td>"
            f"<td class=\"numeric\">{a['bayesian_eig_score']:.3f}</td>"
            f"<td class=\"numeric\">{a['sigma_dtm_m']:.2f}</td>"
            f"<td><span class=\"assessment-pill\">{html.escape(a['verdict'].replace('_', ' '))}</span></td></tr>"
        )

    rejected_rows_html = []
    for st in sorted_structures[:250]:
        rejected_rows_html.append(
            f"<tr><td>{html.escape(str(st.get('structure_id', '')))}</td>"
            f"<td><strong>{html.escape(str(st.get('class_name', 'Unknown')))}</strong></td>"
            f"<td class=\"numeric\">{float(st.get('height_m') or 0.0):.2f}</td>"
            f"<td class=\"numeric\">{int(st.get('n_points', 0)):,}</td>"
            f"<td class=\"numeric\">{float(st.get('confidence', 0.0)):.2f}</td></tr>"
        )
    rejection_note = (
        f'The tallest rejected object is {max_rejected_h:.2f} m. It is excluded from the tree inventory.'
        if structures else 'No non-tree structures passed the rejection threshold in this scan.'
    )
    if len(structures) > 250:
        rejection_note += f' Showing the tallest 250 of {len(structures)} rejected structures.'
    rejected_hero = (
        f'<strong>{len(structures)}</strong><span>tallest rejected: {max_rejected_h:.2f} m</span>'
        if structures else '<strong>0 rejected structures</strong><span>No rejected-height value to display.</span>'
    )
    tree_heading = (
        f'Explore verified trees (Top {len(rows_html)} of {n_trees})'
        if n_trees > len(rows_html) else 'Explore verified trees'
    )
    loaded_note = f' (top {len(rows_html)} loaded)' if n_trees > len(rows_html) else ''
    initial_tree_count = f'{len(rows_html)} of {n_trees} shown{loaded_note}'

    v3_headers = (
        '\n          <th aria-sort="none"><button class="sort-button" type="button" data-sort="species">Species</button></th>'
        '\n          <th class="numeric" aria-sort="none"><button class="sort-button" type="button" data-sort="dbh">DBH (cm)</button></th>'
        '\n          <th class="numeric" aria-sort="none"><button class="sort-button" type="button" data-sort="crown">Crown (m)</button></th>'
        '\n          <th class="numeric" aria-sort="none"><button class="sort-button" type="button" data-sort="agb">AGB (kg)</button></th>'
        if has_v3 else ''
    )
    empty_colspan = 13 if has_v3 else 9
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>stemtrace QA Report — {html.escape(source_name)}</title>
<style>
  :root {{ color-scheme:dark; }}
  body {{ background:#0b1120; color:#e2e8f0; font-family:system-ui,-apple-system,sans-serif; margin:0 auto; padding:28px; line-height:1.5; max-width:1400px; }}
  h1, h2 {{ color:#f8fafc; margin-top:0; }}
  h1 {{ font-size:clamp(25px,4vw,38px); margin-bottom:8px; }}
  h2 {{ font-size:19px; }}
  .subtitle {{ color:#94a3b8; font-size:14px; margin-bottom:20px; }}
  .hero {{ display:flex; align-items:center; justify-content:space-between; gap:24px; background:linear-gradient(120deg,#10251f,#111827); border:1px solid #25634d; border-radius:14px; padding:24px; margin-bottom:18px; }}
  .eyebrow, .kpi-label {{ color:#94a3b8; font-size:12px; text-transform:uppercase; letter-spacing:0.06em; }}
  .hero-height {{ color:#6ee7b7; font-size:52px; line-height:1.1; font-weight:750; margin:6px 0 12px; }}
  .hero-height span {{ font-size:24px; }}
  .hero-copy p {{ margin:4px 0; }}
  .hero-rejected {{ min-width:170px; padding:18px; border-left:3px solid #fb7185; background:#0f172a; border-radius:8px; }}
  .hero-rejected strong {{ display:block; color:#fda4af; font-size:30px; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:12px; margin-bottom:22px; }}
  .kpi {{ background:#111827; border:1px solid #1e293b; border-radius:10px; padding:14px; }}
  .kpi-val {{ color:#38bdf8; font-size:22px; font-weight:700; margin-top:4px; font-variant-numeric:tabular-nums; }}
  .kpi-note {{ color:#94a3b8; font-size:11px; margin-top:2px; }}
  .card {{ background:#111827; border:1px solid #1e293b; border-radius:10px; padding:18px; margin-bottom:20px; }}
  .rejection-card {{ border-color:#563040; }}
  .rejection-card h2 {{ color:#fda4af; }}
  .note {{ color:#94a3b8; font-size:13px; }}
  img {{ max-width:100%; border-radius:8px; display:block; margin:auto; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ padding:9px 10px; border-bottom:1px solid #1e293b; text-align:left; white-space:nowrap; }}
  th.numeric, td.numeric {{ text-align:right; font-variant-numeric:tabular-nums; }}
  th {{ color:#94a3b8; font-weight:600; background:#0f172a; position:sticky; top:0; }}
  th .sort-button {{ border:0; background:transparent; color:inherit; font:inherit; padding:0; cursor:pointer; text-align:left; }}
  th.numeric .sort-button {{ width:100%; text-align:right; }}
  th .sort-button:hover, th .sort-button:focus-visible {{ color:#6ee7b7; outline:1px solid #6ee7b7; outline-offset:3px; }}
  th[aria-sort="ascending"], th[aria-sort="descending"] {{ color:#6ee7b7; background:#172554; }}
  th[aria-sort="ascending"] .sort-button::after {{ content: " ▲"; }}
  th[aria-sort="descending"] .sort-button::after {{ content: " ▼"; }}
  code {{ background:#1e293b; padding:2px 6px; border-radius:4px; color:#fbbf24; font-size:12px; }}
  .assessment-pill {{ display:inline-block; background:#16332b; border:1px solid #25634d; border-radius:999px; padding:2px 8px; color:#a7f3d0; font-size:12px; }}
  .scroll {{ max-height:460px; overflow:auto; }}
  .toolbar {{ display:flex; flex-wrap:wrap; align-items:center; gap:8px; margin:14px 0; }}
  .toolbar input {{ background:#0f172a; color:#f8fafc; border:1px solid #475569; border-radius:7px; padding:9px 12px; min-width:220px; }}
  .toolbar button {{ background:#1e293b; color:#e2e8f0; border:1px solid #475569; border-radius:7px; padding:9px 12px; cursor:pointer; }}
  .toolbar button:hover, .toolbar button.active {{ background:#164e63; border-color:#38bdf8; color:#fff; }}
  .toolbar button:focus-visible, .toolbar input:focus-visible {{ outline:2px solid #6ee7b7; outline-offset:2px; }}
  .result-count {{ color:#94a3b8; margin-left:auto; font-size:13px; }}
  [hidden] {{ display:none !important; }}
  footer {{ color:#64748b; font-size:12px; padding:4px 2px 16px; }}
  @media (max-width:650px) {{ body {{ padding:16px; }} .hero {{ align-items:flex-start; flex-direction:column; }} .hero-rejected {{ width:100%; box-sizing:border-box; }} .result-count {{ width:100%; margin-left:0; }} }}
</style>
</head>
<body>
  <h1>Tree inventory QA, with fake tallest trees removed</h1>
  <div class="subtitle">Source: <code>{html.escape(source_name)}</code> &middot; Tiles: {n_tiles} &middot; Runtime: {runtime_s:.2f} s &middot; Calibrated intervals: {'Yes' if cqr_used else 'No (physics fallback)'}</div>

  <section class="hero" aria-label="Tallest tree and structure rejection summary">
    {tallest_html}
    <div class="hero-rejected"><span class="eyebrow">Rejected structures</span>{rejected_hero}</div>
  </section>

  <div class="kpi-grid">
    <div class="kpi"><div class="kpi-label">Trees Traced</div><div class="kpi-val">{n_trees}</div></div>
    <div class="kpi"><div class="kpi-label">Median Height</div><div class="kpi-val">{np.median(heights):.2f} m</div></div>
    <div class="kpi"><div class="kpi-label">Median 95% CI Width</div><div class="kpi-val">{np.median(ciws):.2f} m</div></div>
    <div class="kpi"><div class="kpi-label">Median Slope</div><div class="kpi-val">{np.median(slopes):.1f}&deg;</div></div>
    <div class="kpi"><div class="kpi-label">Trees Leaning 5+ Degrees</div><div class="kpi-val">{n_leaners}</div></div>
    <div class="kpi"><div class="kpi-label">Graph Edits</div><div class="kpi-val">{n_graph}</div><div class="kpi-note">cross-tile conflicts resolved</div></div>
  </div>

  <div class="card">
    <h2>Map and slope-stratified uncertainty</h2>
    <img src="data:image/png;base64,{img_b64}" alt="Canopy map with traced lean vectors and tree height versus slope diagnostic"/>
    <p class="note">Blue points are apices; orange crosses and lines show modeled roots and lean. Yellow squares label rejected structures. Height is measured plumb above the modeled root, not along a leaning stem.</p>
  </div>

  <div class="card rejection-card">
    <h2>Rejected fake-tree structures</h2>
    <p>{html.escape(rejection_note)}</p>
    <div class="scroll">
      <table>
        <thead><tr><th>Structure ID</th><th>Class</th><th class="numeric">Height (m)</th><th class="numeric">Points</th><th class="numeric">Confidence</th></tr></thead>
        <tbody>{''.join(rejected_rows_html) if rejected_rows_html else '<tr><td colspan="5">No rejected structures.</td></tr>'}</tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <h2>{tree_heading}</h2>
    <p class="note">Search by tree ID or assessment, filter by terrain and lean, or select a column heading to sort. Controls run entirely in this file.</p>
    <div class="toolbar">
      <input id="tree-search" type="search" placeholder="Search trees or assessments" aria-label="Search trees"/>
      <button type="button" class="active" data-filter="all" aria-pressed="true">All trees</button>
      <button type="button" data-filter="steep" aria-pressed="false">Slope 30+ deg</button>
      <button type="button" data-filter="lean" aria-pressed="false">Lean 5+ deg</button>
      <span class="result-count" id="tree-count" aria-live="polite">{initial_tree_count}</span>
    </div>
    <div class="scroll">
      <table>
        <thead><tr>
          <th aria-sort="none"><button class="sort-button" type="button" data-sort="tree-id">Tree ID</button></th>
          <th class="numeric" aria-sort="descending"><button class="sort-button" type="button" data-sort="height">Height (m)</button></th>{v3_headers}
          <th class="numeric">95% interval (m)</th>
          <th class="numeric" aria-sort="none"><button class="sort-button" type="button" data-sort="ci-width">Interval width (m)</button></th>
          <th class="numeric" aria-sort="none"><button class="sort-button" type="button" data-sort="slope">Slope (degrees)</button></th>
          <th class="numeric" aria-sort="none"><button class="sort-button" type="button" data-sort="lean">Lean: distance and angle</button></th>
          <th class="numeric" aria-sort="none"><button class="sort-button" type="button" data-sort="priority">Field-check priority</button></th>
          <th class="numeric" aria-sort="none"><button class="sort-button" type="button" data-sort="ground-sigma">Ground uncertainty (m)</button></th>
          <th aria-sort="none"><button class="sort-button" type="button" data-sort="assessment">Trace assessment</button></th>
        </tr></thead>
        <tbody data-tree-body>{''.join(rows_html) if rows_html else f'<tr><td colspan="{empty_colspan}">No trees detected above height threshold.</td></tr>'}</tbody>
      </table>
    </div>
    <p id="no-tree-matches" class="note" hidden>No trees match the current search and filter.</p>
  </div>

  <footer>Self-contained stemtrace report. Uncertainty intervals describe model estimates and are not a substitute for field measurement.</footer>
  <script>
  (() => {{
    const rows = Array.from(document.querySelectorAll('[data-tree-row]'));
    const search = document.getElementById('tree-search');
    const count = document.getElementById('tree-count');
    const empty = document.getElementById('no-tree-matches');
    const buttons = Array.from(document.querySelectorAll('[data-filter]'));
    const sortButtons = Array.from(document.querySelectorAll('[data-sort]'));
    const tableBody = document.querySelector('[data-tree-body]');
    const totalTrees = {n_trees};
    const loadedNote = {json.dumps(loaded_note)};
    const collator = new Intl.Collator(undefined, {{numeric:true, sensitivity:'base'}});
    let activeFilter = 'all';
    let sortKey = 'height';
    let sortAscending = false;
    const dataValue = (row, key) => row.dataset[key.replace(/-([a-z])/g, (_match, letter) => letter.toUpperCase())];
    const applyFilters = () => {{
      const query = search.value.trim().toLowerCase();
      let visible = 0;
      for (const row of rows) {{
        const matchesText = !query || row.dataset.search.includes(query);
        const matchesSteep = activeFilter !== 'steep' || Math.abs(Number(row.dataset.slope)) >= 30;
        const matchesLean = activeFilter !== 'lean' || Math.abs(Number(row.dataset.lean)) >= 5;
        const show = matchesText && matchesSteep && matchesLean;
        row.hidden = !show;
        if (show) visible += 1;
      }}
      count.textContent = `${{visible}} of ${{totalTrees}} shown${{loadedNote}}`;
      empty.hidden = rows.length === 0 || visible !== 0;
    }};
    const applySort = (key) => {{
      const textColumn = key === 'tree-id' || key === 'assessment' || key === 'species';
      sortAscending = sortKey === key ? !sortAscending : textColumn;
      sortKey = key;
      rows.sort((left, right) => {{
        let leftValue = dataValue(left, key);
        let rightValue = dataValue(right, key);
        let comparison;
        if (textColumn) {{
          comparison = collator.compare(leftValue, rightValue);
        }} else {{
          leftValue = Number(leftValue);
          rightValue = Number(rightValue);
          if (key === 'lean') {{
            leftValue = Math.abs(leftValue);
            rightValue = Math.abs(rightValue);
          }}
          comparison = leftValue - rightValue;
        }}
        return sortAscending ? comparison : -comparison;
      }});
      for (const row of rows) tableBody.appendChild(row);
      for (const button of sortButtons) button.closest('th').setAttribute('aria-sort', 'none');
      const selected = sortButtons.find((button) => button.dataset.sort === key);
      if (selected) selected.closest('th').setAttribute('aria-sort', sortAscending ? 'ascending' : 'descending');
    }};
    search.addEventListener('input', applyFilters);
    for (const button of buttons) {{
      button.addEventListener('click', () => {{
        activeFilter = button.dataset.filter;
        for (const other of buttons) {{
          const selected = other === button;
          other.classList.toggle('active', selected);
          other.setAttribute('aria-pressed', String(selected));
        }}
        applyFilters();
      }});
    }}
    for (const button of sortButtons) button.addEventListener('click', () => applySort(button.dataset.sort));
  }})();
  </script>
</body>
</html>"""
    p.write_text(doc, encoding='utf-8')
    return p


def write_rejected_structures_geojson(
    out_path: str | Path,
    structures: list[dict[str, Any]],
    *,
    crs_wkt: str | None = None,
    epsg: int | None = None,
) -> Path:
    """Write rejected anthropogenic non-tree structures (`Building/Tower/Powerline/Pole/VehicleBridge`) as RFC 7946 GeoJSON."""
    from shapely.geometry import Point, mapping
    from shapely.ops import transform as shp_transform

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tr = _build_wgs84_transformer(crs_wkt, epsg)

    def _proj(geom: Any) -> Any:
        return geom if tr is None else shp_transform(lambda x, y, z=None: tr.transform(x, y) if z is None else (*tr.transform(x, y), z), geom)

    features = []
    for st in structures:
        top = st.get('top_xyz', st.get('centroid_xyz', [0.0, 0.0, 0.0]))
        g = _proj(Point(float(top[0]), float(top[1]), float(top[2])))
        features.append({
            'type': 'Feature',
            'id': str(st.get('structure_id', 'struct')),
            'geometry': mapping(g),
            'properties': {
                'structure_id': st.get('structure_id', ''),
                'class_id': int(st.get('class_id', -1)),
                'class_name': str(st.get('class_name', 'Unknown')),
                'n_points': int(st.get('n_points', 0)),
                'confidence': float(st.get('confidence', 0.0)),
                'height_m': float(st.get('height_m', 0.0)),
                'base_z_m': float(st.get('base_z_m', 0.0)),
                'top_xyz': top,
            },
        })
    payload = {
        'type': 'FeatureCollection',
        'name': 'stemtrace_rejected_structures_wgs84',
        'features': features,
    }
    p.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    return p
