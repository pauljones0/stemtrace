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
]


def _tree_attr_dict(rec: dict[str, Any]) -> dict[str, Any]:
    ci = rec.get('posterior_height_ci95_m', [0.0, 0.0])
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
        'lean_deg': round(float(rec.get('lean_deg', 0.0)), 3),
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
            'n_stem_hits INTEGER, n_passes INTEGER, verdict TEXT, changed_by_graph INTEGER, ptv3_used INTEGER'
        )
        insert_cols = (
            'geom, tree_id, tile_id, height_m, height_raw_m, h_high_side_m, h_low_side_m, tip_bias_m, '
            'apex_x_m, apex_y_m, apex_z_m, root_x_m, root_y_m, root_gz_m, '
            'ci95_lo_m, ci95_hi_m, ci95_width_m, sigma_phys_m, sigma_dtm_m, '
            'slope_deg, lean_m, lean_deg, p_record_ge95m, bayesian_eig_score, '
            'n_stem_hits, n_passes, verdict, changed_by_graph, ptv3_used'
        )
        placeholders = ','.join(['?'] * 29)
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
    }
    int_cols = {'n_stem_hits', 'n_passes', 'n_epochs', 'changed_by_graph', 'ptv3_used'}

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
    ax0.set_title('Canopy Height & Traced Apex->Root Lean Vectors', color='#f8fafc', fontsize=10, pad=8)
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
) -> Path:
    """Write a self-contained single-file dark-mode HTML QC/QA inspection report."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    xmin, ymin, xmax, ymax = bounds_xy
    img_b64 = _render_qa_preview_png_b64(chm_grid, trees, xmin, ymin, xmax, ymax)

    n_trees = len(trees)
    heights = np.array([float(t.get('height_m', 0.0)) for t in trees], dtype=np.float64) if n_trees else np.zeros(1)
    ciws = np.array([float(t.get('posterior_height_ci95_width_m', 0.0)) for t in trees], dtype=np.float64) if n_trees else np.zeros(1)
    slopes = np.array([float(t.get('slope_deg', 0.0)) for t in trees], dtype=np.float64) if n_trees else np.zeros(1)
    n_leaners = sum(1 for t in trees if t.get('tomography_verdict') == 'plumb_refuted_leaner')
    n_graph = sum(1 for t in trees if bool(t.get('changed_by_graph', t.get('graph_diag', {}).get('changed_by_graph', False))))

    rows_html = []
    for rec in sorted(trees, key=lambda r: -float(r.get('height_m', 0.0)))[:250]:
        a = _tree_attr_dict(rec)
        rows_html.append(
            f"<tr><td>{html.escape(a['tree_id'])}</td>"
            f"<td>{a['height_m']:.2f}</td>"
            f"<td>[{a['ci95_lo_m']:.2f}, {a['ci95_hi_m']:.2f}]</td>"
            f"<td>{a['ci95_width_m']:.2f}</td>"
            f"<td>{a['slope_deg']:.1f}&deg;</td>"
            f"<td>{a['lean_m']:.2f} m ({a['lean_deg']:.1f}&deg;)</td>"
            f"<td>{a['bayesian_eig_score']:.3f}</td>"
            f"<td>{a['sigma_dtm_m']:.2f}</td>"
            f"<td><code>{html.escape(a['verdict'])}</code></td></tr>"
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>stemtrace QC Report — {html.escape(source_name)}</title>
<style>
  body {{ background:#0b1120; color:#e2e8f0; font-family:system-ui,-apple-system,sans-serif; margin:0; padding:24px; line-height:1.45; }}
  h1, h2 {{ color:#f8fafc; margin-top:0; }}
  .subtitle {{ color:#94a3b8; font-size:14px; margin-bottom:20px; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:12px; margin-bottom:22px; }}
  .kpi {{ background:#111827; border:1px solid #1e293b; border-radius:10px; padding:14px; }}
  .kpi-label {{ color:#94a3b8; font-size:12px; text-transform:uppercase; letter-spacing:0.04em; }}
  .kpi-val {{ color:#38bdf8; font-size:22px; font-weight:700; margin-top:4px; }}
  .card {{ background:#111827; border:1px solid #1e293b; border-radius:10px; padding:16px; margin-bottom:20px; }}
  img {{ max-width:100%; border-radius:8px; display:block; margin:auto; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid #1e293b; text-align:left; }}
  th {{ color:#94a3b8; font-weight:600; background:#0f172a; position:sticky; top:0; }}
  code {{ background:#1e293b; padding:2px 6px; border-radius:4px; color:#fbbf24; font-size:12px; }}
  .scroll {{ max-height:460px; overflow-y:auto; }}
</style>
</head>
<body>
  <h1>stemtrace Steep-Terrain Tomographic Tree Inventory QA</h1>
  <div class="subtitle">Source: <code>{html.escape(source_name)}</code> &middot; Tiles: {n_tiles} &middot; Runtime: {runtime_s:.2f} s &middot; CQR calibrated: {'Yes' if cqr_used else 'No (physics fallback)'}</div>

  <div class="kpi-grid">
    <div class="kpi"><div class="kpi-label">Trees Traced</div><div class="kpi-val">{n_trees}</div></div>
    <div class="kpi"><div class="kpi-label">Median Height</div><div class="kpi-val">{np.median(heights):.2f} m</div></div>
    <div class="kpi"><div class="kpi-label">Max Height</div><div class="kpi-val">{np.max(heights):.2f} m</div></div>
    <div class="kpi"><div class="kpi-label">Median CI95 Width</div><div class="kpi-val">{np.median(ciws):.2f} m</div></div>
    <div class="kpi"><div class="kpi-label">Median Slope</div><div class="kpi-val">{np.median(slopes):.1f}&deg;</div></div>
    <div class="kpi"><div class="kpi-label">Steep Leaners / Graph Edits</div><div class="kpi-val">{n_leaners} / {n_graph}</div></div>
  </div>

  <div class="card">
    <h2>Map &amp; Slope-Stratified Uncertainty Diagnostic</h2>
    <img src="data:image/png;base64,{img_b64}" alt="stemtrace QC diagnostic"/>
  </div>

  <div class="card">
    <h2>Traced Trees (Sorted Descending by Height, Top 250)</h2>
    <div class="scroll">
      <table>
        <thead><tr><th>Tree ID</th><th>Height (m)</th><th>95% CI (m)</th><th>CI Width</th><th>Slope</th><th>Lean</th><th>EIG Priority</th><th>DTM &sigma;</th><th>Verdict</th></tr></thead>
        <tbody>{''.join(rows_html) if rows_html else '<tr><td colspan="9">No trees detected above height threshold.</td></tr>'}</tbody>
      </table>
    </div>
  </div>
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
