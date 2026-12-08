"""Point cloud readers (.las, .laz, .copc.laz, .npz, tile dirs), candidate loaders, CHM apex detection, and tiling."""

from __future__ import annotations

from collections.abc import Iterator
import csv
import json
import math
from pathlib import Path
import sqlite3
from typing import Any

import numpy as np

from stemtrace.physics.tile_graph import detect_crop_candidate_apices_v11


def _extract_crs_from_las_header(header: Any) -> tuple[str | None, int | None]:
    """Extract CRS WKT2 and EPSG code from a laspy header without failing on custom VLRs."""
    try:
        from pyproj import CRS
    except ImportError:
        CRS = None

    crs_obj = None
    try:
        crs_obj = header.parse_crs()
    except Exception:
        crs_obj = None

    if crs_obj is None:
        return None, None

    crs_wkt = None
    epsg = None
    try:
        crs_wkt = crs_obj.to_wkt()
    except Exception:
        crs_wkt = str(crs_obj)
    try:
        epsg = crs_obj.to_epsg()
    except Exception:
        epsg = None
    if CRS is not None and crs_wkt and epsg is None:
        try:
            epsg = CRS.from_wkt(crs_wkt).to_epsg()
        except Exception:
            pass
    return crs_wkt, int(epsg) if epsg is not None else None


def _read_las_dim(las: Any, name: str, n: int, default: float = 0.0, dtype: Any = np.float64) -> np.ndarray:
    """Safely read a LAS/LAZ point dimension with fallback array when omitted."""
    if name in las.point_format.dimension_names:
        return np.asarray(las[name], dtype=dtype)
    return np.full(n, default, dtype=dtype)


def _normalize_crs_arg(crs_hint: str | int | None) -> tuple[str | None, int | None]:
    """Resolve user-supplied EPSG/WKT string into canonical `(crs_wkt, epsg)`."""
    if crs_hint is None or crs_hint == '':
        return None, None
    try:
        from pyproj import CRS
    except ImportError:
        s = str(crs_hint)
        if s.upper().startswith('EPSG:'):
            return s, int(s.split(':', 1)[1])
        return s, None
    try:
        c = CRS.from_user_input(crs_hint)
        epsg = c.to_epsg()
        return c.to_wkt(), (int(epsg) if epsg is not None else None)
    except Exception:
        return str(crs_hint), None


def _las_record_to_arrays(las_obj: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert a `laspy.LasData` or streamed `PackedPointRecord` chunk into `(pts8, intensity, withheld)`."""
    n = len(las_obj)
    if n == 0:
        return np.zeros((0, 8), dtype=np.float64), np.zeros(0, dtype=np.float64), np.zeros(0, dtype=bool)
    x = np.asarray(las_obj.x, dtype=np.float64)
    y = np.asarray(las_obj.y, dtype=np.float64)
    z_arr = np.asarray(las_obj.z, dtype=np.float64)
    dim_names = set(las_obj.point_format.dimension_names)
    cls = np.asarray(las_obj['classification'], dtype=np.float64) if 'classification' in dim_names else np.ones(n, dtype=np.float64)
    num_ret = np.asarray(las_obj['number_of_returns'], dtype=np.float64) if 'number_of_returns' in dim_names else np.ones(n, dtype=np.float64)
    ret_num = np.asarray(las_obj['return_number'], dtype=np.float64) if 'return_number' in dim_names else np.ones(n, dtype=np.float64)
    psid = np.asarray(las_obj['point_source_id'], dtype=np.float64) if 'point_source_id' in dim_names else np.ones(n, dtype=np.float64)
    gps = np.asarray(las_obj['gps_time'], dtype=np.float64) if 'gps_time' in dim_names else np.zeros(n, dtype=np.float64)
    pts = np.column_stack((x, y, z_arr, cls, num_ret, ret_num, psid, gps))
    intensity = np.asarray(las_obj['intensity'], dtype=np.float64) if 'intensity' in dim_names else np.zeros(n, dtype=np.float64)
    withheld = np.asarray(las_obj['withheld'], dtype=bool) if 'withheld' in dim_names else np.zeros(n, dtype=bool)
    return pts, intensity, withheld


def _read_single_point_cloud(p: Path, crs: str | int | None = None) -> dict[str, Any]:
    """Read a single `.las`, `.laz`, `.copc.laz`, or `.npz` point cloud."""
    lower_name = p.name.lower()
    if lower_name.endswith('.npz'):
        with np.load(p, allow_pickle=False) as z:
            raw_pts = np.asarray(z['points'], dtype=np.float64)
            n = len(raw_pts)
            if raw_pts.ndim != 2 or raw_pts.shape[1] < 3:
                raise ValueError(f'{p}: expected points shape (N, >=3), got {raw_pts.shape}')
            if raw_pts.shape[1] < 8:
                pad = np.zeros((n, 8), dtype=np.float64)
                pad[:, :raw_pts.shape[1]] = raw_pts
                if raw_pts.shape[1] <= 4:
                    pad[:, 4] = 1.0
                if raw_pts.shape[1] <= 5:
                    pad[:, 5] = 1.0
                if raw_pts.shape[1] <= 6:
                    pad[:, 6] = 1.0
                pts = pad
            else:
                pts = raw_pts[:, :8].copy()
            intensity = np.asarray(z['intensity'], dtype=np.float64) if 'intensity' in z.files else np.zeros(n, dtype=np.float64)
            withheld = np.asarray(z['withheld'], dtype=bool) if 'withheld' in z.files else np.zeros(n, dtype=bool)
            z_crs = z['crs_wkt'].item() if 'crs_wkt' in z.files else None
            z_epsg = int(z['epsg'].item()) if 'epsg' in z.files else None
        crs_wkt, epsg = _normalize_crs_arg(crs if crs is not None else (z_epsg or z_crs))
        fmt = 'npz'
    elif lower_name.endswith(('.las', '.laz')):
        import laspy

        las = laspy.read(str(p))
        pts, intensity, withheld = _las_record_to_arrays(las.points)
        hdr_wkt, hdr_epsg = _extract_crs_from_las_header(las.header)
        if crs is not None:
            crs_wkt, epsg = _normalize_crs_arg(crs)
        else:
            crs_wkt, epsg = hdr_wkt, hdr_epsg
        fmt = 'copc.laz' if lower_name.endswith('.copc.laz') else ('laz' if lower_name.endswith('.laz') else 'las')
    else:
        raise ValueError(f'Unsupported point cloud extension: {p.name} (expected .las, .laz, .copc.laz, or .npz)')

    if len(pts) == 0:
        raise ValueError(f'Point cloud {p} contains 0 points')
    return {
        'points': pts,
        'intensity': intensity,
        'withheld': withheld,
        'crs_wkt': crs_wkt,
        'epsg': epsg,
        'format': fmt,
    }


def read_point_cloud(path: str | Path, crs: str | int | None = None) -> dict[str, Any]:
    """Read `.las`, `.laz`, `.copc.laz`, `.npz`, or a directory of LiDAR tiles into standardized `(N, 8)` points."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f'Point cloud path not found: {p}')

    if p.is_dir():
        tile_files = sorted(
            f for f in p.iterdir()
            if f.is_file() and f.name.lower().endswith(('.las', '.laz', '.npz'))
        )
        if not tile_files:
            raise FileNotFoundError(f'No .las, .laz, or .npz point clouds found inside directory: {p}')
        parts = [_read_single_point_cloud(tf, crs=crs) for tf in tile_files]
        pts = np.vstack([pt['points'] for pt in parts])
        intensity = np.concatenate([pt['intensity'] for pt in parts])
        withheld = np.concatenate([pt['withheld'] for pt in parts])
        crs_wkt = next((pt['crs_wkt'] for pt in parts if pt['crs_wkt']), None)
        epsg = next((pt['epsg'] for pt in parts if pt['epsg'] is not None), None)
        fmt = f'dir({len(parts)} files)'
    else:
        single = _read_single_point_cloud(p, crs=crs)
        pts = single['points']
        intensity = single['intensity']
        withheld = single['withheld']
        crs_wkt = single['crs_wkt']
        epsg = single['epsg']
        fmt = single['format']

    finite = np.isfinite(pts[:, :3]).all(axis=1)
    if not finite.any():
        raise ValueError(f'Point cloud {p} has no finite XYZ coordinates')
    pts_f = pts[finite]
    bounds_xy = (
        float(np.min(pts_f[:, 0])),
        float(np.min(pts_f[:, 1])),
        float(np.max(pts_f[:, 0])),
        float(np.max(pts_f[:, 1])),
    )
    return {
        'points': pts,
        'intensity': intensity,
        'withheld': withheld,
        'crs_wkt': crs_wkt,
        'epsg': epsg,
        'bounds_xy': bounds_xy,
        'source_path': str(p),
        'format': fmt,
        'n_points': int(len(pts)),
    }


def _list_source_files(p: Path) -> list[Path]:
    if not p.exists():
        raise FileNotFoundError(f'Point cloud path not found: {p}')
    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.is_file() and f.name.lower().endswith(('.las', '.laz', '.npz')))
        if not files:
            raise FileNotFoundError(f'No .las, .laz, or .npz point clouds found inside directory: {p}')
        return files
    return [p]


def _single_file_header_meta(p: Path, crs: str | int | None = None) -> dict[str, Any]:
    low = p.name.lower()
    if low.endswith(('.las', '.laz')):
        import laspy

        with laspy.open(str(p)) as reader:
            hdr = reader.header
            n_pts = int(hdr.point_count)
            mins, maxs = hdr.mins, hdr.maxs
            bxy = (float(mins[0]), float(mins[1]), float(maxs[0]), float(maxs[1]))
            hdr_wkt, hdr_epsg = _extract_crs_from_las_header(hdr)
        crs_wkt, epsg = _normalize_crs_arg(crs) if crs is not None else (hdr_wkt, hdr_epsg)
        fmt = 'copc.laz' if low.endswith('.copc.laz') else ('laz' if low.endswith('.laz') else 'las')
        return {'bounds_xy': bxy, 'n_points': n_pts, 'crs_wkt': crs_wkt, 'epsg': epsg, 'format': fmt}
    single = _read_single_point_cloud(p, crs=crs)
    pts = single['points']
    bxy = (float(np.min(pts[:, 0])), float(np.min(pts[:, 1])), float(np.max(pts[:, 0])), float(np.max(pts[:, 1])))
    return {
        'bounds_xy': bxy, 'n_points': int(len(pts)),
        'crs_wkt': single['crs_wkt'], 'epsg': single['epsg'], 'format': single['format'],
    }


def read_point_cloud_header_bounds(path: str | Path, crs: str | int | None = None) -> dict[str, Any]:
    """Inspect point cloud XY bounds, point count & CRS without loading full LAS/LAZ coordinates into RAM."""
    p = Path(path)
    files = _list_source_files(p)
    metas = [_single_file_header_meta(f, crs=crs) for f in files]
    bxy = (
        min(m['bounds_xy'][0] for m in metas),
        min(m['bounds_xy'][1] for m in metas),
        max(m['bounds_xy'][2] for m in metas),
        max(m['bounds_xy'][3] for m in metas),
    )
    return {
        'source_path': str(p),
        'files': files,
        'file_bounds': [m['bounds_xy'] for m in metas],
        'bounds_xy': bxy,
        'n_points': sum(int(m['n_points']) for m in metas),
        'crs_wkt': next((m['crs_wkt'] for m in metas if m['crs_wkt']), None),
        'epsg': next((m['epsg'] for m in metas if m['epsg'] is not None), None),
        'format': metas[0]['format'] if len(metas) == 1 else f'dir({len(metas)} files)',
    }


def iter_point_cloud_chunks(
    path: str | Path,
    *,
    chunk_size: int = 500_000,
    crs: str | int | None = None,
    bbox_xy: tuple[float, float, float, float] | None = None,
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Stream `(points [M,8], intensity [M], withheld [M])` chunks out-of-core from `.las/.laz/.copc.laz/.npz`/dir."""
    p = Path(path)
    meta = read_point_cloud_header_bounds(p, crs=crs)
    step = max(1000, int(chunk_size))
    for fp, fb in zip(meta['files'], meta['file_bounds']):
        if bbox_xy is not None:
            bx0, by0, bx1, by1 = bbox_xy
            if fb[2] < bx0 or fb[0] > bx1 or fb[3] < by0 or fb[1] > by1:
                continue
        low = fp.name.lower()
        if low.endswith(('.las', '.laz')):
            import laspy

            with laspy.open(str(fp)) as reader:
                for chunk in reader.chunk_iterator(step):
                    pts, inten, wh = _las_record_to_arrays(chunk)
                    if len(pts) > 0:
                        yield pts, inten, wh
        else:
            single = _read_single_point_cloud(fp, crs=crs)
            pts, inten, wh = single['points'], single['intensity'], single['withheld']
            for i0 in range(0, len(pts), step):
                yield pts[i0:i0 + step], inten[i0:i0 + step], wh[i0:i0 + step]


def read_point_cloud_tile_bbox(
    path: str | Path,
    bbox_xy: tuple[float, float, float, float],
    *,
    crs: str | int | None = None,
    chunk_size: int = 500_000,
) -> dict[str, Any]:
    """Stream points within `bbox_xy = (xmin, ymin, xmax, ymax)` out-of-core without loading full cloud."""
    bx0, by0, bx1, by1 = (float(bbox_xy[0]), float(bbox_xy[1]), float(bbox_xy[2]), float(bbox_xy[3]))
    meta = read_point_cloud_header_bounds(path, crs=crs)
    pts_l, int_l, wh_l = [], [], []
    for pts, inten, wh in iter_point_cloud_chunks(path, chunk_size=chunk_size, crs=crs, bbox_xy=(bx0, by0, bx1, by1)):
        m = (pts[:, 0] >= bx0) & (pts[:, 0] <= bx1) & (pts[:, 1] >= by0) & (pts[:, 1] <= by1)
        if m.any():
            pts_l.append(pts[m])
            int_l.append(inten[m])
            wh_l.append(wh[m])
    if pts_l:
        pts_o = np.vstack(pts_l)
        int_o = np.concatenate(int_l)
        wh_o = np.concatenate(wh_l)
    else:
        pts_o = np.zeros((0, 8), dtype=np.float64)
        int_o = np.zeros(0, dtype=np.float64)
        wh_o = np.zeros(0, dtype=bool)
    return {
        'points': pts_o,
        'intensity': int_o,
        'withheld': wh_o,
        'crs_wkt': meta['crs_wkt'],
        'epsg': meta['epsg'],
        'format': meta['format'],
        'n_points': int(len(pts_o)),
    }


def detect_candidate_apices(
    pts_xyz: np.ndarray,
    pts_cls: np.ndarray,
    origin_xy: np.ndarray | tuple[float, float],
    r_uv: np.ndarray,
    dtm_res: dict[str, Any],
    *,
    core_bounds: tuple[float, float, float, float] | None = None,
    max_trees: int = 128,
    min_apex_sep_m: float = 2.6,
    min_height_m: float = 10.0,
) -> list[dict[str, float]]:
    """Detect distinct CHM canopy maxima above bare-earth DTM inside `core_bounds`."""
    return detect_crop_candidate_apices_v11(
        pts_xyz,
        pts_cls,
        origin_xy,
        r_uv,
        dtm_res,
        core_bounds=core_bounds,
        max_trees=max_trees,
        min_apex_sep_m=min_apex_sep_m,
        min_height_m=min_height_m,
    )


def _pick_col(fieldnames: list[str], aliases: tuple[str, ...]) -> str | None:
    lower_map = {f.strip().lower(): f for f in fieldnames}
    for a in aliases:
        if a in lower_map:
            return lower_map[a]
    return None


def load_apices_csv(
    csv_path: str | Path,
    target_crs: str | int | None = None,
) -> list[dict[str, Any]]:
    """Load candidate tree apex coordinates from CSV (`x,y` or `lon,lat`)."""
    p = Path(csv_path)
    if not p.exists():
        raise FileNotFoundError(f'Apices CSV not found: {p}')

    with p.open('r', encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f'Apices CSV {p} has no header row')
        fns = list(reader.fieldnames)
        col_id = _pick_col(fns, ('tree_id', 'id', 'record_id', 'tree', 'name'))
        col_x = _pick_col(fns, ('x', 'x_m', 'apex_x', 'apex_x_m', 'easting', 'east'))
        col_y = _pick_col(fns, ('y', 'y_m', 'apex_y', 'apex_y_m', 'northing', 'north'))
        col_lon = _pick_col(fns, ('lon', 'longitude', 'lng'))
        col_lat = _pick_col(fns, ('lat', 'latitude'))
        col_z = _pick_col(fns, ('z', 'z_m', 'apex_z', 'apex_z_m', 'elev', 'elevation_m'))
        col_h = _pick_col(fns, ('height', 'height_m', 'h_ref', 'ref_height_m'))

        use_lonlat = (col_x is None or col_y is None) and (col_lon is not None and col_lat is not None)
        if not use_lonlat and (col_x is None or col_y is None):
            raise ValueError(f'Apices CSV {p} must contain (x, y) or (lon, lat) columns; got {fns}')

        transformer = None
        if use_lonlat and target_crs is not None:
            from pyproj import CRS, Transformer

            tgt = CRS.from_user_input(target_crs)
            transformer = Transformer.from_crs(CRS.from_epsg(4326), tgt, always_xy=True)

        rows: list[dict[str, Any]] = []
        for idx, row in enumerate(reader):
            tid = str(row[col_id]).strip() if (col_id and row.get(col_id, '').strip()) else f'tree_{idx + 1:04d}'
            if use_lonlat:
                xv = float(row[col_lon])  # type: ignore[index]
                yv = float(row[col_lat])  # type: ignore[index]
                if transformer is not None:
                    xv, yv = transformer.transform(xv, yv)
            else:
                xv = float(row[col_x])  # type: ignore[index]
                yv = float(row[col_y])  # type: ignore[index]
            zv = float(row[col_z]) if (col_z and row.get(col_z, '').strip()) else None
            hv = float(row[col_h]) if (col_h and row.get(col_h, '').strip()) else None
            rows.append({
                'tree_id': tid,
                'x_m': xv,
                'y_m': yv,
                'z_apex_m': zv,
                'h_hint_m': hv,
            })
    return rows


def load_candidates(
    path: str | Path,
    target_crs: str | int | None = None,
) -> list[dict[str, Any]]:
    """Load candidate tree apices from CSV, GeoJSON, or OGC GeoPackage (auto-reprojecting WGS84 when needed)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f'Candidate file not found: {p}')

    low = p.name.lower()
    if low.endswith('.csv'):
        return load_apices_csv(p, target_crs=target_crs)

    if low.endswith(('.geojson', '.json')):
        from pyproj import CRS, Transformer
        from shapely.geometry import shape

        payload = json.loads(p.read_text(encoding='utf-8'))
        features = payload.get('features', []) if isinstance(payload, dict) else []
        transformer = None
        if target_crs is not None:
            tgt = CRS.from_user_input(target_crs)
            src = CRS.from_epsg(4326)
            if features:
                g0 = shape(features[0]['geometry']).centroid
                # Respect RFC 7946 lon/lat when coordinates lie in degree bounds and target is projected
                if -180.0 <= g0.x <= 180.0 and -90.0 <= g0.y <= 90.0 and tgt != src:
                    transformer = Transformer.from_crs(src, tgt, always_xy=True)

        rows = []
        for idx, feat in enumerate(features):
            geom = shape(feat['geometry'])
            props = feat.get('properties') or {}
            pt = geom if geom.geom_type == 'Point' else geom.centroid
            xv, yv = float(pt.x), float(pt.y)
            zv = float(pt.z) if geom.has_z and math.isfinite(float(pt.z)) else (
                float(props['apex_z_m']) if props.get('apex_z_m') is not None else None
            )
            if transformer is not None:
                xv, yv = transformer.transform(xv, yv)
            tid = str(props.get('tree_id') or props.get('id') or feat.get('id') or f'tree_{idx + 1:04d}')
            rows.append({'tree_id': tid, 'x_m': xv, 'y_m': yv, 'z_apex_m': zv, 'h_hint_m': None})
        return rows

    if low.endswith('.gpkg'):
        from pyproj import CRS, Transformer
        import shapely

        conn = sqlite3.connect(str(p))
        try:
            tbl_rows = conn.execute("SELECT table_name, srs_id FROM gpkg_geometry_columns").fetchall()
            if not tbl_rows:
                raise ValueError(f'GeoPackage {p} has no geometry tables')
            prefer = next((r for r in tbl_rows if 'apices' in r[0].lower()), tbl_rows[0])
            tbl, src_srs = prefer[0], int(prefer[1])
            cols = [c[1] for c in conn.execute(f'PRAGMA table_info({tbl})').fetchall()]
            id_col = 'tree_id' if 'tree_id' in cols else cols[0]
            transformer = None
            if target_crs is not None and src_srs > 0:
                tgt = CRS.from_user_input(target_crs)
                src = CRS.from_epsg(src_srs)
                if src != tgt:
                    transformer = Transformer.from_crs(src, tgt, always_xy=True)
            rows = []
            for idx, (blob, tid_v) in enumerate(conn.execute(f'SELECT geom, {id_col} FROM {tbl}').fetchall()):
                env_type = (blob[3] >> 1) & 0x07
                env_len = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[env_type]
                geom = shapely.from_wkb(bytes(blob[8 + env_len:]))
                pt = geom if geom.geom_type == 'Point' else geom.centroid
                xv, yv = float(pt.x), float(pt.y)
                zv = float(pt.z) if geom.has_z and math.isfinite(float(pt.z)) else None
                if transformer is not None:
                    xv, yv = transformer.transform(xv, yv)
                rows.append({'tree_id': str(tid_v or f'tree_{idx + 1:04d}'), 'x_m': xv, 'y_m': yv, 'z_apex_m': zv, 'h_hint_m': None})
            return rows
        finally:
            conn.close()

    raise ValueError(f'Unsupported candidate file format: {p.name} (expected .csv, .geojson, or .gpkg)')


def plan_overlapping_tiles(
    bounds_xy: tuple[float, float, float, float],
    tile_size_m: float = 60.0,
    buffer_m: float = 16.0,
) -> list[dict[str, Any]]:
    """Partition XY domain into `tile_size_m` core tiles with `buffer_m` overlapping margins."""
    xmin, ymin, xmax, ymax = (float(bounds_xy[0]), float(bounds_xy[1]), float(bounds_xy[2]), float(bounds_xy[3]))
    dx = max(0.1, xmax - xmin)
    dy = max(0.1, ymax - ymin)
    nx = max(1, int(math.ceil(dx / float(tile_size_m))))
    ny = max(1, int(math.ceil(dy / float(tile_size_m))))

    tiles: list[dict[str, Any]] = []
    for r in range(ny):
        y0 = ymin + r * float(tile_size_m)
        y1 = ymax + 1e-4 if r == ny - 1 else min(ymax, ymin + (r + 1) * float(tile_size_m))
        for c in range(nx):
            x0 = xmin + c * float(tile_size_m)
            x1 = xmax + 1e-4 if c == nx - 1 else min(xmax, xmin + (c + 1) * float(tile_size_m))
            tiles.append({
                'tile_id': f'r{r:03d}_c{c:03d}',
                'row': r,
                'col': c,
                'core_bounds': (float(x0), float(y0), float(x1), float(y1)),
                'buf_bounds': (
                    float(x0 - buffer_m),
                    float(y0 - buffer_m),
                    float(x1 + buffer_m),
                    float(y1 + buffer_m),
                ),
            })
    return tiles
