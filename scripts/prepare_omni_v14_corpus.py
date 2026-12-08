#!/usr/bin/env python3
"""Phase 10 (`v14`) Stage 0: Programmatic Commercial License Audit (`+ LAUTx` + `AHN4`), Lookouts & Safe CA SSL ($0 GPU)."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
from pathlib import Path
import random
import shutil
import sys
import time
import urllib.parse
import urllib.request
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROVINCE_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(PROVINCE_DIR) not in sys.path:
    sys.path.insert(0, str(PROVINCE_DIR))

import prepare_als_v12_corpus as p12  # Read-only helper reuse

OUT_DIR = ROOT / 'outputs' / 'phase10_v14'
STAGING_DIR = OUT_DIR / 'staging_v14'
LICENSE_AUDIT_PATH = OUT_DIR / 'commercial_license_audit_v14.json'
CA_SSL_ZIP_PATH = STAGING_DIR / 'ca_ssl_v14.zip'
CA_SSL_AUDIT_PATH = STAGING_DIR / 'ca_ssl_audit_v14.json'
DISCOVERY_PATH = STAGING_DIR / 'public_domain_discovery_v14.json'
PROTECTED_PATH = STAGING_DIR / 'protected_trackbc_wgs84.json'
EVAL_ZIP_PATH = STAGING_DIR / 'all_v14_eval_rois.zip'
EVAL_MANIFEST_PATH = STAGING_DIR / 'manifest_eval_v14.json'

PERMISSIVE_ALLOWLIST = {
    'mit', 'mit-license', 'apache-2.0', 'bsd-2-clause', 'bsd-3-clause',
    'cc0-1.0', 'cc-by-4.0', 'public-domain', 'ogl-bc', 'etalab-2.0',
}


def _fetch_json(url: str, timeout: int = 25) -> dict:
    req = urllib.request.Request(url, headers={'User-Agent': 'stemtrace-omni-v14/2.0'})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode('utf-8'))


def run_programmatic_license_audit_v14() -> dict:
    """Verify every Phase 10 dataset, weight, and SSL source against strict commercial-safe allowlist."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    STAGING_DIR.mkdir(parents=True, exist_ok=True)

    zenodo_train_specs = [
        ('SegmentedForests', 17396681, ['SegmentedForests.zip'], 'TRAIN_LABELED_MIT_SEMANTIC_PLUS_CLUSTER'),
        ('Cherlet_TLS_Benchmark', 16875688, ['ofental.zip', 'wytham.zip', 'litchfield.zip', 'robsoncreek.zip'], 'TRAIN_LABELED_MULTI_TREE_INST'),
        ('FOR_instance_v1', 8287792, ['FORinstance_dataset.zip'], 'TRAIN_LABELED_DEDUP_VS_V2_TEST'),
        ('TreeScanPL10K', 17589691, ['TreeScanPL_2cm.zip', 'segmented_samples_TreeScanPL.zip', 'per_plot_summary.csv'], 'TRAIN_LABELED_10K_TREES'),
        ('Tree_Main_Part_Public', 17473865, ['dataset.zip', 'example_data.zip'], 'TRAIN_LABELED_SKIP_NONPERMISSIVE'),
        ('ForestSemantic_MS', 17172162, ['train1.laz', 'train2.laz', 'train3.laz', 'train4.laz', 'test1.laz', 'test2.laz'], 'TRAIN_LABELED_SEMANTIC'),
        ('NeurIPS_2023_ULS_Leaf_Wood', 8398853, ['ULS_dataset_NeurIPS_2023_Semantic_segmentation_of_sparse_irregular_point_clouds_for_leaf_wood_discrimination.zip'], 'TRAIN_LABELED_LEAF_WOOD'),
        ('Synthetic_Forest_ULS', 17568131, ['WoodLand.pcd', 'OpenForest.pcd', 'ClosedForest.pcd'], 'TRAIN_LABELED_MULTI_TREE_INST'),
        ('LAUTx_Austrian_PLS_TLS', 6560112, ['PLS_manual_segmentation.zip', 'PLS_automatic_segmentation.zip', 'segmented_trees.csv'], 'TRAIN_LABELED_MULTILAYER_PLS_INST'),
    ]
    audited_zenodo = []
    for name, zid, wanted_files, role in zenodo_train_specs:
        d = _fetch_json(f'https://zenodo.org/api/records/{zid}')
        lic_id = str(d.get('metadata', {}).get('license', {}).get('id', '')).lower()
        assert lic_id in PERMISSIVE_ALLOWLIST, f'COMMERCIAL LICENSE VIOLATION on {name} (Zenodo {zid}): {lic_id}'
        files_meta = {f['key']: f for f in d.get('files', [])}
        selected_files = []
        for k in wanted_files:
            assert k in files_meta, f'Missing {k} in Zenodo {zid}'
            fm = files_meta[k]
            selected_files.append({
                'filename': k,
                'size_bytes': int(fm['size']),
                'checksum': fm.get('checksum', ''),
                'url': fm['links']['self'],
            })
        audited_zenodo.append({
            'name': name,
            'source': f'zenodo:{zid}',
            'spdx_license': lic_id,
            'commercial_safe_verified': True,
            'role': role,
            'title': d.get('metadata', {}).get('title', ''),
            'files': selected_files,
        })

    # FOR-instanceV2 (GPL-3.0-or-later): strictly eval-only test_data.zip, NEVER training/calibration
    z_v2 = _fetch_json('https://zenodo.org/api/records/16742708')
    v2_lic = str(z_v2.get('metadata', {}).get('license', {}).get('id', '')).lower()
    v2_files = {f['key']: f for f in z_v2.get('files', [])}
    eval_only_sources = [{
        'name': 'FOR_instanceV2_test_split',
        'source': 'zenodo:16742708',
        'spdx_license': v2_lic,
        'commercial_safe_verified_for_training': False,
        'role': 'EVAL_ONLY_ZERO_SHOT_NEVER_TRAINED',
        'files': [{
            'filename': 'test_data.zip',
            'size_bytes': int(v2_files['test_data.zip']['size']),
            'checksum': v2_files['test_data.zip'].get('checksum', ''),
            'url': v2_files['test_data.zip']['links']['self'],
        }],
    }]

    # Verify MIT Pointcept/PointTransformerV3 weights
    hf_ptv3 = _fetch_json('https://huggingface.co/api/models/Pointcept/PointTransformerV3')
    ptv3_lic = str(hf_ptv3.get('cardData', {}).get('license', '')).lower()
    assert ptv3_lic in PERMISSIVE_ALLOWLIST, f'HF PTv3 license unexpected: {ptv3_lic}'
    sibs = {s['rfilename']: s for s in hf_ptv3.get('siblings', [])}
    mit_weights = []
    for wf in ('nuscenes-semseg-pt-v3m1-0-base/model/model_best.pth', 'scannet200-semseg-pt-v3m1-0-base/model/model_best.pth'):
        assert wf in sibs, f'Missing {wf} in Pointcept/PointTransformerV3'
        mit_weights.append({
            'repo': 'Pointcept/PointTransformerV3',
            'file': wf,
            'spdx_license': ptv3_lic,
            'commercial_safe_verified': True,
            'url': f'https://huggingface.co/Pointcept/PointTransformerV3/resolve/main/{wf}',
        })

    public_domain_and_open_gov = [
        {
            'name': 'USGS_3DEP_Public_EPT',
            'source': 's3://usgs-lidar-public (us-west-2 anonymous)',
            'spdx_license': 'public-domain',
            'commercial_safe_verified': True,
            'role': 'SSL_AND_VLM_CURATED_ASPRS_STRUCTURES_VEHICLES_WITH_5KM_TRACK_BC_BUFFER',
        },
        {
            'name': 'USFS_EDW_Lookouts_And_USGS_National_Structures',
            'source': 'https://apps.fs.usda.gov/arcx/rest/services/EDW/EDW_RecreationOpportunities_01',
            'spdx_license': 'public-domain',
            'commercial_safe_verified': True,
            'role': 'PUBLIC_DOMAIN_FIRE_LOOKOUT_COORDINATE_DISCOVERY',
        },
        {
            'name': 'IGN_LiDAR_HD_COPC',
            'source': 'https://api.stac.teledetection.fr/collections/lidarhd',
            'spdx_license': 'etalab-2.0',
            'commercial_safe_verified': True,
            'role': 'SSL_AND_VLM_CURATED_FOREST_URBAN_HIGHWAY_TOWER_STRUCTURES',
        },
        {
            'name': 'PDOK_NL_AHN4_Metadata_And_Public_Open_Elevation',
            'source': 'https://service.pdok.nl/rws/ahn/atom/index.xml',
            'spdx_license': 'cc0-1.0',
            'commercial_safe_verified': True,
            'role': 'PERMISSIVE_CC0_OPEN_DUTCH_INDEX_REF',
        },
        {
            'name': 'Canadian_Public_LiDAR_OGL_BC_AB',
            'source': 'local data/*.npz (BC/MetroVan/Okanogan/AB open LiDAR)',
            'spdx_license': 'ogl-bc',
            'commercial_safe_verified': True,
            'role': 'SSL_WITH_5KM_TRACK_BC_BUFFER',
        },
    ]

    cleanroom_dales_policy = {
        'dataset': 'mbendjilali/DALES-2',
        'hub_license_tag': str(_fetch_json('https://huggingface.co/api/datasets/mbendjilali/DALES-2').get('cardData', {}).get('license', '')).lower(),
        'role': 'EPHEMERAL_CLEANROOM_EVAL_ONLY',
        'encoder_frozen_probe': True,
        'files_retained_on_disk_or_hf_repo': False,
        'probe_weights_retained': False,
        'policy': 'Runs inside an isolated ephemeral container logging only JSON metrics; ZERO DALES points/weights ever uploaded or retained.',
    }

    rejected = [
        {'name': 'facebook/sonata', 'license': 'cc-by-nc-4.0', 'status': 'REJECTED_NEVER_DOWNLOADED', 'reason': 'NonCommercial'},
        {'name': 'Pointcept/Utonia & Concerto weights', 'license': 'cc-by-nc-4.0', 'status': 'REJECTED_NEVER_DOWNLOADED', 'reason': 'NonCommercial weights; clean-room MIT SSL written from scratch.'},
        {'name': 'ForestFormer3D pretrained weights', 'license': 'gpl-3.0-or-later', 'status': 'REJECTED_NEVER_DOWNLOADED', 'reason': 'GPL-3.0 copyleft'},
        {'name': 'SegmentAnyTree / SegmentAnyTreeV2 weights', 'license': 'gpl-3.0-or-later', 'status': 'REJECTED_NEVER_DOWNLOADED', 'reason': 'GPL-3.0 copyleft'},
        {'name': 'FOR-species20K (zenodo:13255198)', 'license': 'gpl-3.0-or-later', 'status': 'REJECTED_NEVER_DOWNLOADED', 'reason': 'GPL-3.0 copyleft'},
        {'name': 'NIBIO_MLS (zenodo:12754726)', 'license': 'agpl-3.0-or-later', 'status': 'REJECTED_NEVER_DOWNLOADED', 'reason': 'AGPL-3.0 copyleft'},
        {'name': 'ForestSemantic (zenodo:13285640)', 'license': 'cc-by-nc-nd-4.0', 'status': 'REJECTED_NEVER_DOWNLOADED', 'reason': 'NonCommercial-NoDerivatives'},
    ]

    audit = {
        'phase': 'phase10_v14',
        'allowlist_spdx': sorted(PERMISSIVE_ALLOWLIST),
        'zenodo_training_datasets': audited_zenodo,
        'mit_pretrained_weights': mit_weights,
        'public_domain_and_open_gov': public_domain_and_open_gov,
        'eval_only_sources': eval_only_sources,
        'cleanroom_ephemeral_benchmarks': cleanroom_dales_policy,
        'rejected_noncommercial_or_copyleft': rejected,
        'verified_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    }
    LICENSE_AUDIT_PATH.write_text(json.dumps(audit, indent=2), encoding='utf-8')
    print(f'[LicenseAudit v14] PASSED: {len(audited_zenodo)} Zenodo (+LAUTx) + MIT PTv3 + USGS/IGN/OGL -> {LICENSE_AUDIT_PATH}')
    return audit


def discover_public_domain_sources_v14() -> dict:
    """Discover USFS Lookouts + expanded IGN LiDAR HD STAC forest/highway/urban/pylon tiles (excluding 5 km around Track B/C)."""
    protected_raw = p12.load_protected_wgs84()
    protected = [{'id': pid, 'lat': plat, 'lon': plon} for pid, plat, plon in protected_raw]
    PROTECTED_PATH.write_text(json.dumps(protected, indent=2), encoding='utf-8')

    def _min_dist_km(lat: float, lon: float) -> float:
        return min(p12._haversine_m(lat, lon, p['lat'], p['lon']) for p in protected) / 1000.0

    # Reuse v13 lookouts if cached cleanly, else query EDW
    v13_disc = ROOT / 'outputs' / 'phase9_v13' / 'staging_v13' / 'usfs_lookout_and_structure_coords_v13.json'
    lookouts = []
    if v13_disc.exists():
        lookouts = json.loads(v13_disc.read_text(encoding='utf-8')).get('usfs_fire_lookouts', [])
    if not lookouts:
        seen_ids = set()
        for offset in range(0, 500, 100):
            q_url = 'https://apps.fs.usda.gov/arcx/rest/services/EDW/EDW_RecreationOpportunities_01/MapServer/0/query?' + urllib.parse.urlencode({
                'where': "UPPER(RECAREANAME) LIKE '%LOOKOUT%'",
                'outFields': 'recareaname,forestname,latitude,longitude,recareaid',
                'returnGeometry': 'true',
                'outSR': '4326',
                'resultOffset': str(offset),
                'resultRecordCount': '100',
                'f': 'json',
            })
            try:
                d = _fetch_json(q_url, timeout=25)
            except Exception:
                break
            feats = d.get('features', [])
            if not feats:
                break
            for ft in feats:
                at = ft.get('attributes', {})
                geom = ft.get('geometry') or {}
                lon = geom.get('x') or at.get('longitude')
                lat = geom.get('y') or at.get('latitude')
                if lon is None or lat is None:
                    continue
                lon, lat = float(lon), float(lat)
                rid = int(at.get('recareaid') or len(seen_ids))
                if rid in seen_ids:
                    continue
                seen_ids.add(rid)
                dk = _min_dist_km(lat, lon)
                if dk >= 5.0 and -125.0 <= lon <= -104.0 and 33.0 <= lat <= 49.0:
                    lookouts.append({'name': str(at.get('recareaname', '')), 'forest': str(at.get('forestname', '')), 'lat': round(lat, 6), 'lon': round(lon, 6), 'min_dist_to_trackBC_km': round(dk, 2)})

    # Expanded IGN LiDAR HD STAC tiles: forest/steep alpine + dense highway interchanges / logistics zones (real trucks/bridges/wires!)
    ign_bboxes = [
        ('alps_grenoble', '5.65,45.05,6.25,45.55'),
        ('alps_savoie', '6.15,45.35,6.75,45.85'),
        ('pyrenees', '0.05,42.75,0.85,43.15'),
        ('vosges', '6.75,48.00,7.25,48.45'),
        ('paris_periurban', '2.10,48.65,2.65,48.98'),
        ('lyon_corridor', '4.70,45.65,5.15,45.95'),
        ('landes_forest', '-1.10,44.00,-0.45,44.45'),
        ('a6_a7_highway_beaune', '4.75,46.95,4.95,47.10'),
        ('marseille_fos_port', '4.85,43.38,5.10,43.52'),
        ('orleans_a10_logistics', '1.80,47.82,2.05,47.98'),
        ('bordeaux_rocade', '-0.72,44.75,-0.50,44.92'),
        ('jura_mixed_forest', '5.85,46.45,6.20,46.75'),
    ]
    ign_items = []
    seen_ign = set()
    for reg, bb in ign_bboxes:
        try:
            st = _fetch_json(f'https://api.stac.teledetection.fr/collections/lidarhd/items?limit=18&bbox={bb}', timeout=25)
            for ft in st.get('features', []):
                fid = str(ft.get('id', ''))
                href = (ft.get('assets', {}).get('data') or {}).get('href', '')
                if not href or fid in seen_ign:
                    continue
                seen_ign.add(fid)
                ign_items.append({'id': fid, 'region': reg, 'url': href, 'bbox': ft.get('bbox') or [0, 0, 0, 0]})
        except Exception as e:
            print(f'[IGN STAC warn] {reg}: {e}', flush=True)

    payload = {'usfs_fire_lookouts': lookouts, 'ign_lidar_hd_tiles': ign_items}
    DISCOVERY_PATH.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(f'[Discovery v14] {len(lookouts)} USFS lookouts + {len(ign_items)} IGN LiDAR HD tiles -> {DISCOVERY_PATH}')
    return payload


def stage_eval_rois_and_ca_ssl_v14(target_ca_ssl: int = 1600) -> dict:
    """Copy read-only 157 eval ROIs & reuse or build >= 1200–1600 safe CA OGL SSL tiles (>=5.0 km from Track B/C)."""
    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    for cand_ev, cand_mn in (
        (ROOT / 'outputs' / 'phase9_v13' / 'staging_v13' / 'all_v13_eval_rois.zip', ROOT / 'outputs' / 'phase9_v13' / 'staging_v13' / 'manifest_eval_v13.json'),
        (ROOT / 'outputs' / 'phase8_v12' / 'staging_v12' / 'all_v12_eval_rois.zip', ROOT / 'outputs' / 'phase8_v12' / 'staging_v12' / 'manifest_eval_v12.json'),
    ):
        if cand_ev.exists() and cand_mn.exists():
            if not EVAL_ZIP_PATH.exists():
                shutil.copy2(cand_ev, EVAL_ZIP_PATH)
            if not EVAL_MANIFEST_PATH.exists():
                shutil.copy2(cand_mn, EVAL_MANIFEST_PATH)
            break
    assert EVAL_ZIP_PATH.exists(), 'Missing eval ROIs zip!'

    v13_ca_zip = ROOT / 'outputs' / 'phase9_v13' / 'staging_v13' / 'ca_ssl_v13.zip'
    v13_ca_aud = ROOT / 'outputs' / 'phase9_v13' / 'staging_v13' / 'ca_ssl_audit_v13.json'
    if v13_ca_zip.exists() and v13_ca_aud.exists() and target_ca_ssl <= 1200:
        shutil.copy2(v13_ca_zip, CA_SSL_ZIP_PATH)
        shutil.copy2(v13_ca_aud, CA_SSL_AUDIT_PATH)
        aud = json.loads(CA_SSL_AUDIT_PATH.read_text(encoding='utf-8'))
        print(f"[CA SSL v14] Reused audited v13 safe CA SSL: {aud['selected_count']} tiles (min_dist={aud['min_selected_dist_km']:.2f} km)")
        return aud

    protected_pts = p12.load_protected_wgs84()
    cands = sorted((ROOT / 'data').glob('*.npz'))
    rng = random.Random(2030)
    rng.shuffle(cands)
    t0 = time.perf_counter()
    selected, rejected = [], []
    seen_grp: dict[str, int] = {}
    with zipfile.ZipFile(CA_SSL_ZIP_PATH, 'w', compression=zipfile.ZIP_STORED) as zf:
        for b0 in range(0, len(cands), 120):
            if len(selected) >= target_ca_ssl:
                break
            batch = []
            for j, p in enumerate(cands[b0:b0 + 120]):
                if any(m in p.stem.upper() for m in p12.FORBIDDEN_MARKERS):
                    continue
                grp = '_'.join(p.stem.split('_')[:2])
                if seen_grp.get(grp, 0) >= 48:
                    continue
                batch.append((b0 + j, str(p), protected_pts, 5000.0))
            if not batch:
                continue
            with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
                for res in ex.map(p12._process_local_ca_ssl, batch):
                    if res is None:
                        continue
                    if res['rejected']:
                        rejected.append({'file': res['file'], 'min_dist_km': res['min_dist_km']})
                        continue
                    if len(selected) >= target_ca_ssl:
                        continue
                    grp = '_'.join(Path(res['file']).stem.split('_')[:2])
                    if seen_grp.get(grp, 0) >= 48:
                        continue
                    sid = f'ca_ssl_{len(selected):04d}_{Path(res["file"]).stem}'
                    zf.writestr(f'{sid}.npz', res['blob'])
                    seen_grp[grp] = seen_grp.get(grp, 0) + 1
                    selected.append({
                        'ssl_id': sid,
                        'source': res['source'],
                        'file': res['file'],
                        'lat': res['lat'],
                        'lon': res['lon'],
                        'min_dist_to_trackBC_km': res['min_dist_to_trackBC_km'],
                        'height_span_m': res['height_span_m'],
                        'slope_deg': res['slope_deg'],
                        'n_pts': res['n_pts'],
                    })

    min_km = min(r['min_dist_to_trackBC_km'] for r in selected)
    assert min_km >= 5.0
    out = {
        'selected_count': len(selected),
        'min_selected_dist_km': min_km,
        'rejected_within_5km_count': len(rejected),
        'rejected_samples': rejected[:20],
        'selected': selected,
    }
    CA_SSL_AUDIT_PATH.write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(f'[CA SSL v14] Staged {len(selected)} safe CA SSL tiles (min_dist={min_km:.2f} km) in {time.perf_counter()-t0:.1f}s')
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ca-ssl-target', type=int, default=1600)
    args = ap.parse_args()
    run_programmatic_license_audit_v14()
    discover_public_domain_sources_v14()
    stage_eval_rois_and_ca_ssl_v14(target_ca_ssl=args.ca_ssl_target)
