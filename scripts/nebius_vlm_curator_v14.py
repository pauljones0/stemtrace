#!/usr/bin/env python3
"""Phase 10 (`v14`) Stage 0 Nebius Token Factory VLM Curator (`google/gemma-3-27b-it` / `nvidia/Nemotron-3.5-Super-VL`, <= $15.00 cap)."""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import os
from pathlib import Path
import threading
import zipfile

from openai import OpenAI

from cost_ledger_v14 import (
    assert_budget_available,
    load_env_secrets,
    record_cost_event,
)

PROVINCE_DIR = Path(__file__).resolve().parent
ROOT = PROVINCE_DIR.parent
OUT_DIR = ROOT / 'outputs' / 'phase10_v14'

NEBIUS_BASE_URL = 'https://api.tokenfactory.nebius.com/v1'
# Default to Gemma-3-27b-it (verified fast + exact JSON on images with ~20 completion tokens) and optionally confirm via Nemotron-3.5-Super-VL
PRIMARY_VLM = 'google/gemma-3-27b-it'
SECONDARY_VLM = 'nvidia/Nemotron-3.5-Super-VL'

# Conservative cost estimator bounds per M tokens so budget guard never overspends `$15.00`
PRICE_PER_M_IN_USD = 0.25
PRICE_PER_M_OUT_USD = 0.75

CURATION_PROMPT = (
    'You are auditing a 3-panel LiDAR elevation + intensity thumbnail (Left=Top-Down XY, Middle=Side XZ, Right=Side YZ) '
    'of a candidate public non-forest / roadside corridor scene. '
    'Inspect carefully and reply STRICTLY with compact JSON (no markdown, no explanation):\n'
    '{"has_truck": bool, "has_car": bool, "has_tower_or_mast": bool, "has_powerline": bool, '
    '"has_wind_turbine": bool, "has_crane": bool, "has_building": bool, "confidence": float}\n'
    'Guidelines:\n'
    '- has_truck: true if you see elongated rectangular semi-truck/trailer/bus boxes (typically 7-18m long, 3-4m tall on flat corridor/road).\n'
    '- has_car: true if you see compact small vehicle blobs (~4-5m long, ~1.5-1.8m tall).\n'
    '- has_tower_or_mast: true if you see tall steel lattice towers, fire lookouts, pylons, radio masts rising vertically above ground/trees.\n'
    '- has_powerline: true if you see crisp thin straight/catenary linear wires spanning across the scene.\n'
    '- has_wind_turbine: true if tall vertical monopole + horizontal hub/rotor blades.\n'
    '- has_crane: true if tall vertical mast + long horizontal jib arm.\n'
    '- has_building: true if sharp planar roofs/walls with orthogonal footprint.'
)


def _extract_json_obj(raw_txt: str) -> dict | None:
    s = (raw_txt or '').strip()
    if '```' in s:
        parts = s.split('```')
        for p in parts:
            ps = p.strip()
            if ps.startswith('json'):
                ps = ps[4:].strip()
            if ps.startswith('{') and ps.endswith('}'):
                s = ps
                break
    i0 = s.find('{')
    i1 = s.rfind('}')
    if i0 < 0 or i1 <= i0:
        return None
    try:
        d = json.loads(s[i0:i1 + 1])
        return {
            'has_truck': bool(d.get('has_truck', False)),
            'has_car': bool(d.get('has_car', False)),
            'has_tower_or_mast': bool(d.get('has_tower_or_mast', False)),
            'has_powerline': bool(d.get('has_powerline', False)),
            'has_wind_turbine': bool(d.get('has_wind_turbine', False)),
            'has_crane': bool(d.get('has_crane', False)),
            'has_building': bool(d.get('has_building', False)),
            'confidence': float(max(0.0, min(1.0, float(d.get('confidence', 0.7))))),
        }
    except Exception:
        return None


def curate_thumbnails_zip(
    thumbs_zip_path: Path,
    out_json_path: Path,
    *,
    max_spend_usd: float = 14.50,
    max_workers: int = 12,
    model_name: str = PRIMARY_VLM,
) -> dict:
    sec = load_env_secrets()
    api_key = sec.get('NEBIUS_API_KEY', '')
    if not api_key:
        raise RuntimeError('Missing NEBIUS_API_KEY in environment or ~/.config/stemtrace/.env')

    assert_budget_available('nebius', 0.10)
    rem_cap = assert_budget_available('nebius', 0.0)
    cap_usd = min(float(max_spend_usd), max(0.0, rem_cap))

    with zipfile.ZipFile(thumbs_zip_path, 'r') as zf:
        items = [(nm, zf.read(nm)) for nm in sorted(zf.namelist()) if nm.lower().endswith(('.jpg', '.jpeg', '.png'))]
    if not items:
        raise RuntimeError(f'No thumbnails inside {thumbs_zip_path}')

    # Smoke-check first 3 items sequentially before concurrent batch
    local_tl = threading.local()

    def _get_client() -> OpenAI:
        c = getattr(local_tl, 'client', None)
        if c is None:
            c = OpenAI(base_url=NEBIUS_BASE_URL, api_key=api_key, timeout=45.0)
            local_tl.client = c
        return c

    lock = threading.Lock()
    state = {'usd': 0.0, 'in_tok': 0, 'out_tok': 0, 'ok': 0, 'err': 0, 'stop': False}

    def _infer_one(name_bytes: tuple[str, bytes]) -> tuple[str, dict | None]:
        nm, img_bytes = name_bytes
        with lock:
            if state['stop'] or state['usd'] >= cap_usd:
                return nm, None

        b64 = base64.b64encode(img_bytes).decode('ascii')
        mime = 'image/png' if nm.lower().endswith('.png') else 'image/jpeg'
        cli = _get_client()

        chosen_models = [model_name, SECONDARY_VLM] if model_name != SECONDARY_VLM else [model_name, PRIMARY_VLM]
        for mdl in chosen_models:
            try:
                max_tok = 512 if 'Nemotron' in mdl else 160
                resp = cli.chat.completions.create(
                    model=mdl,
                    messages=[{
                        'role': 'user',
                        'content': [
                            {'type': 'text', 'text': CURATION_PROMPT},
                            {'type': 'image_url', 'image_url': {'url': f'data:{mime};base64,{b64}'}},
                        ],
                    }],
                    max_tokens=max_tok,
                    temperature=0.0,
                )
                msg = resp.choices[0].message.content
                parsed = _extract_json_obj(msg or '')
                u = getattr(resp, 'usage', None)
                pin = int(getattr(u, 'prompt_tokens', 320) or 320)
                pout = int(getattr(u, 'completion_tokens', 35) or 35)
                cost = (pin * PRICE_PER_M_IN_USD + pout * PRICE_PER_M_OUT_USD) / 1e6
                with lock:
                    state['in_tok'] += pin
                    state['out_tok'] += pout
                    state['usd'] += cost
                    if parsed is not None:
                        state['ok'] += 1
                    else:
                        state['err'] += 1
                    if state['usd'] >= cap_usd:
                        state['stop'] = True
                if parsed is not None:
                    parsed['model'] = mdl
                    return nm, parsed
            except Exception:
                continue
        with lock:
            state['err'] += 1
        return nm, None

    results: dict[str, dict] = {}
    for sm_item in items[:3]:
        nm, res_s = _infer_one(sm_item)
        if res_s is not None:
            results[Path(nm).stem] = res_s
    if not results:
        raise RuntimeError('Nebius VLM smoke test failed on first 3 thumbnails across both models!')

    rem_items = items[3:]
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        for nm, res_i in ex.map(_infer_one, rem_items):
            if res_i is not None:
                results[Path(nm).stem] = res_i

    counts = {k: int(sum(1 for v in results.values() if v.get(k))) for k in (
        'has_truck', 'has_car', 'has_tower_or_mast', 'has_powerline', 'has_wind_turbine', 'has_crane', 'has_building',
    )}
    summary = {
        'model_primary': model_name,
        'n_thumbnails': len(items),
        'n_curated_ok': len(results),
        'n_errors': state['err'],
        'prompt_tokens': state['in_tok'],
        'completion_tokens': state['out_tok'],
        'estimated_usd': round(state['usd'], 4),
        'positive_counts': counts,
        'tags': results,
    }
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    record_cost_event(
        provider='nebius',
        stage='stage0_vlm_curation',
        job_name='nebius_vlm_curator_v14',
        usd=summary['estimated_usd'],
        details=f"curated {len(results)}/{len(items)} public tiles | counts={counts}",
        meta={'n_curated_ok': len(results), 'positive_counts': counts},
    )
    print(f"[Nebius VLM Curator] {len(results)}/{len(items)} ok | counts={counts} | est=${summary['estimated_usd']:.4f} -> {out_json_path}", flush=True)
    return summary


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--thumbs-zip', type=Path, required=True)
    ap.add_argument('--out-json', type=Path, default=OUT_DIR / 'nebius_vlm_curation_v14.json')
    ap.add_argument('--max-spend-usd', type=float, default=14.50)
    ap.add_argument('--workers', type=int, default=12)
    args = ap.parse_args()
    curate_thumbnails_zip(args.thumbs_zip, args.out_json, max_spend_usd=args.max_spend_usd, max_workers=args.workers)
