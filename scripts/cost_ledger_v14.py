#!/usr/bin/env python3
"""Thread-safe / atomic multi-provider compute cost ledger & secret loader for Phase 10 (`v14`)."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT10 = ROOT / 'outputs' / 'phase10_v14'
LEDGER_PATH = OUT10 / 'compute_cost_ledger_v14.json'

PROVIDER_CAPS_USD: dict[str, float] = {
    'modal': 51.00,
    'hf_jobs': 142.00,
    'nebius': 20.00,
}

STARTING_BALANCES_USD: dict[str, float] = {
    'modal': 56.41,
    'hf_jobs': 150.00,
    'nebius': 100.00,
}


def load_env_secrets() -> dict[str, str]:
    """Load `HF_TOKEN` and `NEBIUS_API_KEY` from env or `~/.config/stemtrace/.env` without logging secrets."""
    env_p = Path.home() / '.config' / 'stemtrace' / '.env'
    if env_p.exists():
        for raw in env_p.read_text(encoding='utf-8').splitlines():
            line = raw.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            k, v = line.split('=', 1)
            k = k.strip()
            v = v.strip()
            if k and v and k not in os.environ:
                os.environ[k] = v
    return {
        'HF_TOKEN': os.environ.get('HF_TOKEN', ''),
        'NEBIUS_API_KEY': os.environ.get('NEBIUS_API_KEY', ''),
    }


def init_or_load_ledger(path: Path = LEDGER_PATH) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))
    data = {
        'phase': 'phase10_v14',
        'caps_usd': dict(PROVIDER_CAPS_USD),
        'starting_balances_usd': dict(STARTING_BALANCES_USD),
        'totals_usd': {k: 0.0 for k in PROVIDER_CAPS_USD},
        'remaining_under_cap_usd': dict(PROVIDER_CAPS_USD),
        'estimated_remaining_account_usd': dict(STARTING_BALANCES_USD),
        'events': [],
        'updated_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    }
    _atomic_write(path, data)
    return data


def _atomic_write(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(data, indent=2), encoding='utf-8')
    os.replace(tmp, path)


def get_provider_totals(path: Path = LEDGER_PATH) -> dict[str, float]:
    data = init_or_load_ledger(path)
    return {k: float(data['totals_usd'].get(k, 0.0)) for k in PROVIDER_CAPS_USD}


def remaining_under_cap(provider: str, path: Path = LEDGER_PATH) -> float:
    assert provider in PROVIDER_CAPS_USD, f'Unknown provider: {provider}'
    tots = get_provider_totals(path)
    return round(PROVIDER_CAPS_USD[provider] - tots[provider], 4)


def assert_budget_available(provider: str, estimated_usd: float, path: Path = LEDGER_PATH) -> float:
    rem = remaining_under_cap(provider, path)
    if estimated_usd > rem + 1e-6:
        raise RuntimeError(
            f'BUDGET GUARD BLOCKED [{provider}]: est=${estimated_usd:.2f} > remaining cap=${rem:.2f} '
            f'(hard cap=${PROVIDER_CAPS_USD[provider]:.2f})'
        )
    return rem


def _lock_path(path: Path) -> Path:
    return path.with_suffix('.json.lock')


def record_cost_event(
    *,
    provider: str,
    stage: str,
    job_name: str,
    usd: float,
    details: str = '',
    meta: dict[str, Any] | None = None,
    path: Path = LEDGER_PATH,
) -> dict[str, Any]:
    assert provider in PROVIDER_CAPS_USD, f'Unknown provider: {provider}'
    path.parent.mkdir(parents=True, exist_ok=True)
    lp = _lock_path(path)
    with lp.open('a+', encoding='utf-8') as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            data = init_or_load_ledger(path)
            event = {
                'timestamp_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                'provider': provider,
                'stage': stage,
                'job_name': job_name,
                'usd': round(float(usd), 4),
                'details': details,
            }
            if meta:
                # Ensure no secret-looking keys sneak into ledger
                safe_meta = {k: v for k, v in meta.items() if not any(s in k.lower() for s in ('token', 'key', 'secret', 'password'))}
                event['meta'] = safe_meta
            data['events'].append(event)

            tots = {k: 0.0 for k in PROVIDER_CAPS_USD}
            for ev in data['events']:
                p = ev['provider']
                if p in tots:
                    tots[p] += float(ev['usd'])
            data['totals_usd'] = {k: round(v, 4) for k, v in tots.items()}
            data['remaining_under_cap_usd'] = {k: round(PROVIDER_CAPS_USD[k] - tots[k], 4) for k in PROVIDER_CAPS_USD}
            data['estimated_remaining_account_usd'] = {k: round(STARTING_BALANCES_USD[k] - tots[k], 4) for k in PROVIDER_CAPS_USD}
            data['total_all_providers_usd'] = round(sum(tots.values()), 4)
            data['updated_at_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
            _atomic_write(path, data)
            return data
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


if __name__ == '__main__':
    ledger = init_or_load_ledger()
    print('Initialized ledger:', LEDGER_PATH, 'totals=', ledger['totals_usd'], 'caps=', ledger['caps_usd'])
