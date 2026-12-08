#!/usr/bin/env python3
"""Clean Hugging Face Jobs orchestrator for Phase 10 (`v14`) with strict flavor & cost-cap safety."""

from __future__ import annotations

from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import tarfile
import time
from typing import Any

from huggingface_hub import HfApi

from cost_ledger_v14 import (
    assert_budget_available,
    init_or_load_ledger,
    load_env_secrets,
    record_cost_event,
)

PROVINCE_DIR = Path(__file__).resolve().parent
ROOT = PROVINCE_DIR.parent
HF_REPO_ID = os.environ.get('HF_V14_REPO', '<your-hf-username>/sylva-omni-v14')
DEFAULT_IMAGE = 'pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel'

# Strict hardware safety: NEVER use `rtx-pro-6000` (Blackwell sm_120 breaks spconv-cu124!)
HF_FLAVOR_HOURLY_USD: dict[str, float] = {
    'a100-large': 2.50,
    'h200': 5.00,
    'l40sx1': 1.80,
    'cpu-upgrade': 0.03,
    'cpu-performance': 1.90,
}

BLOCKED_FLAVORS = {'rtx-pro-6000', 'rtx-pro-6000x2', 'rtx-pro-6000x4', 'rtx-pro-6000x8'}


def validate_flavor(flavor: str) -> None:
    if flavor in BLOCKED_FLAVORS or 'rtx-pro-6000' in flavor:
        raise ValueError(f'BLOCKED HF flavor `{flavor}`: Blackwell sm_120 breaks spconv-cu124!')
    if flavor not in HF_FLAVOR_HOURLY_USD:
        raise ValueError(f'Flavor `{flavor}` not in approved v14 allowlist: {sorted(HF_FLAVOR_HOURLY_USD)}')


def _get_hf_api() -> tuple[HfApi, str]:
    sec = load_env_secrets()
    tok = sec.get('HF_TOKEN', '')
    if not tok:
        raise RuntimeError('Missing HF_TOKEN in environment or ~/.config/stemtrace/.env')
    return HfApi(token=tok), tok


def upload_code_bundle_to_hf(*, repo_id: str = HF_REPO_ID) -> str:
    """Package `stemtrace/` and `province_scan/` source cleanly into `code_bundle/v14_src.tar.gz`."""
    api, _ = _get_hf_api()
    api.create_repo(repo_id=repo_id, repo_type='dataset', private=True, exist_ok=True)
    buf = io.BytesIO()
    n_files = 0
    with tarfile.open(fileobj=buf, mode='w:gz') as tf:
        # Walk stemtrace/ completely (tiny clean package) and ONLY top-level source files in province_scan/
        # (never recurse into province_scan/results/ which has >175k scan subdirectories!)
        candidates: list[Path] = []
        for p in sorted((ROOT / 'stemtrace').rglob('*')):
            if p.is_file() and p.suffix in ('.py', '.c', '.h', '.toml') and '__pycache__' not in p.parts:
                candidates.append(p)
        for p in sorted((ROOT / 'province_scan').iterdir()):
            if p.is_file() and p.suffix in ('.py', '.c', '.h'):
                candidates.append(p)
        for p in candidates:
            if '.env' in p.name or 'secret' in p.name.lower():
                continue
            rel = p.relative_to(ROOT).as_posix()
            tf.add(p, arcname=rel)
            n_files += 1
    buf.seek(0)
    api.upload_file(
        path_or_fileobj=buf,
        path_in_repo='code_bundle/v14_src.tar.gz',
        repo_id=repo_id,
        repo_type='dataset',
        commit_message='Sync v14 source code bundle',
    )
    print(f'[HF CodeBundle] Uploaded {n_files} source files -> {repo_id}/code_bundle/v14_src.tar.gz', flush=True)
    return 'code_bundle/v14_src.tar.gz'


def extract_json_marker(logs_text: str, marker: str = '===RESULT_JSON') -> dict[str, Any] | None:
    b_tag = f'{marker}_BEGIN==='
    e_tag = f'{marker}_END==='
    i0 = logs_text.rfind(b_tag)
    if i0 < 0:
        return None
    i1 = logs_text.find(e_tag, i0 + len(b_tag))
    if i1 < 0:
        return None
    raw = logs_text[i0 + len(b_tag):i1].strip()
    return json.loads(raw)


def _wait_and_finalize_hf_job(
    *,
    api: HfApi,
    job_id: str,
    stage: str,
    job_name: str,
    flavor: str,
    marker: str = '===RESULT_JSON',
    poll_interval_s: float = 20.0,
    launch_t0: float | None = None,
    sched_overhead_s: float = 61.0,
) -> dict[str, Any]:
    """Poll an HF Job until terminal state, fetch logs cleanly, and record cost once."""
    obs_t0 = time.perf_counter()
    run_started_t: float | None = obs_t0 if launch_t0 is None else None
    last_stage_s = ''
    last_hb_t = obs_t0
    consec_errs = 0
    fin_info = None

    while True:
        try:
            info = api.inspect_job(job_id=job_id)
            consec_errs = 0
        except Exception as exc:
            consec_errs += 1
            print(f'[HF Job {job_id}] inspect warning ({consec_errs}/12): {exc}', flush=True)
            if consec_errs >= 12:
                raise
            time.sleep(poll_interval_s)
            continue

        st = str(getattr(getattr(info, 'status', None), 'stage', info.status if hasattr(info, 'status') else 'UNKNOWN')).upper()
        now_t = time.perf_counter()
        if st == 'RUNNING' and run_started_t is None:
            run_started_t = now_t
            last_hb_t = now_t
        if st != last_stage_s:
            ref_t = launch_t0 if launch_t0 is not None else obs_t0
            print(f'[HF Job {job_id}] stage -> {st} ({now_t - ref_t:.1f}s)', flush=True)
            last_stage_s = st
        elif st == 'RUNNING' and run_started_t is not None and (now_t - last_hb_t) >= 300.0:
            created_at = getattr(info, 'created_at', None) if launch_t0 is None else None
            if created_at is not None:
                c_dt = created_at if created_at.tzinfo is not None else created_at.replace(tzinfo=timezone.utc)
                act_s = max(0.0, (datetime.now(timezone.utc) - c_dt).total_seconds() - float(sched_overhead_s))
            else:
                act_s = now_t - run_started_t
            est_u = HF_FLAVOR_HOURLY_USD[flavor] * (act_s / 3600.0)
            print(f'[HF Job {job_id}] still RUNNING | active={act_s / 60.0:.1f}m | est=${est_u:.2f}', flush=True)
            last_hb_t = now_t

        if any(term in st for term in ('COMPLETED', 'ERROR', 'FAILED', 'CANCELED', 'CANCELLED', 'TIMED_OUT')):
            fin_info = info
            break
        time.sleep(poll_interval_s)

    logs_lines: list[str] = []
    for _att in range(4):
        try:
            logs_lines = list(api.fetch_job_logs(job_id=job_id))
            break
        except Exception as exc:
            print(f'[HF Job {job_id}] fetch_job_logs retry {_att + 1}/4: {exc}', flush=True)
            time.sleep(3.0)
    logs_text = '\n'.join(logs_lines)
    parsed = extract_json_marker(logs_text, marker=marker)

    if launch_t0 is not None:
        wall_s = time.perf_counter() - launch_t0
        active_s = (time.perf_counter() - run_started_t) if run_started_t is not None else wall_s
    else:
        created_at = getattr(fin_info, 'created_at', None)
        if created_at is not None:
            c_dt = created_at if created_at.tzinfo is not None else created_at.replace(tzinfo=timezone.utc)
            wall_s = max(0.0, (datetime.now(timezone.utc) - c_dt).total_seconds())
            active_s = max(0.0, wall_s - float(sched_overhead_s))
        else:
            active_s = float((parsed or {}).get('gpu_usd_est', 0.0)) * 3600.0 / HF_FLAVOR_HOURLY_USD[flavor]
            wall_s = active_s

    usd = HF_FLAVOR_HOURLY_USD[flavor] * (active_s / 3600.0)
    ledger = init_or_load_ledger()
    already_recorded = any((ev.get('meta') or {}).get('job_id') == job_id for ev in ledger.get('events', []))
    if not already_recorded:
        record_cost_event(
            provider='hf_jobs',
            stage=stage,
            job_name=job_name,
            usd=usd,
            details=f'job_id={job_id} flavor={flavor} stage={last_stage_s} active_s={active_s:.1f}',
            meta={'job_id': job_id, 'flavor': flavor, 'stage_status': last_stage_s, 'active_sec': round(active_s, 1)},
        )

    if 'COMPLETED' not in last_stage_s:
        tail = '\n'.join(logs_lines[-60:])
        raise RuntimeError(f'HF Job {job_id} ended in {last_stage_s}. Tail logs:\n{tail}')

    return {
        'job_id': job_id,
        'flavor': flavor,
        'stage_status': last_stage_s,
        'active_sec': round(active_s, 1),
        'wall_sec': round(wall_s, 1),
        'gpu_usd': round(usd, 4),
        'result': parsed,
        'logs_tail': logs_lines[-40:],
    }


def reattach_hf_python_job(
    *,
    job_id: str,
    stage: str,
    job_name: str,
    flavor: str = 'h200',
    marker: str = '===RESULT_JSON',
    poll_interval_s: float = 30.0,
    sched_overhead_s: float = 61.0,
) -> dict[str, Any]:
    """Reattach to a running or completed HF Job without resubmitting or double-billing the ledger."""
    validate_flavor(flavor)
    api, _ = _get_hf_api()
    print(f'[HF Job Reattach] id={job_id} flavor={flavor} stage={stage}', flush=True)
    return _wait_and_finalize_hf_job(
        api=api,
        job_id=job_id,
        stage=stage,
        job_name=job_name,
        flavor=flavor,
        marker=marker,
        poll_interval_s=poll_interval_s,
        launch_t0=None,
        sched_overhead_s=sched_overhead_s,
    )


def run_hf_python_job(
    *,
    stage: str,
    job_name: str,
    script_rel_path: str,
    script_args: list[str] | None = None,
    flavor: str = 'a100-large',
    timeout: str = '6h',
    estimated_max_usd: float = 10.0,
    extra_pip: list[str] | None = None,
    extra_env: dict[str, str] | None = None,
    sync_code: bool = True,
    marker: str = '===RESULT_JSON',
    scheduling_timeout: str = '45m',
    poll_interval_s: float = 20.0,
) -> dict[str, Any]:
    """Submit an HF Job with explicit timeout, stream logs, enforce cap, and log exact cost."""
    validate_flavor(flavor)
    assert_budget_available('hf_jobs', estimated_max_usd)
    api, tok = _get_hf_api()

    if sync_code:
        upload_code_bundle_to_hf()

    pkgs = [
        'spconv-cu124',
        'huggingface_hub>=0.34.0',
        'hf_transfer',
        'onnx>=1.16.0',
        'onnxscript',
        'onnxruntime>=1.19.0',
        'scipy',
        'plyfile',
        'laspy',
        'lazrs',
        'requests',
    ]
    if extra_pip:
        for pk in extra_pip:
            if pk not in pkgs:
                pkgs.append(pk)

    args_str = ' '.join(str(a) for a in (script_args or []))
    pkg_str = ' '.join(f'"{p}"' for p in pkgs)
    bash_cmd = (
        'set -euo pipefail\n'
        'export HF_HUB_ENABLE_HF_TRANSFER=1\n'
        'export PYTHONPATH=/workspace\n'
        'mkdir -p /workspace && cd /workspace\n'
        f'pip install -q {pkg_str}\n'
        'python3 -c "'
        'import os; from huggingface_hub import hf_hub_download; '
        f"p = hf_hub_download(repo_id='{HF_REPO_ID}', filename='code_bundle/v14_src.tar.gz', repo_type='dataset', token=os.environ['HF_TOKEN']); "
        "import tarfile; tarfile.open(p, 'r:gz').extractall('/workspace')\"\n"
        f'python3 -u /workspace/{script_rel_path} {args_str}\n'
    )

    env_map = {
        'HF_HUB_ENABLE_HF_TRANSFER': '1',
        'HF_V14_REPO': HF_REPO_ID,
        'STEMTRACE_JOB_NAME': job_name,
    }
    if extra_env:
        env_map.update({str(k): str(v) for k, v in extra_env.items()})

    t0 = time.perf_counter()
    job = api.run_job(
        image=DEFAULT_IMAGE,
        command=['bash', '-lc', bash_cmd],
        flavor=flavor,
        timeout=timeout,
        scheduling_timeout=scheduling_timeout,
        env=env_map,
        secrets={'HF_TOKEN': tok},
    )
    print(f'[HF Job Launched] id={job.id} flavor={flavor} timeout={timeout} script={script_rel_path}', flush=True)
    return _wait_and_finalize_hf_job(
        api=api,
        job_id=job.id,
        stage=stage,
        job_name=job_name,
        flavor=flavor,
        marker=marker,
        poll_interval_s=poll_interval_s,
        launch_t0=t0,
    )
