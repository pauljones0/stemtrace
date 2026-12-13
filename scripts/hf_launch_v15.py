#!/usr/bin/env python3
"""HF Jobs orchestrator for stemtrace v3.0.0 (`v15`) with strict $10.00 Phase B2 cap."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import io
import json
import os
from pathlib import Path
import tarfile
import time
from typing import Any

from huggingface_hub import HfApi, hf_hub_download

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = Path('/home/paul/.t3/scratch/2026-11-17-see-how-this-was-looking-291e2720/outputs/v3_planning')
LEDGER_PATH = OUT_DIR / 'v3_compute_ledger.json'
HF_REPO_ID = 'pauljones0/sylva-omni-v14-private'
DEFAULT_IMAGE = 'pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel'
PHASE_B2_CAP_USD = 10.50

HF_FLAVOR_HOURLY_USD: dict[str, float] = {
    'a100-large': 2.50,
    'h200': 5.00,
    'l40sx1': 1.80,
}
BLOCKED_FLAVORS = {'rtx-pro-6000', 'rtx-pro-6000x2', 'rtx-pro-6000x4', 'rtx-pro-6000x8'}

JOB_SCRIPTS: dict[str, str] = {
    'teacher': 'scripts/hf_train_v15_teacher.py',
    'distill': 'scripts/hf_distill_v15_lite.py',
}


def load_hf_token() -> str:
    env_p = Path.home() / '.config' / 'stemtrace' / '.env'
    if env_p.exists():
        for raw in env_p.read_text(encoding='utf-8').splitlines():
            line = raw.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            k, v = line.split('=', 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k == 'HF_TOKEN' and v and 'HF_TOKEN' not in os.environ:
                os.environ['HF_TOKEN'] = v
    tok = os.environ.get('HF_TOKEN', '').strip()
    if not tok:
        raise RuntimeError('Missing HF_TOKEN in environment or ~/.config/stemtrace/.env')
    return tok


def validate_flavor(flavor: str) -> None:
    if flavor in BLOCKED_FLAVORS or 'rtx-pro-6000' in flavor:
        raise ValueError(f'BLOCKED HF flavor `{flavor}`: Blackwell sm_120 breaks spconv-cu124!')
    if flavor not in HF_FLAVOR_HOURLY_USD:
        raise ValueError(f'Flavor `{flavor}` not allowed: {sorted(HF_FLAVOR_HOURLY_USD)}')


def _init_or_load_ledger() -> dict[str, Any]:
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    if LEDGER_PATH.exists():
        data = json.loads(LEDGER_PATH.read_text(encoding='utf-8'))
        tot = round(float(data.get('total_usd', 0.0)), 4)
        rem = round(PHASE_B2_CAP_USD - tot, 4)
        if abs(float(data.get('cap_usd', 0.0)) - PHASE_B2_CAP_USD) > 1e-6 or abs(float(data.get('remaining_usd', -1.0)) - rem) > 1e-6:
            data['cap_usd'] = PHASE_B2_CAP_USD
            data['remaining_usd'] = rem
            tmp = LEDGER_PATH.with_suffix('.json.tmp')
            tmp.write_text(json.dumps(data, indent=2), encoding='utf-8')
            os.replace(tmp, LEDGER_PATH)
        return data
    data = {
        'phase': 'phase_b2_v15',
        'cap_usd': PHASE_B2_CAP_USD,
        'total_usd': 0.0,
        'remaining_usd': PHASE_B2_CAP_USD,
        'events': [],
        'updated_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    }
    tmp = LEDGER_PATH.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(data, indent=2), encoding='utf-8')
    os.replace(tmp, LEDGER_PATH)
    return data


def _assert_budget_available(est_max_usd: float) -> float:
    data = _init_or_load_ledger()
    rem = round(PHASE_B2_CAP_USD - float(data.get('total_usd', 0.0)), 4)
    if est_max_usd > rem + 1e-6:
        raise RuntimeError(
            f'BUDGET GUARD BLOCKED: requested est=${est_max_usd:.2f} > remaining=${rem:.2f} '
            f'(Phase B2 cap=${PHASE_B2_CAP_USD:.2f})'
        )
    return rem


def _record_cost_event(*, job_id: str, job_name: str, flavor: str, stage_status: str, active_sec: float, usd: float) -> None:
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    lock_p = LEDGER_PATH.with_suffix('.json.lock')
    with lock_p.open('a+', encoding='utf-8') as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            data = _init_or_load_ledger()
            if any(ev.get('job_id') == job_id for ev in data.get('events', [])):
                return
            ev = {
                'timestamp_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                'job_id': job_id,
                'job_name': job_name,
                'flavor': flavor,
                'stage_status': stage_status,
                'active_sec': round(float(active_sec), 1),
                'usd': round(float(usd), 4),
            }
            data.setdefault('events', []).append(ev)
            tot = round(sum(float(x['usd']) for x in data['events']), 4)
            data['cap_usd'] = PHASE_B2_CAP_USD
            data['total_usd'] = tot
            data['remaining_usd'] = round(PHASE_B2_CAP_USD - tot, 4)
            data['updated_at_utc'] = ev['timestamp_utc']
            tmp = LEDGER_PATH.with_suffix('.json.tmp')
            tmp.write_text(json.dumps(data, indent=2), encoding='utf-8')
            os.replace(tmp, LEDGER_PATH)
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def upload_v15_code_bundle(api: HfApi) -> str:
    """Package ONLY `stemtrace/` and `scripts/` source (zero binaries/secrets) into `code_bundle/v15_src.tar.gz`."""
    buf = io.BytesIO()
    n_files = 0
    skip_exts = {'.onnx', '.pt', '.pth', '.pyc', '.npz', '.laz', '.las', '.zip'}
    with tarfile.open(fileobj=buf, mode='w:gz') as tf:
        for top in ('stemtrace', 'scripts'):
            base = REPO_ROOT / top
            if not base.exists():
                continue
            for p in sorted(base.rglob('*')):
                if not p.is_file():
                    continue
                if '__pycache__' in p.parts or '.env' in p.name or 'secret' in p.name.lower():
                    continue
                if p.suffix.lower() in skip_exts or p.suffix not in ('.py', '.c', '.h', '.toml', '.json', '.md'):
                    continue
                if p.stat().st_size > 2_000_000:
                    continue
                tf.add(p, arcname=p.relative_to(REPO_ROOT).as_posix())
                n_files += 1
    buf.seek(0)
    api.upload_file(
        path_or_fileobj=buf,
        path_in_repo='code_bundle/v15_src.tar.gz',
        repo_id=HF_REPO_ID,
        repo_type='dataset',
        commit_message='Upload v15 source code bundle',
    )
    print(f'[HF CodeBundle] Uploaded {n_files} files -> {HF_REPO_ID}/code_bundle/v15_src.tar.gz', flush=True)
    return 'code_bundle/v15_src.tar.gz'


def extract_json_marker(logs_text: str, marker: str = '===RESULT_JSON') -> dict[str, Any] | None:
    b_tag, e_tag = f'{marker}_BEGIN===', f'{marker}_END==='
    i0 = logs_text.rfind(b_tag)
    if i0 < 0:
        return None
    i1 = logs_text.find(e_tag, i0 + len(b_tag))
    if i1 < 0:
        return None
    raw = logs_text[i0 + len(b_tag):i1].strip()
    for cand in (raw, raw.replace('\r', '').replace('\n', '')):
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            continue
    return None


def wait_and_finalize(
    *,
    api: HfApi,
    tok: str,
    job_id: str,
    job_kind: str,
    flavor: str,
    launch_t0: float | None,
    poll_interval_s: float = 30.0,
) -> dict[str, Any]:
    obs_t0 = time.perf_counter()
    run_started_t: float | None = obs_t0 if launch_t0 is None else None
    last_stage = ''
    last_hb = obs_t0
    errs = 0

    while True:
        try:
            info = api.inspect_job(job_id=job_id)
            errs = 0
        except Exception as exc:
            errs += 1
            print(f'[HF Job {job_id}] inspect warn ({errs}/12): {exc}', flush=True)
            if errs >= 12:
                raise
            time.sleep(poll_interval_s)
            continue

        st = str(getattr(getattr(info, 'status', None), 'stage', 'UNKNOWN')).upper()
        now = time.perf_counter()
        if st == 'RUNNING' and run_started_t is None:
            run_started_t = now
            last_hb = now
        if st != last_stage:
            ref_t = launch_t0 if launch_t0 is not None else obs_t0
            print(f'[HF Job {job_id}] stage -> {st} ({now - ref_t:.1f}s)', flush=True)
            last_stage = st
        elif st == 'RUNNING' and run_started_t is not None and (now - last_hb) >= 180.0:
            est_u = HF_FLAVOR_HOURLY_USD[flavor] * ((now - run_started_t) / 3600.0)
            print(f'[HF Job {job_id}] RUNNING | active={(now - run_started_t)/60.0:.1f}m | est=${est_u:.2f}', flush=True)
            last_hb = now

        if any(t in st for t in ('COMPLETED', 'ERROR', 'FAILED', 'CANCELED', 'CANCELLED', 'TIMED_OUT')):
            fin_info = info
            break
        time.sleep(poll_interval_s)

    logs_lines: list[str] = []
    for att in range(4):
        try:
            logs_lines = list(api.fetch_job_logs(job_id=job_id))
            break
        except Exception as exc:
            print(f'[HF Job {job_id}] fetch_job_logs retry {att+1}/4: {exc}', flush=True)
            time.sleep(3.0)
    logs_text = '\n'.join(logs_lines)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_p = OUT_DIR / f'b2_{job_kind}_job.log'
    log_p.write_text(logs_text, encoding='utf-8')

    if launch_t0 is not None and run_started_t is not None:
        active_s = time.perf_counter() - run_started_t
    else:
        c_at = getattr(fin_info, 'created_at', None)
        if c_at is not None:
            c_dt = c_at if c_at.tzinfo is not None else c_at.replace(tzinfo=timezone.utc)
            active_s = max(0.0, (datetime.now(timezone.utc) - c_dt).total_seconds() - 60.0)
        else:
            active_s = 0.0
    usd = HF_FLAVOR_HOURLY_USD[flavor] * (active_s / 3600.0)
    _record_cost_event(
        job_id=job_id,
        job_name=f'v15_b2_{job_kind}',
        flavor=flavor,
        stage_status=last_stage,
        active_sec=active_s,
        usd=usd,
    )

    if 'COMPLETED' not in last_stage:
        tail = '\n'.join(logs_lines[-80:])
        raise RuntimeError(f'HF Job {job_id} ended in {last_stage}. Tail:\n{tail}')

    parsed = extract_json_marker(logs_text)
    eval_hub_name = f'outputs_v15/b2_{job_kind}_eval.json'
    eval_loc = OUT_DIR / f'b2_{job_kind}_eval.json'
    try:
        dl_p = hf_hub_download(HF_REPO_ID, eval_hub_name, repo_type='dataset', token=tok)
        eval_loc.write_text(Path(dl_p).read_text(encoding='utf-8'), encoding='utf-8')
        print(f'[Downloaded Eval] {eval_hub_name} -> {eval_loc}', flush=True)
    except Exception as exc:
        if parsed is not None:
            eval_loc.write_text(json.dumps(parsed, indent=2), encoding='utf-8')
        print(f'[Eval Hub note] {exc}', flush=True)

    summary = {
        'job_id': job_id,
        'flavor': flavor,
        'stage_status': last_stage,
        'active_sec': round(active_s, 1),
        'gpu_usd': round(usd, 4),
        'log_path': str(log_p),
        'eval_path': str(eval_loc),
        'result': parsed,
    }
    print(f'[HF Job Complete] id={job_id} status={last_stage} active={active_s:.1f}s usd=${usd:.4f}', flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--job', choices=sorted(JOB_SCRIPTS.keys()), default='teacher')
    ap.add_argument('--flavor', default='a100-large')
    ap.add_argument('--timeout', default='2h')
    ap.add_argument('--max-usd', type=float, default=4.50)
    ap.add_argument('--reattach', default='')
    ap.add_argument('--no-sync', action='store_true')
    ap.add_argument('--poll-s', type=float, default=30.0)
    args = ap.parse_args()

    validate_flavor(args.flavor)
    tok = load_hf_token()
    api = HfApi(token=tok)

    if args.reattach:
        wait_and_finalize(
            api=api,
            tok=tok,
            job_id=args.reattach,
            job_kind=args.job,
            flavor=args.flavor,
            launch_t0=None,
            poll_interval_s=args.poll_s,
        )
        return

    rem = _assert_budget_available(args.max_usd)
    print(f'[Budget Guard] Phase B2 remaining=${rem:.2f}, max-usd=${args.max_usd:.2f}', flush=True)

    if not args.no_sync:
        upload_v15_code_bundle(api)

    rate = HF_FLAVOR_HOURLY_USD[args.flavor]
    internal_cap = max(0.15, float(args.max_usd) - 0.08)
    script_rel = JOB_SCRIPTS[args.job]
    spconv_pkg = '"spconv-cu124" ' if args.job == 'teacher' else ''
    pkgs = (
        f'{spconv_pkg}"huggingface_hub>=0.34.0" "hf_transfer" '
        '"onnx>=1.16.0" "onnxscript" "onnxruntime>=1.19.0" "scipy" "laspy" "lazrs" "requests"'
    )
    bash_cmd = (
        'set -euo pipefail\n'
        'export HF_HUB_ENABLE_HF_TRANSFER=1\n'
        'export PYTHONPATH=/workspace:/workspace/scripts\n'
        'mkdir -p /workspace && cd /workspace\n'
        f'pip install -q {pkgs}\n'
        'python3 -c "'
        'import os, tarfile; from huggingface_hub import hf_hub_download; '
        f"p = hf_hub_download(repo_id='{HF_REPO_ID}', filename='code_bundle/v15_src.tar.gz', repo_type='dataset', token=os.environ['HF_TOKEN']); "
        'tarfile.open(p, \'r:gz\').extractall(\'/workspace\')"\n'
        f'python3 -u /workspace/{script_rel} --max-budget-usd {internal_cap:.2f} --hourly-usd {rate:.2f}\n'
    )
    env_map = {
        'HF_HUB_ENABLE_HF_TRANSFER': '1',
        'HF_V15_REPO': HF_REPO_ID,
        'STEMTRACE_JOB_NAME': f'v15_b2_{args.job}',
    }

    t0 = time.perf_counter()
    job = api.run_job(
        image=DEFAULT_IMAGE,
        command=['bash', '-lc', bash_cmd],
        flavor=args.flavor,
        timeout=args.timeout,
        scheduling_timeout='45m',
        env=env_map,
        secrets={'HF_TOKEN': tok},
    )
    print(f'[HF Job Launched] id={job.id} job={args.job} flavor={args.flavor} timeout={args.timeout}', flush=True)
    wait_and_finalize(
        api=api,
        tok=tok,
        job_id=job.id,
        job_kind=args.job,
        flavor=args.flavor,
        launch_t0=t0,
        poll_interval_s=args.poll_s,
    )


if __name__ == '__main__':
    main()
