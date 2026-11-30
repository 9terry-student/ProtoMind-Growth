"""Audit four delivered SRPD V3 archives. Never launches a model or an official runner."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import hmac
import importlib.util
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import sys
import tempfile
import time
import zipfile
import ast
import base64

PREFIX = 'SRPD_V3_MIXED_'
PLAN = 'SRPD_SPLIT_PLAN.json'
RUNNER = 'SRPD_V3_SPLIT_RUNNER_MIXED.py'
WRAPPER = 'SRPD_KAGGLE_SPLIT_MIXED_SPAWN_FIX_ONE_CELL.py'
PACKAGE = 'SRPD_EXECUTION_PACKAGE_V3.zip'
R41 = 'PM_ASTRA_NEXT_REV4_R41_DEV_RESULTS.zip'
PIN = {
    PLAN: 'd1773fe28bf0e5154b1be7e88c209dc9533cd7191a976f2af345824dfb4ed2d2',
    RUNNER: '497722d0607bbc11e5ad9f62f3f5bc280272f40cb3283ab347d9c03d1ff84103',
    WRAPPER: '5fe2d4e90fc7a0bd9e5d172af832a3fb3587a0771891c3c9f1c8f6bf41d04578',
    PACKAGE: '12949f26247f4da736e8acd2b702b9fa560f1a7a97b4be34820927c8b1c06690',
    R41: '0c804b79adcb8c2dd7e6095084ea2c9a7e3724f8aaafbaeea88c8a80ec65d70e',
}
DIGEST = '8d99af53f1a173cc0eda8444b6cdc3bed2f4d24858af53daa49ee590d7e7a948'
ARCHIVES = {
    'BASE28': ('SRPD_KAGGLE_BASE28.zip', '1dwAyRJ6wKcbrwkgJewoXg2fRWkAYBij6', 3030404274),
    'KAGGLE': ('SRPD_KAGGLE_DELTA.zip', '12j21K2nyALYuG_CM2Cj17DA9ptMZzl5A', 2165363703),
    'COLAB1': ('SRPD_COLAB1_DELTA.zip', '1QWlR_D6hsyeuNlOTLFR3n_T3dP-HIt5O', 866513388),
    'COLAB2': ('SRPD_COLAB2_DELTA.zip', '1E5kKeyPSVLwHVxrJgBtAyUCD4jI-Zmvf', 866337321),
}
REQUIRED = {'STARTED_ENV.json', 'VERIFIED_ENV.json', 'ENV_RESULT.json', 'ledger.jsonl',
            'ledger.jsonl.head', 'oracle_access.jsonl', 'store.npz', 'store.npz.json', 'world_journal.jsonl'}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8', newline='\n')


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def sha_file(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_frozen(package):
    sys.dont_write_bytecode = True
    os.environ['SRPD_PKG'] = str(package)
    sys.path.insert(0, str(package / 'srpd'))
    import srpd_kaggle_runner as V2
    V2.env_setup()


def extract_archive(item):
    archive, dst, drive_id, size = item
    started, cpu = time.monotonic(), time.process_time()
    if not archive.is_file():
        return dict(filename=archive.name, drive_id=drive_id, status='MISSING_ARCHIVE', members=[])
    size_actual = archive.stat().st_size
    sha = sha_file(archive)
    with zipfile.ZipFile(archive) as source:
        infos = source.infolist()
        names = [i.filename for i in infos]
        duplicates = [name for name, n in Counter(n.casefold() for n in names).items() if n > 1]
        need(not duplicates, f'{archive.name}: duplicate ZIP paths')
        need(size_actual == size, f'{archive.name}: Drive size mismatch')
        for info in infos:
            name = info.filename
            path = PurePosixPath(name)
            need(not path.is_absolute() and not any(part in ('..', '.') for part in name.split('/'))
                 and not re.search(r'[:\\]', name) and not stat.S_ISLNK(info.external_attr >> 16)
                 and path.name != 'ledger.key' and not info.is_dir(), f'{archive.name}: unsafe or private ZIP member')
            target = dst.joinpath(*path.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open(info) as stream, target.open('xb') as output:
                # ZIP checks the uncompressed CRC on the final read.
                shutil.copyfileobj(stream, output, length=1024 * 1024)
        inventory = [dict(path=i.filename, size=i.file_size, compressed=i.compress_size,
                          crc32=f'{i.CRC:08x}') for i in infos]
    return dict(filename=archive.name, drive_id=drive_id, bytes=size_actual, sha256=sha,
                status='CRC_PASS', duplicate_member_paths=duplicates, members=inventory,
                cpu_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-started)


def duplicate_payloads(archives, work):
    candidates = defaultdict(list)
    for role, archive in archives.items():
        for member in archive['members']:
            candidates[member['size'], member['crc32']].append((role, member['path']))
    result = []
    for entries in candidates.values():
        if len(entries) < 2:
            continue
        groups = defaultdict(list)
        for role, path in entries:
            groups[sha_file(work/role/path)].append([archives[role]['filename'], path])
        result.extend(dict(sha256=digest, members=members) for digest, members in groups.items() if len(members)>1)
    return result


def authenticate(inputs, package):
    import srpd_v3_gate as G
    import srpd_kaggle_runner as V2

    pins = {name: sha_file(inputs / name) for name in PIN}
    need(pins == PIN, 'pinned transport or source hash mismatch')
    manifest = G.verify_package(DIGEST)
    r41_source = V2.verify_r41_source(inputs / R41)
    need(r41_source['passed'], 'R41 source parity failure')
    with zipfile.ZipFile(inputs / PACKAGE) as z:
        need(z.testzip() is None, 'frozen package CRC failure')
    tree = ast.parse((inputs / WRAPPER).read_bytes())
    literals = {node.targets[0].id: ast.literal_eval(node.value) for node in tree.body
                if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in ('SPLIT_ASSETS', 'SPLIT_ASSET_SHA')}
    with tempfile.TemporaryDirectory() as tmp:
        temp = Path(tmp)
        for name, encoded in literals['SPLIT_ASSETS'].items():
            need(Path(name).name == name, 'unsafe embedded asset name')
            data = base64.b64decode(encoded, validate=True)
            need(sha_bytes(data) == literals['SPLIT_ASSET_SHA'][name], 'embedded asset hash mismatch')
            (temp / name).write_bytes(data)
        need(sha_file(temp / 'split_runner.py') == PIN[RUNNER], 'runner payload differs in SPAWN_FIX')
        approval = inputs / 'SRPD_OFFICIAL_APPROVAL.json'
        approval_sha = sha_file(approval)
        G.check_qualify_approval(inputs / 'SRPD_QUALIFY_APPROVAL.json')
        a = read(approval)
        files = list(temp.iterdir())
        by_sha = {sha_file(p): p for p in files}
        auth = G.authorize(dict(approval=approval, qualify_approval=inputs/'SRPD_QUALIFY_APPROVAL.json',
                                inheritance=by_sha[a['qualification_inheritance_sha256']],
                                audit=by_sha[a['independent_audit_sha256']]), approval_sha, manifest, G.FP)
        q = G.validate_q_body(G.pinned_json(by_sha[G.QFILE], G.QFILE))
        spec = importlib.util.spec_from_file_location('audit_frozen_split_runner', inputs / RUNNER)
        split = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(split)
        from types import SimpleNamespace
        plan, jobs = split.load_plan(SimpleNamespace(inputs=[str(inputs)], plan_sha=PIN[PLAN], approval_sha=approval_sha), auth, q)
    return plan, jobs, dict(pins=pins, approval_sha256=approval_sha, registered_files=len(manifest['files']),
                            registered_files_digest=DIGEST, qualification_checks=len(q['checks']),
                            qualification_sha256=G.QFILE, r41_source=r41_source,
                            stats_sha256=manifest['files']['srpd/srpd_stats.py'],
                            afrozen_sha256=manifest['files']['data/afrozen/A_FROZEN_FULLFIT_STATE.json'],
                            plan_and_roots_hmac_and_deterministic_derivation='PASS')


def inspect_run(work, expected, plan, receipts):
    import srpd_v3_gate as G
    budgets, fingerprints, references, issues = {}, {}, {}, {}
    for role in ARCHIVES:
        directory = work / role
        try:
            present = {p.name for p in (directory / 'envs').iterdir()}
            need(present <= set(expected[role]), f'{role}: foreign environment')
            fp = read(directory / 'RUNTIME_FINGERPRINT.json')
            identity = fp['identity']
            fp_hash = fp['identity_sha256']
            need(sha_bytes(json.dumps(identity, sort_keys=True, default=str).encode()) == fp_hash, 'fingerprint self-hash')
            need((fp_hash == G.FP) == (role in ('BASE28', 'KAGGLE')), 'unexpected runtime assignment')
            need(identity['torch_deterministic'] is True and identity['torch_threads'] == [1, 1], 'fingerprint determinism')
            budget = read(directory / 'BUDGET_USAGE.json')
            need(budget['active'] is False and budget['active_groups'] == [], 'budget remained active')
            if role == 'BASE28':
                rec = read(directory / 'RUN_RECORD.json')
                need(sha_file(directory / 'RUN_RECORD.json') == plan['base_run_sha256'] and
                     sha_file(directory / 'BUDGET_USAGE.json') == plan['base_budget_sha256'] and
                     rec['budget'] == budget == plan['base_budget'], 'base budget/run binding')
                need(read(directory / 'ENV_ROOTS.json') == plan['root_record'] and
                     read(directory / 'SHARD_PLAN.json') == plan['base_shard_plan'] and
                     rec['binding'] == budget['binding'] == plan['binding'] and rec['runtime'] == 'MATCH' and rec['worker_identity_sha256'] == fp_hash,
                     'base run roots/shard/runtime binding')
                need(rec['reason'] == 'SESSION_INTERRUPTED' and rec['counters']['environments_started'] == len(plan['base_started'])
                     and rec['counters']['environments_verified'] == len(plan['base_completed']), 'base run counters')
                ref = plan['base_completed']
            else:
                rec = read(directory / 'BRANCH_RECORD.json')
                lo, hi = plan['budgets'][role]['range']
                selected = receipts['tags'][lo:hi]
                prior = {tag: v for tag, v in plan['base_completed'].items() if tag in selected}
                need(rec['selected'] == selected and len(rec['started']) == len(set(rec['started'])) and
                     set(rec['started']) == set(rec['verified']) == set(selected), 'branch allocation or completion')
                need(rec['schema'] == 'SRPD-V3-SPLIT-RESULT-1' and rec['role'] == role and
                     rec['split_plan_sha256'] == PIN[PLAN] and rec['binding'] == plan['binding'] and
                     rec['budget'] == budget and rec['runtime'] == fp_hash and rec['source_sha256'] == PIN[R41] and
                     rec['status'] == 'BRANCH_COMPLETE' and rec['reason'] is None, 'branch status/budget/runtime binding')
                need(rec['runtime_policy'] == plan['runtime_policy'] and rec['scientific_status'] == 'NOT_EVALUATED' and
                     rec['cross_runtime_numeric_qualification'] == 'NOT_EXECUTED' and
                     rec['runtime_matches_original'] == (role == 'KAGGLE') and
                     rec['original_single_runtime_contract_deviation'] == (role != 'KAGGLE'), 'branch runtime policy')
                need(budget['binding'] == dict(original=plan['binding'], split_plan_sha256=PIN[PLAN], role=role,
                                               actual_runtime_identity=fp_hash, runtime_policy=plan['runtime_policy']), 'meter binding')
                need(all(rec['verified'].get(tag) == v for tag, v in prior.items()), 'base markers changed on resumed branch')
                limits = plan['budgets'][role]
                need(budget['workers'] == limits['workers'] and all(budget['limits'][k] == limits[k]
                     for k in ('cpu_seconds', 'wall_seconds')), 'branch budget limits')
                ref = {tag: v for tag, v in rec['verified'].items() if tag not in prior}
            need(set(ref) == set(expected[role]), 'reference inventory mismatch')
            references[role], budgets[role], fingerprints[role] = ref, budget, fp
        except (OSError, KeyError, ValueError) as exc:
            issues[role] = str(exc)
    return references, budgets, fingerprints, issues


def trace(wd, env, cfg, private_key):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from sr_online2 import Ledger
    import srpd_common as C
    import srpd_exec as E
    import srpd_evaluator as evaluator
    ledger = Ledger(wd / 'ledger.jsonl', private_key or b'verify-only')
    events = ledger.events
    genesis = events[0]['body']['payload']
    init = genesis['init']
    tag = cfg['env_tag']
    expected_key = hashlib.sha256((cfg['world_key_seed'] + '|' + tag).encode()).digest()
    pk = Ed25519PrivateKey.from_private_bytes(expected_key).public_key()
    need(pk.public_bytes_raw().hex() == init['world_public_key'], 'world key / approved namespace mismatch')
    need(genesis['a_frozen_sha256'] == env['a_frozen_sha256'] and init['control'] == C.CONTROL and
         init['candidates'] == list(C.CANDIDATES) and genesis['fixed_control'] == C.FIXED_CONTROL[cfg['family']] and
         genesis['labels'] == cfg['labels'] and env['tier'] == cfg['labels']['tier'], 'control/selector genesis mismatch')
    schedule = E.schedule(cfg['gs'], cfg['laws'], cfg['ranges'])
    need(len(schedule) == genesis['n_schedule'] and C.sha(schedule) == genesis['schedule_sha256'], 'schedule binding')
    need(sha_file(Path(evaluator.__file__)) == env['evaluator_sha256'] and
         events[-1]['body']['payload']['evaluator'] == 'GL256', 'evaluator identity')
    rows = {r['token']: r for r in env['rows']}
    need(len(rows) == len(env['rows']), 'duplicate evaluator row')
    stages = ('UPDATE', 'DECISION', 'TEST')
    stage = stages[0]
    state = None
    pending = None
    commits = {}
    n = Counter()
    occupancy = Counter()
    for record in events[1:]:
        b = record['body']
        p = b['payload']
        kind = b['type']
        if kind == 'commit':
            token = p['token']
            pred = p['prediction']
            views = p['views']
            query = views['query']
            g, bin_ = pred['g'], pred['bin']
            need(pending is None and token == C.token(tag, len(commits)) and p['round'] == len(commits)
                 and p['stage'] == pred['stage'] == stage and n[stage] < env['counts'][stage], 'commit chronology')
            need(set(query) == E.QUERY_KEYS and E.query_hash(query) == pred['qh'] and str(query['g']) == g
                 and (stage, query['g'], query['law_slot'], query['grid']) == tuple(schedule[len(commits)])
                 and query['nu'] == p['nu'] and
                 views['views_sha256'] == pred['views_sha256'], 'masked-query boundary')
            ticket = views['ticket']
            need(ticket['body'] == dict(token=token, qh=pred['qh'], env_tag=tag, stage=stage, round=p['round']), 'ticket binding')
            pk.verify(bytes.fromhex(ticket['sig']), C.canon(ticket['body']))
            need(len(views['a_frozen']) == len(cfg['models'])*len(C.STEPS), 'A frozen forecast missing')
            if stage != 'UPDATE':
                row = rows.pop(token)
                need(pred['state_sha256'] == state and row['stage'] == stage and row['g'] == g and row['bin'] == bin_ and
                     row['grid'] == query['grid'] and row['law_slot'] == query['law_slot'] and row['nu'] == p['nu'], 'frozen decision or row mismatch')
                num = row['num']
                fixed = 'Mix' if cfg['family'] == 'W1' else 'K2'
                need(row['den'] > 0 and all(math.isfinite(v) and v >= 0 for v in num.values()) and
                     num['Fixed'] == num[fixed] and num['Shadow'] == num['BL1'] and
                     num['Sham'] == num[env['sham'][g][bin_]['reuse']], 'scoring or fixed-control mismatch')
                for arm in ('B', 'Shadow', 'noCV'):
                    d = env['frozen'][arm][g][bin_]['decision']
                    need(pred['decision'][arm] == d and row['reuse'][arm] == d['reuse'] and num[arm] == num[d['reuse']],
                         'policy changed after UPDATE or scoring mismatch')
            else:
                need(token not in rows and all(d == dict(state='DEFER', reuse=C.CONTROL, cause='UPDATE_STAGE')
                     for d in pred['decision'].values()), 'UPDATE policy is not pre-freeze')
                occupancy[g, bin_] += 1
            commits[token] = record
            pending = token
        elif kind == 'fact':
            token = p['token']
            need(token == pending, 'fact chronology')
            commit = commits[token]
            c = commit['body']['payload']
            fact = p['fact']['body']
            need(fact['commit'] == commit['sha256'] and fact['pred_sha256'] == C.sha(c['prediction']) and
                 fact['stage'] == stage and fact['round'] == c['round'] and fact['qh'] == c['prediction']['qh'] and
                 fact['nu'] == c['nu'], 'fact/forecast digest binding')
            n[stage] += 1
            pending = None
        elif kind == 'stage_lock':
            need(pending is None and n[stage] == env['counts'][stage] and stages[stages.index(stage)+1] == p['stage']
                 and p['frozen'] == env['frozen'], 'stage lock/frozen state mismatch')
            stage = p['stage']
            state = p['state_sha256']
            if stage == 'DECISION':
                need(p['sham'] == env['sham'], 'Sham lock differs')
        elif kind == 'test_sealed':
            need(not rows and pending is None and n == env['counts'] and p['n_test'] == env['counts']['TEST']
                 and stage == 'TEST', 'early TEST seal or unbound evaluator rows')
        else:
            need(kind == 'evaluation' and record is events[-1], 'unexpected ledger event')
    for g, bins in env['frozen']['Shadow'].items():
        for b, shadow in bins.items():
            need(shadow['n'] == 0 and shadow['decision'] == dict(state='DEFER', reuse=C.CONTROL, cause='INSUFFICIENT_EVIDENCE'), 'Shadow frozen state')
            for arm in ('B', 'noCV'):
                need(len(env['evidence'][arm][g][b]) == occupancy[g, b], 'UPDATE evidence count by bin')
    issues = []
    receipt_count = 0
    with (wd / 'world_journal.jsonl').open(encoding='utf-8') as journal:
        header = json.loads(next(journal))
        need(bytes.fromhex(header['sk']) == expected_key, 'world journal key binding')
        for line in journal:
            e = json.loads(line)
            if e['t'] == 'issue':
                p = commits[e['tok']]['body']['payload']
                q = p['views']['query']
                ep = e['ep']
                eid = f"{cfg['family']}|{cfg['root']}|{q['g']}|{900000 + q['law_slot']}|{q['grid']}"
                need(ep['eid'] == eid and ep['stage'] == p['stage'] and ep['round'] == p['round'] and
                     ep['qh'] == p['prediction']['qh'], 'world issue / physical experience identity')
                issues.append(dict(token=e['tok'], episode_id=eid, stage=ep['stage'], qh=ep['qh']))
            elif e['t'] == 'reveal' and private_key is not None:
                expected = ledger.receipt_for(commits[e['tok']])
                need(hmac.compare_digest(expected['mac'], e['mac']), 'private receipt HMAC mismatch')
                receipt_count += 1
    need(len({x['episode_id'] for x in issues}) == len(issues) == len(commits) and
         C.sha(sorted(issues, key=lambda x: x['token'])) == events[-2]['body']['payload']['episodes_sha256'], 'sealed world transcript mismatch')
    return receipt_count


def audit_env(item):
    job, role, wd, reference, approval_sha, key_dir, output = item
    import srpd_v3_execution as X
    import srpd_common as C
    import srpd_stats as S
    started, cpu = time.monotonic(), time.process_time()
    tag = X.job_tag(job)
    row = dict(env_tag=tag, family=job[0], root=job[1], archive_role=role, started=wd.is_dir())
    if not wd.exists():
        return dict(row, status='MISSING')
    try:
        file_names = {p.name for p in wd.iterdir()}
        missing = REQUIRED - file_names
        need(not missing, 'missing required files: '+', '.join(sorted(missing)))
        row['failure_records'] = [dict(name=p.name, sha256=sha_file(p), last_line=p.read_text(encoding='utf-8').splitlines()[-1])
                                  for p in sorted(wd.glob('FAILURE_*.txt'))]
        ck, mk = wd / 'ENV_RESULT.json', wd / 'VERIFIED_ENV.json'
        row.update(marker_sha256=sha_file(mk), checkpoint_sha256=sha_file(ck))
        need(all(row[k] == reference[k] for k in ('marker_sha256','checkpoint_sha256')), 'checkpoint or marker SHA differs from manifest')
        need(read(wd / 'STARTED_ENV.json') == dict(env_tag=tag, approval_sha256=approval_sha, unique_probe_slots_reserved=6144), 'STARTED_ENV reservation')
        cfg = X.config(job, wd / 'store.npz', approval_sha)
        env = X.verify_complete(wd, cfg)
        receipt_key_path = key_dir / tag / 'ledger.key' if key_dir else None
        private_key = receipt_key_path.read_bytes() if receipt_key_path and receipt_key_path.is_file() else None
        need(private_key is None or len(private_key) == 32, 'invalid private ledger key length')
        receipt_count = trace(wd, env, cfg, private_key)
        side = read(wd / 'store.npz.json')
        need(side['env_tag'] == tag and side['family'] == job[0] and side['models'] == list(map(str, C.MODEL_ROOTS))
             and side['n_queries'] == 6144, 'Store sidecar namespace or design')
        comp = S.completeness([env])
        need(comp['complete'], 'missing required TEST arm')
        summary = read(mk)
        row.update(status='VALID', test_arms='|'.join(S.POLICIES), test_rows=env['counts']['TEST'],
                   facts=summary['facts_per_stage'], ledger_head=summary['head'], records=summary['records'],
                   store_sha256=env['store_sha256'], journal=summary['journal'],
                   tail_recoveries=summary['tail_recoveries'], driver_seconds=env['seconds'],
                   receipt_hmac_verified=receipt_count, receipt_hmac_status='PASS' if private_key else 'PRIVATE_KEY_UNAVAILABLE')
        shutil.copyfile(ck, output / (tag + '.json'))
    except Exception as error:
        row.update(status='FAILED', error=f'{type(error).__name__}: {error}')
    row.update(audit_cpu_seconds=time.process_time()-cpu, audit_wall_seconds=time.monotonic()-started)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path)
    parser.add_argument('scratch', type=Path, help='new private directory for extracted evidence and validated checkpoint copies')
    parser.add_argument('output', type=Path, help='directory for JSON audits and CSV inventory')
    parser.add_argument('--keys', type=Path, help='optional private tree of <env_tag>/ledger.key (never exported)')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    t0, c0 = time.monotonic(), time.process_time()
    args.scratch.mkdir(parents=True)
    args.output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.inputs / PACKAGE) as z:
        need(sha_file(args.inputs / PACKAGE) == PIN[PACKAGE], 'untrusted frozen executable archive')
        z.extractall(args.scratch / 'package')
    package = (args.scratch/'package/SRPD_EXECUTION_PACKAGE_V3').resolve()
    load_frozen(package)
    plan, jobs, checks = authenticate(args.inputs, package)
    import srpd_v3_execution as X
    tags = [X.job_tag(j) for j in jobs]
    expected = {'BASE28': set(plan['base_completed'])}
    for role, limit in plan['budgets'].items():
        lo, hi = limit['range']
        expected[role] = set(tags[lo:hi]) - expected['BASE28']
    need(sum(map(len, expected.values())) == len(set(tags)) == 64, 'expected inventory is not 64 unique roots')
    validated = args.scratch / 'validated'
    validated.mkdir()
    work = args.scratch / 'archives'
    with ProcessPoolExecutor(max_workers=args.workers, initializer=load_frozen, initargs=(package,)) as pool:
        archives = dict(zip(ARCHIVES, pool.map(extract_archive, [
            (args.inputs / name, work / role, fid, size) for role, (name, fid, size) in ARCHIVES.items()])))
        checks['tags'] = tags
        refs, budgets, fps, issues = inspect_run(work, expected, plan, checks)
        task = []
        for job, tag in zip(jobs, tags):
            role = next(r for r, values in expected.items() if tag in values)
            task.append((job, role, work/role/'envs'/tag, refs.get(role, {}).get(tag, {}),
                         checks['approval_sha256'], args.keys, validated))
        rows = []
        for i, row in enumerate(pool.map(audit_env, task), 1):
            row.update(ordinal=i)
            rows.append(row)
            print(i, row['env_tag'], row['status'], row.get('error',''), flush=True)
    counts = Counter(r['status'] for r in rows)
    integrity = dict(status='PASS' if counts == {'VALID': 64} and not issues else 'ENGINEERING_HOLD',
                     sources=checks, archives=archives, duplicate_payloads=duplicate_payloads(archives, work),
                     branch_errors=issues, counts={k: counts[k] for k in ('VALID','MISSING','FAILED')}, environments=rows,
                     base_started=plan['base_started'], base_completed=sorted(expected['BASE28']),
                     runtime_policy=plan['runtime_policy'], new_experiment_runs=0,
                     offline_audit_cpu_seconds=time.process_time()-c0+sum(r.get('audit_cpu_seconds',0) for r in rows)
                        +sum(a.get('cpu_seconds',0) for a in archives.values()),
                     offline_audit_wall_seconds=time.monotonic()-t0)
    write(args.output/(PREFIX+'INTEGRITY.json'), integrity)
    write(args.scratch/'controls.json', dict(budgets=budgets, fingerprints=fps, limits=plan['budgets'], amendment=plan['amendment']))
    fields = ('ordinal','env_tag','family','root','archive_role','started','status','test_arms','test_rows','ledger_head',
              'records','checkpoint_sha256','marker_sha256','store_sha256','driver_seconds','receipt_hmac_status','error')
    with (args.output/(PREFIX+'ENVIRONMENT_INVENTORY.csv')).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    return int(integrity['status'] != 'PASS')


if __name__ == '__main__':
    raise SystemExit(main())
