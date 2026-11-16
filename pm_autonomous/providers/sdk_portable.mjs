// Portable decoupled Codex subscription SDK adapter candidate/replacement.
// NOT disguised as original Windows C:\pm-autonomous-research\providers\sdk.mjs.
// Fixes:
//  - Configurable PM_ROOT / CM_ROOT paths (works on Linux & Windows without hardcoded C:/ paths).
//  - Explicit contract-file pinning instead of wildcard *.mjs globbing inside ContraMamba folders.
//  - Clean quota vs ordinaryUsageAllowed vs spendControl reporting to Python classifier.

import { readFileSync, readdirSync, lstatSync, realpathSync, mkdirSync, existsSync, openSync, writeFileSync, fsyncSync, closeSync, renameSync } from 'node:fs';
import { resolve, dirname, join, relative, isAbsolute } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { createHash, randomUUID } from 'node:crypto';
import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline';

const PM_ROOT = process.env.PM_ROOT || resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');
const CM_ROOT = process.env.CM_ROOT || '';
const CM_RELEASE = process.env.CM_RELEASE_ROOT || (CM_ROOT ? join(dirname(CM_ROOT), 'bounded-executor-second-cycle-20261106-r1/release') : '');

const [op, arg] = process.argv.slice(2);
const sha = x => createHash('sha256').update(x).digest('hex');
const read = p => JSON.parse(readFileSync(p, 'utf8'));
const check = (v, s) => { if (!v) throw Error(s); };
const canon = x => Array.isArray(x)
  ? '[' + x.map(canon).join(',') + ']'
  : x && typeof x === 'object'
    ? '{' + Object.keys(x).sort().map(k => JSON.stringify(k) + ':' + canon(x[k])).join(',') + '}'
    : JSON.stringify(x);

function once(p, v) {
  const fd = openSync(p, 'wx');
  try { writeFileSync(fd, JSON.stringify(v) + '\n'); fsyncSync(fd); } finally { closeSync(fd); }
}

function pin(p, v, create) {
  if (existsSync(p)) check(canon(read(p)) === canon(v), 'PIN_DRIFT:' + p);
  else { check(create, 'PREFLIGHT_REQUIRED'); once(p, v); }
}

function persist(p, v) {
  check(!existsSync(p), 'RESULT_CONFLICT');
  const t = p + '.' + randomUUID() + '.pending';
  once(t, v);
  renameSync(t, p);
}

function eventLog(p, v) {
  const fd = openSync(p, 'a');
  try { writeFileSync(fd, JSON.stringify(v) + '\n'); fsyncSync(fd); } finally { closeSync(fd); }
}

function classifyFailureMessage(message, confirmed) {
  if (!confirmed) return 'UNKNOWN_OUTCOME';
  if (/ordinary.usage/i.test(message)) return 'ORDINARY_USAGE_DENIED';
  if (/spend.control|billing|402/i.test(message)) return 'PAID_GATE_BLOCKED';
  if (/usage limit|quota|limit reached|insufficient_quota|rate_limit_reached/i.test(message)) return 'CODEX_QUOTA';
  if (/429|rate.limit|temporar|500|502|503|504|ECONN/i.test(message)) return 'TRANSIENT_FAILURE';
  return 'PROVIDER_FAILURE';
}

async function queryLimits(resources, env, argsFn, cwd) {
  const child = spawn(resources.nativeCli, [...argsFn(), 'app-server'], { env, cwd, windowsHide: true, stdio: ['pipe', 'pipe', 'pipe'] });
  child.stderr.resume();
  const lines = createInterface({ input: child.stdout });
  const pending = new Map();
  let serial = 0;
  const fail = e => { for (const p of pending.values()) p.reject(Error(e)); pending.clear(); };
  child.on('error', () => fail('QUOTA_PROCESS'));
  child.on('exit', () => fail('QUOTA_EXIT'));
  child.stdin.on('error', () => fail('QUOTA_PIPE'));
  lines.on('line', l => {
    try {
      const m = JSON.parse(l), p = pending.get(m.id);
      if (!p) return;
      pending.delete(m.id);
      m.error ? p.reject(Error('QUOTA_RPC:' + p.method + ':' + m.error.code)) : p.resolve(m.result);
    } catch { fail('QUOTA_JSON'); }
  });
  const send = x => child.stdin.write(JSON.stringify(x) + '\n');
  const rpc = (method, params) => new Promise((resolve, reject) => {
    const id = ++serial;
    pending.set(id, { resolve, reject, method });
    send({ id, method, ...(params === undefined ? {} : { params }) });
  });
  const timer = setTimeout(() => fail('QUOTA_TIMEOUT'), 20000);
  try {
    await rpc('initialize', { clientInfo: { name: 'pm_resource_observer', version: '2' } });
    send({ method: 'initialized' });
    const a = await rpc('account/read', { refreshToken: false });
    check(a.account?.type === 'chatgpt', 'SUBSCRIPTION_REQUIRED');
    return { source: 'codex_app_server:account/rateLimits/read', observed_at: new Date().toISOString(), limits: await rpc('account/rateLimits/read'), new_sdk_calls: 0 };
  } finally { clearTimeout(timer); lines.close(); child.kill(); }
}

async function main() {
  check(['preflight', 'quota', 'turn'].includes(op) && arg, 'USAGE');
  const job = resolve(arg), root = resolve(PM_ROOT), rel = relative(root, job);
  check(rel && !rel.startsWith('..') && !isAbsolute(rel), 'PM_JOB_REQUIRED');
  mkdirSync(job, { recursive: true });
  for (let p = job; ; p = dirname(p)) {
    check(!lstatSync(p).isSymbolicLink() && resolve(realpathSync(p)).toLowerCase() === p.toLowerCase(), 'PATH_REDIRECT');
    if (p.toLowerCase() === root.toLowerCase()) break;
    check(dirname(p) !== p, 'PATH_ROOT');
  }
  check(CM_ROOT && CM_RELEASE, 'CM_PROVIDER_PATHS_REQUIRED_FOR_CODEX_SDK');

  // Pin ONLY declared contract files (never wildcard *.mjs test files).
  const declaredFiles = [
    fileURLToPath(import.meta.url),
    join(CM_ROOT, 'runtime_policy.mjs'),
    join(CM_ROOT, 'loop_sdk.mjs'),
    join(CM_RELEASE, 'dispatch.mjs'),
  ];
  const sources = Object.fromEntries(declaredFiles.sort().map(p => [p.replaceAll('\\', '/'), sha(readFileSync(p))]));
  pin(join(root, 'state/PM_SDK_SOURCE_PINS.json'), sources, op === 'preflight');
  pin(join(job, 'SOURCE_PINS.json'), sources, op === 'preflight');

  const policy = await import(pathToFileURL(join(CM_ROOT, 'runtime_policy.mjs')).href);
  const { resolveRuntime } = await import(pathToFileURL(join(CM_ROOT, 'loop_sdk.mjs')).href);
  const { safeEnv } = await import(pathToFileURL(join(CM_RELEASE, 'dispatch.mjs')).href);

  const resources = resolveRuntime(), env = safeEnv(), sandbox = join(job, 'sandbox');
  mkdirSync(sandbox, { recursive: true });
  check(readdirSync(sandbox).length === 0, 'EMPTY_SANDBOX_REQUIRED');
  const requestPath = join(job, 'REQUEST.json'), request = existsSync(requestPath) ? read(requestPath) : null;
  const schema = request?.output_schema || { type: 'object', properties: {}, required: [], additionalProperties: false };
  const pp = join(job, 'PM_RUNTIME_PIN.json');
  const observed = await policy.observeRuntime(resources, sandbox, schema, existsSync(pp) ? read(pp) : undefined, { env });
  pin(pp, observed.pin, op === 'preflight');
  const common = {
    policy_version: observed.pin.policy_version,
    account_sha256: observed.pin.account_sha256,
    config_sha256: observed.pin.config_sha256,
    raw_config_projection_sha256: observed.pin.raw_config_projection_sha256,
    binaries_sha256: sha(canon(observed.audit.files)),
    sources_sha256: sha(canon(sources)),
  };
  pin(join(root, 'state/PM_RUNTIME_PIN.json'), common, op === 'preflight');
  if (op === 'preflight') return { pin: observed.pin, new_sdk_calls: 0 };
  if (op === 'quota') {
    const r = { ...await queryLimits(resources, env, policy.configArgs, sandbox), account_sha256: common.account_sha256 };
    once(join(job, 'quota-' + randomUUID() + '.json'), r);
    return r;
  }
  check(request?.prompt && request.output_schema, 'REQUEST_REQUIRED');
  const intentPath = join(job, 'INTENT.json'), resultPath = join(job, 'RESULT.json'), requestHash = sha(readFileSync(requestPath));
  if (existsSync(intentPath)) {
    const intent = read(intentPath); check(intent.request_sha256 === requestHash, 'REQUEST_DRIFT');
    if (existsSync(resultPath)) {
      const v = read(resultPath);
      check(v.intent_sha256 === sha(readFileSync(intentPath)) && v.raw_sha256 === sha(v.raw_json) && canon(v.response) === canon(JSON.parse(v.raw_json)), 'RESULT_BINDING');
      return v;
    }
    throw Error('UNKNOWN_OUTCOME_NO_RESEND');
  }
  const { Codex } = await import(pathToFileURL(resources.sdkMain).href);
  const client = new Codex({ codexPathOverride: resources.nativeCli, env, config: policy.SDK_CONFIG, configOverrides: policy.SDK_OVERRIDES });
  const thread = client.startThread({ ...policy.SDK_THREAD, workingDirectory: sandbox });
  once(intentPath, { schema: 'pm_sdk_intent_v1', job_id: randomUUID(), request_sha256: requestHash, runtime: observed.pin, created_at: new Date().toISOString() });
  let answer, usage, providerError, completed = false;
  try {
    const { events } = await thread.runStreamed(request.prompt, { outputSchema: request.output_schema, signal: AbortSignal.timeout(600000) });
    for await (const e of events) {
      eventLog(join(job, 'events.jsonl'), e);
      if (e.type === 'item.completed' && e.item?.type === 'agent_message') answer = e.item.text;
      if (e.type === 'turn.completed') { usage = e.usage; completed = true; }
      if (e.type === 'turn.failed' || e.type === 'error') providerError = e.error?.message || e.message || 'PROVIDER_FAILURE';
      if (e.type.startsWith('item.') && !['agent_message', 'reasoning'].includes(e.item?.type)) throw Error('MODEL_TOOL_DENIED');
    }
    if (providerError) throw Error(providerError);
    check(thread.id && answer && completed && usage, 'UNKNOWN_OUTCOME');
    const value = {
      schema: 'pm_sdk_result_v1', thread_id: thread.id, usage,
      intent_sha256: sha(readFileSync(intentPath)), request_sha256: requestHash,
      raw_json: answer, raw_sha256: sha(answer), response: JSON.parse(answer),
      completed_at: new Date().toISOString(),
    };
    persist(resultPath, value);
    return value;
  } catch (error) {
    const message = String(providerError || error.message).slice(0, 6000);
    const confirmed = Boolean(providerError) && !completed && !answer;
    const category = classifyFailureMessage(message, confirmed);
    once(join(job, 'FAILURE.json'), {
      category, message, confirmed_failure: confirmed,
      transport_message: String(error.message).slice(0, 6000),
      thread_id: thread.id || null, slot_consumed: true, no_resend: true,
      observed_at: new Date().toISOString(),
    });
    throw Error(category);
  }
}

main().then(x => process.stdout.write(JSON.stringify(x) + '\n')).catch(e => {
  process.stderr.write(String(e.message) + '\n');
  process.exitCode = 1;
});
