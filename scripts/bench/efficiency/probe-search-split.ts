#!/usr/bin/env bun
/**
 * Warm `search` stage split (efficiency bench). Opt-in, never run in CI.
 *
 *   bun scripts/bench/efficiency/probe-search-split.ts --engine pglite --label vega-1500
 *       [--n 25] [--warmup 5] [--query "three words"] [--engine-timing] [--statements]
 *       [--cpu-prof <dir>] [--out results/search-split.jsonl]
 *
 * One long-lived `gbrain serve` stdio MCP process (same shape as bench-hot.ts's
 * warm rows). Each sample is one `tools/call` to `search {query, limit: 10}`
 * and records:
 *   wall_ms      client-measured round trip: request write -> parsed response
 *   total_ms     the server's own SearchTimings span (`_meta.retrieval.timings`)
 *   stages_ms    the server's per-stage split (setup, lexical, post_fusion, ...)
 *   overlapped   work started beside the critical path (keyword_count, title_arm, meta_*)
 *   content      serialized response bytes, and the cost of JSON.parse on them
 * The gap (`wall_ms - total_ms`) is transport, dispatch and response assembly
 * after the timings snapshot; the parse cost is reported beside it, not
 * subtracted, because the client pays it as part of the round trip.
 *
 * `--engine-timing` adds preload-instrument.ts's BENCH_ENGINE_TIMING and prints
 * per-call engine method time (outermost calls, minus a zero-call control
 * process, divided by the measured calls) so the split names the statements.
 *
 * Conditions are printed with the rows. Query strings are sampled from page
 * bodies and never printed or written; rows carry counts and timings only.
 */
import { join } from 'node:path';
import { readFileSync, rmSync } from 'node:fs';
import { CLI, PRELOAD, REPO, WORK, appendRows, ensureDir, flag, has, lastJson, log, machine, rng, round, runCli, summarize, writeJson, type Row } from './lib.ts';

const engine = flag('engine', 'pglite') as 'pglite' | 'postgres';
const label = flag('label')!;
const N = Number(flag('n', '25'));
const WARMUP = Number(flag('warmup', '5'));
const fixedQuery = flag('query');
const engineTiming = has('engine-timing');
const out = flag('out', join(WORK, 'results', 'search-split.jsonl'))!;
const cpuProfDir = flag('cpu-prof');
/** Bun flags for the server process: the bench preload, and a CPU profile when asked. */
const serverArgs = (): string[] => [
  ...(cpuProfDir ? ['--cpu-prof', `--cpu-prof-dir=${ensureDir(cpuProfDir)}`] : []),
  '--preload', PRELOAD,
];
const home = join(WORK, 'engines', `${engine}-${label}`);
const env: Record<string, string> = { GBRAIN_HOME: home, GBRAIN_ALLOW_DEFAULT_WRITE: '1' };

class StdioMcp {
  proc: ReturnType<typeof Bun.spawn>;
  private buf = '';
  private waiters = new Map<number, (v: any) => void>();
  private nextId = 1;
  constructor(extraEnv: Record<string, string> = {}) {
    this.proc = Bun.spawn([process.execPath, ...serverArgs(), CLI, 'serve'], {
      cwd: REPO, env: { ...process.env, ...env, ...extraEnv }, stdin: 'pipe', stdout: 'pipe', stderr: 'ignore',
    });
    void this.pump();
  }
  private async pump() {
    const reader = (this.proc.stdout as ReadableStream<Uint8Array>).getReader();
    const dec = new TextDecoder();
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      this.buf += dec.decode(value, { stream: true });
      let i;
      while ((i = this.buf.indexOf('\n')) >= 0) {
        const line = this.buf.slice(0, i).trim();
        this.buf = this.buf.slice(i + 1);
        if (!line.startsWith('{')) continue;
        try {
          const msg = JSON.parse(line);
          if (typeof msg.id === 'number' && this.waiters.has(msg.id)) {
            this.waiters.get(msg.id)!(msg);
            this.waiters.delete(msg.id);
          }
        } catch { /* partial or non-JSON line */ }
      }
    }
  }
  request(method: string, params: unknown, timeoutMs = 120_000): Promise<any> {
    const id = this.nextId++;
    const p = new Promise<any>((resolve, reject) => {
      const t = setTimeout(() => { this.waiters.delete(id); reject(new Error(`timeout ${method}`)); }, timeoutMs);
      this.waiters.set(id, (v) => { clearTimeout(t); resolve(v); });
    });
    (this.proc.stdin as any).write(JSON.stringify({ jsonrpc: '2.0', id, method, params }) + '\n');
    (this.proc.stdin as any).flush?.();
    return p;
  }
  notify(method: string, params: unknown = {}) {
    (this.proc.stdin as any).write(JSON.stringify({ jsonrpc: '2.0', method, params }) + '\n');
  }
  async init() {
    await this.request('initialize', { protocolVersion: '2025-06-18', capabilities: {}, clientInfo: { name: 'search-split', version: '1' } });
    this.notify('notifications/initialized');
  }
  async call(name: string, args: Record<string, unknown>) {
    const r = await this.request('tools/call', { name, arguments: args });
    if (r.error) throw new Error(`rpc error ${r.error.code}`);
    if (r.result?.isError) throw new Error('tool error');
    return r.result;
  }
  async close() {
    try { (this.proc.stdin as any).end(); } catch { /* already closed */ }
    const t = setTimeout(() => this.proc.kill(), 3000);
    await this.proc.exited;
    clearTimeout(t);
  }
}

function toolJson(result: any): any {
  const text = result?.content?.find((c: any) => c.type === 'text')?.text;
  try { return JSON.parse(text); } catch { return null; }
}

/** Queries: three body words from N sampled pages (bench-hot's rule), or one fixed --query. */
async function sampleQueries(count: number): Promise<string[]> {
  if (fixedQuery) return [fixedQuery];
  const mcp = new StdioMcp();
  await mcp.init();
  const listed = toolJson(await mcp.call('list_pages', { limit: 500, sort: 'slug', source_id: '__all__' })) ?? [];
  const all: { slug: string; source_id: string }[] = (Array.isArray(listed) ? listed : listed.pages ?? [])
    .map((p: any) => ({ slug: p.slug, source_id: p.source_id }));
  const r = rng(1234);
  const picks = Array.from({ length: Math.max(count, 20) }, () => all[Math.floor(r() * all.length)]!).filter(Boolean);
  const queries: string[] = [];
  for (const p of picks) {
    if (queries.length >= picks.length) break;
    const page = toolJson(await mcp.call('get_page', { slug: p.slug, source_id: p.source_id }));
    const words = String(page?.compiled_truth ?? '').replace(/[^\p{L}\p{N}\s]/gu, ' ').split(/\s+/).filter((w) => w.length > 3);
    if (words.length < 3) continue;
    const at = Math.floor(r() * (words.length - 3));
    queries.push(words.slice(at, at + 3).join(' '));
  }
  await mcp.close();
  return queries;
}

interface Sample { wall: number; total: number; stages: Record<string, number>; overlapped: Record<string, number>; parts: Record<string, Record<string, number>>; other: number; bytes: number; parseMs: number; count: number | null }

/** Engine method totals for one process (preload-instrument.ts writes on exit). */
function readTiming(file: string): Record<string, { calls: number; ms: number }> {
  try { return (JSON.parse(readFileSync(file, 'utf8')) as any).engine ?? {}; } catch { return {}; }
}

/** One control process: MCP startup + init, zero tool calls. Subtracted from the measured run. */
async function controlTiming(): Promise<Record<string, { calls: number; ms: number }>> {
  const file = join(WORK, 'results', 'split-control.timing.json');
  rmSync(file, { force: true });
  const mcp = new StdioMcp({ BENCH_ENGINE_TIMING: file });
  await mcp.init();
  await mcp.close();
  return readTiming(file);
}

async function main() {
  const queries = await sampleQueries(N);
  if (queries.length === 0) throw new Error('no queries sampled');
  const q = (i: number) => queries[i % queries.length]!;
  const control = engineTiming ? await controlTiming() : {};

  const timingFile = join(WORK, 'results', 'split-run.timing.json');
  const sqlFile = join(WORK, 'results', 'split-run.sql.jsonl');
  rmSync(timingFile, { force: true });
  rmSync(sqlFile, { force: true });
  const mcp = new StdioMcp(engineTiming ? { BENCH_ENGINE_TIMING: timingFile, BENCH_SQL_LOG: sqlFile } : {});
  await mcp.init();
  for (let i = 0; i < WARMUP; i++) await mcp.call('search', { query: q(i + 1000), limit: 10 });

  const samples: Sample[] = [];
  let errors = 0;
  for (let i = 0; i < N; i++) {
    const t0 = performance.now();
    let result: any;
    try { result = await mcp.call('search', { query: q(i), limit: 10 }); } catch { errors++; continue; }
    const wall = performance.now() - t0;
    const text = String(result?.content?.find((c: any) => c.type === 'text')?.text ?? '');
    const t1 = performance.now();
    try { JSON.parse(text); } catch { /* non-JSON payload still counts */ }
    const parseMs = performance.now() - t1;
    const timings = result?._meta?.retrieval?.timings ?? {};
    samples.push({
      wall, total: Number(timings.total_ms ?? 0), stages: timings.stages_ms ?? {}, overlapped: timings.overlapped_ms ?? {},
      parts: timings.parts_ms ?? {}, other: Number(timings.other_ms ?? 0), bytes: text.length, parseMs,
      count: result?._meta?.retrieval?.keyword_total ?? null,
    });
  }
  await mcp.close();
  const statementRows = has('statements') ? await statements(queries) : undefined;

  const med = (xs: number[]) => summarize(xs).p50_ms;
  const pick = <T>(f: (s: Sample) => T): T[] => samples.map(f);
  const stageNames = [...new Set(samples.flatMap((s) => Object.keys(s.stages)))];
  const overlapNames = [...new Set(samples.flatMap((s) => Object.keys(s.overlapped)))];
  const partNames = [...new Set(samples.flatMap((s) => Object.keys(s.parts)))];
  const stages: Record<string, number> = {};
  for (const name of stageNames) stages[name!] = med(pick((s) => s.stages[name!] ?? 0));
  const overlapped: Record<string, number> = {};
  for (const name of overlapNames) overlapped[name!] = med(pick((s) => s.overlapped[name!] ?? 0));
  const parts: Record<string, Record<string, number>> = {};
  for (const name of partNames) {
    const sub = [...new Set(samples.flatMap((s) => Object.keys(s.parts[name!] ?? {})))];
    parts[name!] = Object.fromEntries(sub.map((k) => [k, med(pick((s) => s.parts[name!]?.[k] ?? 0))]));
  }
  const wallSummary = summarize(pick((s) => s.wall));
  const wallP50 = wallSummary.p50_ms;
  const totalP50 = med(pick((s) => s.total));
  const transport = round(wallP50 - totalP50);
  const stageSum = round(Object.values(stages).reduce((a, b) => a + b, 0));

  // Engine attribution: measured run minus the zero-call control, per method, per call.
  const calls = WARMUP + samples.length;
  const sqlTop: Array<{ calls_per_search: number; ms_per_search: number; p50_ms: number; sql: string }> = [];
  if (engineTiming) {
    const bySql = new Map<string, number[]>();
    for (const line of readFileSync(sqlFile, 'utf8').split('\n').filter(Boolean)) {
      const rec = JSON.parse(line) as { sql: string; ms: number };
      (bySql.get(rec.sql) ?? bySql.set(rec.sql, []).get(rec.sql)!).push(rec.ms);
    }
    for (const [sql, ms] of bySql) {
      sqlTop.push({ calls_per_search: round(ms.length / calls, 2), ms_per_search: round(ms.reduce((a, b) => a + b, 0) / calls, 2), p50_ms: summarize(ms).p50_ms, sql });
    }
    sqlTop.sort((a, b) => b.ms_per_search - a.ms_per_search);
  }
  const engineTop: Record<string, { calls_per_search: number; ms_per_search: number }> = {};
  if (engineTiming) {
    const run = readTiming(timingFile);
    for (const [name, v] of Object.entries(run)) {
      const c = control[name] ?? { calls: 0, ms: 0 };
      const ms = v.ms - c.ms;
      const n = v.calls - c.calls;
      if (n <= 0 || ms <= 0.05) continue;
      engineTop[name] = { calls_per_search: round(n / calls, 2), ms_per_search: round(ms / calls, 2) };
    }
  }

  log(`conditions: engine=${engine} brain=${label} pages/chunks from bench-import, n=${samples.length} warmup=${WARMUP} errors=${errors}`);
  log(`warm search wall p50=${wallP50} p95=${wallSummary.p95_ms} | server total_ms p50=${totalP50} | transport+assembly=${transport}`);
  for (const [name, ms] of Object.entries(stages)) log(`  stage ${name}: ${ms}ms`);
  if (Object.keys(overlapped).length) log(`  overlapped: ${Object.entries(overlapped).map(([k, v]) => `${k} ${v}`).join(', ')}`);
  for (const [stage, byPart] of Object.entries(parts)) log(`  parts ${stage}: ${Object.entries(byPart).map(([k, v]) => `${k} ${v}`).join(', ')}`);
  if (Object.keys(engineTop).length) log(`  engine per search: ${Object.entries(engineTop).map(([k, v]) => `${k} ${v.ms_per_search}ms/${v.calls_per_search} call`).join(', ')}`);
  for (const r of sqlTop.slice(0, 14)) log(`  sql ${r.ms_per_search}ms/search over ${r.calls_per_search} call (p50 ${r.p50_ms}ms): ${r.sql}`);

  const stats = lastJson((await runCli(['stats', '--json'], env)).stdout) ?? {};
  const row: Row = {
    suite: 'hot', machine: machine(), engine, brain: label, pages: Number(stats.page_count ?? 0), chunks: Number(stats.chunk_count ?? 0),
    command: `mcp search split${engineTiming ? ' +engine-timing' : ''}`, mode: 'warm', n: samples.length,
    ...wallSummary, errors,
    extra: { total_ms_p50: totalP50, transport_ms: transport, stages, stage_sum: stageSum, overlapped, parts, engine: engineTop, sql: sqlTop.slice(0, 40), statements: statementRows, response_bytes_p50: med(pick((s) => s.bytes)), json_parse_ms_p50: round(med(pick((s) => s.parseMs)), 2), keyword_total_p50: med(pick((s) => s.count ?? 0)) },
  };
  appendRows(out, rowsFile(out), [row]);
  if (statementRows) for (const [name, v] of Object.entries(statementRows)) log(`  statement ${name}: p50 ${v.p50_ms} p95 ${v.p95_ms} n=${v.n}`);
  writeJson(join(WORK, 'results', `search-split-${engine}-${label}.json`), { conditions: { engine, label, n: samples.length, warmup: WARMUP, fixed_query: !!fixedQuery }, row, samples });
  log(`done: ${samples.length} samples`);
}

/** Rows land in the shared JSONL; the full per-sample record goes to its own JSON file. */
function rowsFile(file: string) { ensureDir(join(WORK, 'results')); return file; }

/**
 * Isolated statement service time: the same engine methods one at a time, no
 * concurrency, after the MCP server has released the database. A concurrent
 * engine call's wall time includes waiting for PGLite's one connection, so
 * these numbers are the statement's own cost; the per-search call counts from
 * the MCP run say how often each one is paid.
 */
async function statements(queries: string[]): Promise<Record<string, { p50_ms: number; p95_ms: number; n: number }>> {
  const { PGLiteEngine } = await import('../../../src/core/pglite-engine.ts');
  const cfg = JSON.parse(readFileSync(join(home, '.gbrain', 'config.json'), 'utf8')) as { database_path: string };
  const engine = new PGLiteEngine();
  await engine.connect({ engine: 'pglite', database_path: cfg.database_path } as any);
  const hits = await engine.searchKeyword(queries[0]!, { limit: 10, excludePrivate: false, requireSafeChunks: false });
  const ids = hits.map((h) => h.page_id);
  const refs = hits.map((h) => ({ slug: h.slug, source_id: h.source_id ?? 'default' }));
  const perQuery: Array<[string, (q: string) => Promise<unknown>]> = [
    ['executeRaw SELECT 1 (per-statement floor)', () => engine.executeRaw('SELECT 1')],
    ['searchKeyword (keyword arm)', (q) => engine.searchKeyword(q, { limit: 10, excludePrivate: false, requireSafeChunks: false })],
    ['countKeywordPages (keyword count)', (q) => engine.countKeywordPages(q)],
    ['searchTitles (title arm)', (q) => engine.searchTitles(q, { limit: 10 })],
    ['searchKeyword orFill (any-word fill)', (q) => engine.searchKeyword(q, { limit: 10, excludePrivate: false, requireSafeChunks: false, orFill: true, orFallback: true })],
    ['getBacklinkCounts', () => engine.getBacklinkCounts(ids)],
    ['aliasCanonicalRefs', () => engine.aliasCanonicalRefs(refs)],
    ['pageCollapseFacts', () => engine.pageCollapseFacts(ids, ids)],
    ['generatedPagesIn', () => engine.generatedPagesIn(ids)],
    ['resolveAliases', (q) => engine.resolveAliases([q])],
    ['getSalienceScores', () => engine.getSalienceScores(refs)],
    ['getEffectiveDates', () => engine.getEffectiveDates(refs)],
    ['getAdjacencyBoosts', () => engine.getAdjacencyBoosts(ids)],
    ['getContentFlagsByPageIds', () => engine.getContentFlagsByPageIds(ids)],
    ['getUnverifiedExtractionPageIds', () => engine.getUnverifiedExtractionPageIds(ids)],
    ['getConfig(search.keyword_phrase)', () => engine.getConfig('search.keyword_phrase')],
  ];
  const rows: Record<string, { p50_ms: number; p95_ms: number; n: number }> = {};
  for (const [name, run] of perQuery) {
    const perQueryMedian: number[] = [];
    for (const q of queries) {
      await run(q).catch(() => undefined);
      const ms: number[] = [];
      for (let i = 0; i < 3; i++) {
        const t0 = performance.now();
        await run(q).catch(() => undefined);
        ms.push(performance.now() - t0);
      }
      perQueryMedian.push(ms.sort((a, b) => a - b)[1]!);
    }
    const s = summarize(perQueryMedian);
    rows[name] = { p50_ms: s.p50_ms, p95_ms: s.p95_ms, n: s.n };
  }
  await engine.disconnect();
  return rows;
}

await main();
