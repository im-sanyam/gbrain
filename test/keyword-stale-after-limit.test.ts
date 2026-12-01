/**
 * Keyword arm: the per-page `stale` flag is computed AFTER the limit (TODOS
 * item 70). The pglite keyword statement used to evaluate
 * `SELECT MAX(te.created_at) FROM timeline_entries te WHERE te.page_id = p.id`
 * inside the pre-limit ranked CTE, once per MATCHED CHUNK (the innermost
 * select has no LIMIT: this fixture matches 60 chunks for a limit of 5), even
 * though only `limit` page rows come back. It now runs once per returned page,
 * after the page pool and the user LIMIT; the rows must be byte-identical.
 *
 * Authoring gate (docs/TESTING.md):
 *   1. Protects: the keyword arm's query shape — the timeline probe costs at
 *      most one lookup per RETURNED row — and the stale flag's value.
 *   2. Credible regression: anyone moving the `stale` CASE back into the inner
 *      select (or into the pooled CTE) makes the probe loop once per matched
 *      chunk again. The EXPLAIN loop count fails on exactly that.
 *   3. Existing coverage: the stale-flag tests (`search-lean-rows`, the titles
 *      arm's top-n test) assert the flag's VALUE or another arm's shape; none
 *      observes the keyword arm's pre-limit cost, so they pass with the
 *      regression in place.
 *   4. No new production seam: the test captures the statement the engine
 *      already executes and EXPLAINs it.
 *
 * Pins (real PGLite):
 *   - the executed statement probes timeline_entries at most `limit` times
 *   - rows, order, paging and the stale flag are unchanged
 */
import { describe, test, expect, beforeAll, afterAll } from 'bun:test';
import { PGLiteEngine } from '../src/core/pglite-engine.ts';
import { installFixtureChunks } from './helpers/page-projection.ts';

let engine: PGLiteEngine;
const PAGES = 30;
const LIMIT = 5;
/** One page inside the returned limit is stale; one outside it is stale too. */
const STALE_INSIDE = 'notes/kw-zephyr-00';
const STALE_OUTSIDE = 'notes/kw-zephyr-29';

beforeAll(async () => {
  engine = new PGLiteEngine();
  await engine.connect({});
  await engine.initSchema();
  for (let i = 0; i < PAGES; i++) {
    const slug = `notes/kw-zephyr-${String(i).padStart(2, '0')}`;
    // Equal scores per page keep the order deterministic (page_id ASC).
    await engine.putPage(slug, { type: 'note', title: `Zephyr note ${i}`, compiled_truth: `body ${i}`, timeline: '' });
    await installFixtureChunks(engine, slug, [
      { chunk_index: 0, chunk_text: `zephyr timeline line ${i}`, chunk_source: 'timeline', token_count: 4 },
      { chunk_index: 1, chunk_text: `zephyr compiled body ${i}`, chunk_source: 'compiled_truth', token_count: 4 },
    ]);
  }
  await engine.executeRaw(
    `INSERT INTO timeline_entries (page_id, date, summary, created_at)
     SELECT id, '2026-01-01', 'later event', now() + interval '1 day' FROM pages
     WHERE slug IN ($1, $2)`,
    [STALE_INSIDE, STALE_OUTSIDE],
  );
}, 120_000);

afterAll(async () => { await engine.disconnect(); }, 30_000);

function maxLoops(plan: Record<string, unknown>, relation: string): number {
  let max = 0;
  const walk = (node: Record<string, unknown>) => {
    if (node['Relation Name'] === relation) max = Math.max(max, Number(node['Actual Loops'] ?? 0));
    for (const child of (node.Plans as Record<string, unknown>[] | undefined) ?? []) walk(child);
  };
  walk(plan);
  return max;
}

async function captureKeywordStatement<T>(run: () => Promise<T>): Promise<{ sql: string; params: unknown[] }> {
  const db = (engine as unknown as { db: { query: (sql: string, params?: unknown[]) => Promise<unknown> } }).db;
  const original = db.query.bind(db);
  let captured: { sql: string; params: unknown[] } | undefined;
  db.query = async (sql: string, params?: unknown[]) => {
    if (!captured && /websearch_to_tsquery/.test(sql) && /content_chunks/.test(sql)) captured = { sql, params: params ?? [] };
    return original(sql, params);
  };
  try {
    await run();
  } finally {
    db.query = original;
  }
  if (!captured) throw new Error('keyword statement was not captured');
  return captured;
}

describe('keyword arm computes `stale` after the limit', () => {
  test('the timeline probe loops at most `limit` times', async () => {
    const captured = await captureKeywordStatement(() => engine.searchKeyword('zephyr', { limit: LIMIT }));
    expect(captured.params).toContain(LIMIT);
    const explained = await engine.db.query(`EXPLAIN (ANALYZE, FORMAT JSON) ${captured.sql}`, captured.params) as {
      rows: Array<Record<string, unknown>>;
    };
    const plan = (explained.rows[0]!['QUERY PLAN'] as Array<{ Plan: Record<string, unknown> }>)[0]!.Plan;
    // `innerLimit` is 3x the limit (15) and 60 chunks match: the pre-limit
    // form probed once per matched chunk, the post-limit form once per row.
    expect(maxLoops(plan, 'timeline_entries')).toBeLessThanOrEqual(LIMIT);
  });

  test('rows, order, paging and the stale flag are unchanged', async () => {
    const all = await engine.searchKeyword('zephyr', { limit: 50 });
    expect(all).toHaveLength(PAGES);
    for (let i = 1; i < all.length; i++) {
      const a = all[i - 1]!, b = all[i]!;
      expect(a.score > b.score || (a.score === b.score && a.page_id < b.page_id)).toBe(true);
    }
    for (const r of all) {
      expect(r.chunk_text).toContain('zephyr');
      expect(r.stale).toBe(r.slug === STALE_INSIDE || r.slug === STALE_OUTSIDE);
    }
    const firstPage = await engine.searchKeyword('zephyr', { limit: LIMIT });
    const secondPage = await engine.searchKeyword('zephyr', { limit: LIMIT, offset: LIMIT });
    expect(firstPage.map(r => r.slug)).toEqual(all.slice(0, LIMIT).map(r => r.slug));
    expect(secondPage.map(r => r.slug)).toEqual(all.slice(LIMIT, LIMIT * 2).map(r => r.slug));
    // STALE_OUTSIDE is far below the returned page, so the limited call never
    // computes (or reports) it; STALE_INSIDE is the first row.
    expect(firstPage[0]!.slug).toBe(STALE_INSIDE);
    expect(firstPage[0]!.stale).toBe(true);
    expect(firstPage.slice(1).every(r => r.stale === false)).toBe(true);
  });
});
