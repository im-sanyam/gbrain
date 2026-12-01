/**
 * CJK keyword fallback: the per-page `stale` flag is computed AFTER the limit.
 *
 * `buildCJKKeywordSql`'s page-grain (dedup) statement evaluated
 * `SELECT MAX(te.created_at) FROM timeline_entries te WHERE te.page_id = p.id`
 * inside the pre-limit `ranked` CTE, once per matched chunk, although only
 * `limit` page rows come back. It now runs once per returned page, after the
 * page pool and the user LIMIT; the rows must be byte-identical. This mirrors
 * the ASCII keyword arm.
 *
 * Authoring gate (docs/TESTING.md):
 *   1. Protects: the CJK arm's query shape — the timeline probe costs at most
 *      one lookup per RETURNED row — and the stale flag's value.
 *   2. Credible regression: moving the `stale` CASE back into the inner select
 *      (or into the pooled CTE) makes the probe loop once per matched chunk.
 *      The EXPLAIN loop count fails on exactly that.
 *   3. Existing coverage: `test/cjk-keyword-sql.test.ts` pins the statement's
 *      TEXT (and the regenerated golden records it), not its pre-limit cost,
 *      so it passes with the regression in place.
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
const PAGES = 20;
const LIMIT = 4;
const STALE_INSIDE = 'notes/cjk-tokyo-00';
const STALE_OUTSIDE = 'notes/cjk-tokyo-19';

beforeAll(async () => {
  engine = new PGLiteEngine();
  await engine.connect({});
  await engine.initSchema();
  for (let i = 0; i < PAGES; i++) {
    const slug = `notes/cjk-tokyo-${String(i).padStart(2, '0')}`;
    await engine.putPage(slug, { type: 'note', title: `東京 note ${i}`, compiled_truth: `body ${i}`, timeline: '' });
    await installFixtureChunks(engine, slug, [
      { chunk_index: 0, chunk_text: `東京 会議 の 記録 ${i}`, chunk_source: 'compiled_truth', token_count: 5 },
      { chunk_index: 1, chunk_text: `東京 出張 の 予定 ${i}`, chunk_source: 'timeline', token_count: 5 },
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

async function captureCjkStatement<T>(run: () => Promise<T>): Promise<{ sql: string; params: unknown[] }> {
  const db = (engine as unknown as { db: { query: (sql: string, params?: unknown[]) => Promise<unknown> } }).db;
  const original = db.query.bind(db);
  let captured: { sql: string; params: unknown[] } | undefined;
  db.query = async (sql: string, params?: unknown[]) => {
    if (!captured && /chunk_text LIKE/.test(sql) && /content_chunks/.test(sql) && /best_per_page/.test(sql)) {
      captured = { sql, params: params ?? [] };
    }
    return original(sql, params);
  };
  try {
    await run();
  } finally {
    db.query = original;
  }
  if (!captured) throw new Error('CJK keyword statement was not captured');
  return captured;
}

describe('CJK keyword arm computes `stale` after the limit', () => {
  test('the timeline probe loops at most `limit` times', async () => {
    const captured = await captureCjkStatement(() => engine.searchKeyword('東京', { limit: LIMIT }));
    const explained = await engine.db.query(`EXPLAIN (ANALYZE, FORMAT JSON) ${captured.sql}`, captured.params) as {
      rows: Array<Record<string, unknown>>;
    };
    const plan = (explained.rows[0]!['QUERY PLAN'] as Array<{ Plan: Record<string, unknown> }>)[0]!.Plan;
    // 40 chunks match this fixture for a limit of 4: the pre-limit form probed
    // once per matched chunk, the post-limit form once per returned row.
    const loops = maxLoops(plan, 'timeline_entries');
    // Guards the assertion itself: a missing node would make the bound vacuous.
    expect(loops).toBeGreaterThan(0);
    expect(loops).toBeLessThanOrEqual(LIMIT);
  });

  test('rows, order, paging and the stale flag are unchanged', async () => {
    const all = await engine.searchKeyword('東京', { limit: 50 });
    expect(all).toHaveLength(PAGES);
    for (let i = 1; i < all.length; i++) {
      const a = all[i - 1]!, b = all[i]!;
      expect(a.score > b.score || (a.score === b.score && a.page_id < b.page_id)).toBe(true);
    }
    for (const r of all) {
      expect(r.chunk_text).toContain('東京');
      expect(r.stale).toBe(r.slug === STALE_INSIDE || r.slug === STALE_OUTSIDE);
    }
    // Same inner pool (both queries ask for `limit` 6, so `ranked` holds the
    // same 18 chunks): paging must stay a window over that one ordered pool.
    const firstPage = await engine.searchKeyword('東京', { limit: 6 });
    const offsetPage = await engine.searchKeyword('東京', { limit: 6, offset: 4 });
    expect(firstPage.map(r => r.slug)).toEqual(all.slice(0, 6).map(r => r.slug));
    expect(offsetPage.slice(0, 2).map(r => r.slug)).toEqual(firstPage.slice(4, 6).map(r => r.slug));
    expect(firstPage.slice(1).every(r => r.stale === false)).toBe(true);
  });
});
