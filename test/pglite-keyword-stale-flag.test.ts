/**
 * The PGLite keyword statement reports the timeline `stale` flag from the rows
 * it returns, not from the rows it matched before LIMIT.
 *
 * Regression: the flag is a correlated MAX(timeline_entries.created_at) per
 * page. Computed inside the `ranked` CTE it ran once per matching chunk, and an
 * OR-of-terms retry matches nearly every chunk. Moved into the final SELECT it
 * runs once per returned row, so a stale page must still answer `stale: true`,
 * and a page with no timeline entry must still answer `stale: false`, on both
 * the strict arm and the any-word fill.
 */
import { afterAll, beforeAll, beforeEach, describe, expect, test } from 'bun:test';
import { PGLiteEngine } from '../src/core/pglite-engine.ts';
import type { SearchResult } from '../src/core/types.ts';
import { resetPgliteState } from './helpers/reset-pglite.ts';
import { installFixtureChunks } from './helpers/page-projection.ts';
import { prepareMarkdownChunks } from '../src/core/markdown-chunks.ts';

let engine: PGLiteEngine;

beforeAll(async () => {
  engine = new PGLiteEngine();
  await engine.connect({});
  await engine.initSchema();
});
afterAll(async () => { await engine.disconnect(); });
beforeEach(async () => { await resetPgliteState(engine); });

async function page(slug: string, body: string): Promise<void> {
  await engine.putPage(slug, { type: 'note', title: slug, compiled_truth: body });
  await installFixtureChunks(engine, slug, await prepareMarkdownChunks({ compiled_truth: body, timeline: '' }));
}

/** Age the page row so a timeline entry added afterwards is unambiguously newer. */
async function age(slug: string): Promise<void> {
  await engine.executeRaw(`UPDATE pages SET updated_at = now() - interval '1 hour' WHERE slug = $1`, [slug]);
}

const flag = (rows: SearchResult[], slug: string) => rows.find((r) => r.slug === slug)?.stale;

describe('PGLite keyword stale flag', () => {
  test('a timeline entry newer than the page marks its keyword hit stale', async () => {
    await page('notes/older-page', 'quokka migration notes');
    await age('notes/older-page');
    await engine.addTimelineEntry('notes/older-page', { date: '2026-01-02', summary: 'quokka migrated' });
    const rows = await engine.searchKeyword('quokka', { limit: 10 });
    expect(flag(rows, 'notes/older-page')).toBe(true);
  });

  test('a page with no timeline entry stays not stale', async () => {
    await page('notes/quiet-page', 'wombat burrow notes');
    await age('notes/quiet-page');
    const rows = await engine.searchKeyword('wombat', { limit: 10 });
    expect(flag(rows, 'notes/quiet-page')).toBe(false);
  });

  test('the any-word fill carries the same flag as the strict arm', async () => {
    await page('notes/stale-fill', 'quokka migration notes');
    await page('notes/plain-fill', 'wombat burrow notes');
    await age('notes/stale-fill');
    await engine.addTimelineEntry('notes/stale-fill', { date: '2026-01-02', summary: 'quokka migrated' });
    const rows = await engine.searchKeyword('quokka wombat', { limit: 10, orFill: true, orFallback: true });
    expect(rows.length).toBeGreaterThan(0);
    expect(flag(rows, 'notes/stale-fill')).toBe(true);
    expect(flag(rows, 'notes/plain-fill')).toBe(false);
  });
});
