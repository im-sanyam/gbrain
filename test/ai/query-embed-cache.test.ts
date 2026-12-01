/**
 * Per-process query-embedding cache in gateway.embedQuery.
 *
 * A counting fake transport stands in for the provider ($0, no keys). Pins:
 *  - a repeat query makes 0 provider calls and returns an equal, independent copy;
 *  - inputs that resolve to the same provider request share an entry
 *    (default model/dims spelled out explicitly);
 *  - a different model, dimensions, query prefix or base URL misses;
 *  - TTL expiry and LRU eviction (512 entries) both force a provider call;
 *  - an aborted or failed embed is never cached;
 *  - a reconfigure while an embed is in flight keeps that vector out of the cache;
 *  - two concurrent identical queries share one provider call, and each caller's
 *    abort, the failure path, a mid-flight clear and an engine close keep the
 *    other waiters whole;
 *  - a guarded caller makes its own admitted call, never joins an in-flight one,
 *    and still warms the cache;
 *  - document-side embed() stays uncached.
 */

import { describe, test, expect, beforeEach, afterEach, setSystemTime } from 'bun:test';
import {
  configureGateway,
  resetGateway,
  embed,
  embedQuery,
  __setEmbedTransportForTests,
} from '../../src/core/ai/gateway.ts';
import { withAIInvocationGuard } from '../../src/core/ai/invocation-guard.ts';
import { __clearQueryEmbedCacheForTests } from '../../src/core/ai/gateway.ts';
import { __queryEmbedCacheKeysForTests, __queryEmbedInFlightKeysForTests, __queryEmbedInFlightWaitersForTests, dropQueryEmbeddingsTagged, queryEmbedCacheKey, queryEmbedInFlight } from '../../src/core/ai/query-embed-cache.ts';

const MODEL = 'openai:text-embedding-3-large';
let calls: string[] = [];
let failNext: Error | null = null;
let gate: Promise<void> | null = null;

function dimsOf(providerOptions: unknown): number {
  return (providerOptions as { openai?: { dimensions?: number } })?.openai?.dimensions ?? 1536;
}

function vectorFor(text: string, dims: number): number[] {
  let h = 0;
  for (const ch of text) h = (h * 31 + ch.charCodeAt(0)) >>> 0;
  return Array.from({ length: dims }, (_, i) => ((h + i) % 97) / 97);
}

function configure(extra: Record<string, unknown> = {}): void {
  configureGateway({ embedding_model: MODEL, embedding_dimensions: 1536, env: { OPENAI_API_KEY: 'sk-fake' }, ...extra });
  __setEmbedTransportForTests((async (args: { values: string[]; providerOptions: unknown; abortSignal?: AbortSignal }) => {
    calls.push(...args.values);
    if (gate) await gate;
    if (args.abortSignal?.aborted) throw args.abortSignal.reason ?? new Error('aborted');
    if (failNext) { const e = failNext; failNext = null; throw e; }
    const dims = dimsOf(args.providerOptions);
    return { embeddings: args.values.map(v => vectorFor(v, dims)) };
  }) as never);
}

/** Hold the next provider calls until releaseTransport() (never leave a test's transport hanging). */
let releaseGate: (() => void) | null = null;
function holdTransport(): void {
  gate = new Promise<void>(r => { releaseGate = r; });
}
function releaseTransport(): void {
  const release = releaseGate;
  releaseGate = null;
  gate = null;
  release?.();
}

beforeEach(() => {
  calls = [];
  failNext = null;
  gate = null;
  configure();
});

afterEach(() => {
  releaseTransport();
  setSystemTime();
  __setEmbedTransportForTests(null);
  resetGateway();
});

describe('query-embed cache — hits', () => {
  test('a repeat query makes 0 provider calls and returns an equal copy', async () => {
    const a = await embedQuery('widget roadmap');
    const b = await embedQuery('widget roadmap');
    expect(calls).toEqual(['widget roadmap']);
    expect(Array.from(b)).toEqual(Array.from(a));
    expect(b).not.toBe(a);
    a.fill(0);
    b.fill(0);
    const c = await embedQuery('widget roadmap');
    expect(Array.from(c)).toEqual(Array.from(new Float32Array(vectorFor('widget roadmap', 1536))));
    expect(calls).toHaveLength(1);
  });

  test('the configured model and dims spelled out explicitly share the entry', async () => {
    await embedQuery('widget roadmap');
    await embedQuery('widget roadmap', { embeddingModel: MODEL, dimensions: 1536 });
    await embedQuery('roadmap', { queryPrefix: 'widget ' });
    expect(calls).toEqual(['widget roadmap']);
  });
});

describe('query-embed cache — AI invocation guards', () => {
  test('a guarded caller warms the cache for later callers', async () => {
    const admitted: string[] = [];
    await withAIInvocationGuard(async call => {
      admitted.push(call.kind);
      return { settle: async () => {} };
    }, () => embedQuery('fresh question'));
    expect(admitted).toEqual(['embedding']);
    expect(calls).toEqual(['fresh question']);
    await embedQuery('fresh question');
    expect(calls).toHaveLength(1);
  });

  test('a guarded caller does not join an unguarded call in flight', async () => {
    holdTransport();
    const plain = embedQuery('widget roadmap');
    await waitForCalls(1);
    const admitted: string[] = [];
    const guardedCall = withAIInvocationGuard(async call => {
      admitted.push(call.kind);
      return { settle: async () => {} };
    }, () => embedQuery('widget roadmap'));
    await waitForCalls(2);
    releaseTransport();
    await Promise.all([plain, guardedCall]);
    expect(admitted).toEqual(['embedding']);
    expect(calls).toHaveLength(2);
  });

  test('a guarded caller is admitted by its guard, never served from the cache', async () => {
    await embedQuery('widget roadmap');
    const admitted: string[] = [];
    await withAIInvocationGuard(async call => {
      admitted.push(call.kind);
      return { settle: async () => {} };
    }, () => embedQuery('widget roadmap'));
    expect(admitted).toEqual(['embedding']);
    expect(calls).toEqual(['widget roadmap', 'widget roadmap']);
    const refusal = new Error('spend refused');
    await expect(withAIInvocationGuard(async () => { throw refusal; }, () => embedQuery('widget roadmap'))).rejects.toThrow();
    await embedQuery('widget roadmap');
    expect(calls).toHaveLength(2);
  });
});

describe('query-embed cache — misses', () => {
  test('a different model, dimensions or query prefix misses', async () => {
    await embedQuery('widget roadmap');
    await embedQuery('widget roadmap', { embeddingModel: 'openai:text-embedding-3-small', dimensions: 1536 });
    await embedQuery('widget roadmap', { dimensions: 1024 });
    await embedQuery('widget roadmap', { queryPrefix: 'query: ' });
    expect(calls).toEqual(['widget roadmap', 'widget roadmap', 'widget roadmap', 'query: widget roadmap']);
    const v = await embedQuery('widget roadmap', { dimensions: 1024 });
    expect(v.length).toBe(1024);
    expect(calls).toHaveLength(4);
  });

  test('the exact query string keys the entry: case and whitespace miss', async () => {
    await embedQuery('widget roadmap');
    await embedQuery('Widget roadmap');
    await embedQuery('widget roadmap ');
    expect(calls).toEqual(['widget roadmap', 'Widget roadmap', 'widget roadmap ']);
  });

  test('a different base URL misses (and any reconfigure starts empty)', async () => {
    await embedQuery('widget roadmap');
    configure({ base_urls: { openai: 'http://127.0.0.1:9/v1' } });
    await embedQuery('widget roadmap');
    configure();
    await embedQuery('widget roadmap');
    expect(calls).toHaveLength(3);
  });

  test('an entry expires after 10 minutes', async () => {
    const t0 = Date.now();
    setSystemTime(new Date(t0));
    await embedQuery('widget roadmap');
    setSystemTime(new Date(t0 + 10 * 60_000 - 1));
    await embedQuery('widget roadmap');
    expect(calls).toHaveLength(1);
    setSystemTime(new Date(t0 + 10 * 60_000 + 1));
    await embedQuery('widget roadmap');
    expect(calls).toHaveLength(2);
  });

  test('the least recently used entry is evicted past 512 entries', async () => {
    await embedQuery('q-0');
    await embedQuery('q-1');
    for (let i = 2; i < 512; i++) await embedQuery(`q-${i}`);
    await embedQuery('q-0');
    expect(calls).toHaveLength(512);
    await embedQuery('q-512');
    await embedQuery('q-0');
    expect(calls).toHaveLength(513);
    await embedQuery('q-1');
    expect(calls).toHaveLength(514);
    expect(calls.at(-1)).toBe('q-1');
  });

  test('document-side embed() is never cached', async () => {
    await embed(['widget roadmap']);
    await embed(['widget roadmap']);
    expect(calls).toHaveLength(2);
  });
});

/** Wait (bounded) until `probe` returns true. */
async function waitFor(probe: () => boolean, what: string): Promise<void> {
  const until = Date.now() + 2_000;
  while (!probe()) {
    if (Date.now() > until) throw new Error(`timed out waiting for ${what}`);
    await new Promise(r => setTimeout(r, 1));
  }
}

/** Wait (bounded) until the fake transport has recorded `n` provider inputs. */
function waitForCalls(n: number): Promise<void> {
  return waitFor(() => calls.length >= n, `${n} provider call(s); saw ${calls.length}`);
}

describe('query-embed cache — concurrent identical callers share one provider call', () => {
  test('two concurrent identical queries make one provider call and return equal copies', async () => {
    holdTransport();
    const first = embedQuery('widget roadmap');
    await waitForCalls(1);
    const second = embedQuery('widget roadmap');
    expect(__queryEmbedInFlightKeysForTests()).toHaveLength(1);
    releaseTransport();
    const [a, b] = await Promise.all([first, second]);
    expect(calls).toEqual(['widget roadmap']);
    expect(Array.from(b)).toEqual(Array.from(a));
    expect(b).not.toBe(a);
    // The entry leaves the map once its call settles, and the vector is cached.
    expect(__queryEmbedInFlightKeysForTests()).toHaveLength(0);
    expect(__queryEmbedCacheKeysForTests()).toHaveLength(1);
    b.fill(0);
    const c = await embedQuery('widget roadmap');
    expect(Array.from(c)).toEqual(Array.from(a));
  });

  test('a failed shared call rejects every waiter and is retried by the next caller', async () => {
    holdTransport();
    failNext = new Error('provider 500');
    const first = embedQuery('widget roadmap');
    await waitForCalls(1);
    const second = embedQuery('widget roadmap');
    releaseTransport();
    const settled = await Promise.allSettled([first, second]);
    expect(settled.map(s => s.status)).toEqual(['rejected', 'rejected']);
    for (const outcome of settled) {
      expect((outcome as PromiseRejectedResult).reason).toBeInstanceOf(Error);
      expect((outcome as PromiseRejectedResult).reason.message).toContain('provider 500');
    }
    // No tolerated rejection is replayed: the entry is gone, so the next call
    // reaches the provider again and succeeds.
    expect(__queryEmbedInFlightKeysForTests()).toHaveLength(0);
    const v = await embedQuery('widget roadmap');
    expect(Array.from(v)).toEqual(Array.from(new Float32Array(vectorFor('widget roadmap', 1536))));
    expect(calls).toHaveLength(2);
  });

  test('one caller giving up does not fail another caller waiting on the same call', async () => {
    holdTransport();
    const ctl = new AbortController();
    const abandoned = embedQuery('widget roadmap', { abortSignal: ctl.signal });
    await waitForCalls(1);
    const waiting = embedQuery('widget roadmap');
    // The joiner registers after its own provider resolution; abort only once
    // it is actually waiting on the shared call.
    await waitFor(() => __queryEmbedInFlightWaitersForTests() === 2, 'both callers on one call');
    ctl.abort(new Error('caller gave up'));
    await expect(abandoned).rejects.toThrow('caller gave up');
    releaseTransport();
    const v = await waiting;
    expect(calls).toEqual(['widget roadmap']);
    expect(Array.from(v)).toEqual(Array.from(new Float32Array(vectorFor('widget roadmap', 1536))));
  });

  test('a cache clear mid-flight is not joined by a later caller and stores no vector from the old call', async () => {
    holdTransport();
    const beforeClear = embedQuery('widget roadmap');
    await waitForCalls(1);
    __clearQueryEmbedCacheForTests();
    expect(__queryEmbedInFlightKeysForTests()).toHaveLength(0);
    // Started after the clear: it must open its own provider call.
    const afterClear = embedQuery('widget roadmap');
    await waitForCalls(2);
    releaseTransport();
    const [oldVector, newVector] = await Promise.all([beforeClear, afterClear]);
    expect(calls).toHaveLength(2);
    expect(Array.from(newVector)).toEqual(Array.from(oldVector));
    // Only the post-clear call may store; the straddling call is refused by the
    // generation counter.
    expect(__queryEmbedCacheKeysForTests()).toHaveLength(1);
  });

  test('a joiner giving up leaves the leader\'s call running and its vector cached for later callers', async () => {
    holdTransport();
    const leader = embedQuery('widget roadmap');
    await waitForCalls(1);
    const ctl = new AbortController();
    const joiner = embedQuery('widget roadmap', { abortSignal: ctl.signal });
    await waitFor(() => __queryEmbedInFlightWaitersForTests() === 2, 'both callers on one call');
    ctl.abort(new Error('joiner gave up'));
    await expect(joiner).rejects.toThrow('joiner gave up');
    expect(__queryEmbedInFlightKeysForTests()).toHaveLength(1);
    releaseTransport();
    const v = await leader;
    expect(calls).toEqual(['widget roadmap']);
    // The leader's vector reached the cache, so a later caller still pays nothing.
    const later = await embedQuery('widget roadmap');
    expect(calls).toHaveLength(1);
    expect(Array.from(later)).toEqual(Array.from(v));
  });

  test('the last caller giving up mid-flight aborts the shared call and clears its entry', async () => {
    holdTransport();
    const ctl = new AbortController();
    const only = embedQuery('widget roadmap', { abortSignal: ctl.signal });
    await waitForCalls(1);
    ctl.abort(new Error('caller gave up'));
    await expect(only).rejects.toThrow('caller gave up');
    expect(__queryEmbedInFlightKeysForTests()).toHaveLength(0);
    releaseTransport();
    // Nothing of the abandoned call is replayed: a later caller reaches the provider.
    const v = await embedQuery('widget roadmap');
    expect(Array.from(v)).toEqual(Array.from(new Float32Array(vectorFor('widget roadmap', 1536))));
    expect(calls).toHaveLength(2);
  });

  test('both waiters giving up together abort the shared call once', async () => {
    holdTransport();
    const a = new AbortController();
    const b = new AbortController();
    const first = embedQuery('widget roadmap', { abortSignal: a.signal });
    await waitForCalls(1);
    const second = embedQuery('widget roadmap', { abortSignal: b.signal });
    await waitFor(() => __queryEmbedInFlightWaitersForTests() === 2, 'both callers on one call');
    a.abort(new Error('first gave up'));
    b.abort(new Error('second gave up'));
    const settled = await Promise.allSettled([first, second]);
    expect(settled.map(outcome => outcome.status)).toEqual(['rejected', 'rejected']);
    expect(__queryEmbedInFlightKeysForTests()).toHaveLength(0);
    releaseTransport();
    // The abandoned call is not replayed: a later caller reaches the provider.
    await embedQuery('widget roadmap');
    expect(calls).toHaveLength(2);
  });

  test('an engine\'s close drops only its own in-flight call', async () => {
    holdTransport();
    const keyA = queryEmbedCacheKey('openai', 'text-embedding-3-large', 'engine:a:', 1536, 'q');
    const keyB = queryEmbedCacheKey('openai', 'text-embedding-3-large', 'engine:b:', 1536, 'q');
    const a = queryEmbedInFlight(keyA, undefined, async () => { await gate; return new Float32Array([1]); });
    const b = queryEmbedInFlight(keyB, undefined, async () => { await gate; return new Float32Array([2]); });
    expect(__queryEmbedInFlightKeysForTests()).toEqual([keyA, keyB]);
    dropQueryEmbeddingsTagged('engine:b:');
    expect(__queryEmbedInFlightKeysForTests()).toEqual([keyA]);
    releaseTransport();
    expect(Array.from(await a)).toEqual([1]);
    expect(Array.from(await b)).toEqual([2]);
  });

  test('concurrent queries that resolve to different keys make one provider call each', async () => {
    holdTransport();
    const wide = embedQuery('widget roadmap', { dimensions: 1536 });
    await waitForCalls(1);
    const narrow = embedQuery('widget roadmap', { dimensions: 1024 });
    await waitForCalls(2);
    releaseTransport();
    const [a, b] = await Promise.all([wide, narrow]);
    expect(calls).toHaveLength(2);
    expect(a.length).toBe(1536);
    expect(b.length).toBe(1024);
  });
});

describe('query-embed cache — failures are not cached', () => {
  test('an aborted embed is not cached and does not poison the next caller', async () => {
    const ctl = new AbortController();
    ctl.abort(new Error('caller gave up'));
    await expect(embedQuery('widget roadmap', { abortSignal: ctl.signal })).rejects.toThrow();
    const v = await embedQuery('widget roadmap');
    expect(Array.from(v)).toEqual(Array.from(new Float32Array(vectorFor('widget roadmap', 1536))));
    expect(calls).toHaveLength(2);
    await embedQuery('widget roadmap');
    expect(calls).toHaveLength(2);
  });

  test('a failed embed is not cached', async () => {
    failNext = new Error('provider 500');
    await expect(embedQuery('widget roadmap')).rejects.toThrow();
    await embedQuery('widget roadmap');
    await embedQuery('widget roadmap');
    expect(calls).toHaveLength(2);
  });

  test('a reconfigure during an in-flight embed keeps its vector out of the new cache', async () => {
    holdTransport();
    const pending = embedQuery('widget roadmap');
    await waitForCalls(1);
    configure();
    releaseTransport();
    await pending;
    await embedQuery('widget roadmap');
    expect(calls).toHaveLength(2);
  });
});
