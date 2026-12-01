/**
 * Per-process cache of resolved query embeddings, used only by
 * `gateway.embedQuery` (document embeds never use it).
 *
 * The key is the recipe, the resolved model id, the base-URL override, the
 * effective dimensions and the exact string sent to the provider, so a hit is
 * the vector the provider would have been asked for. Map order is the LRU
 * order (512 entries, 10-minute TTL). Resolved vectors are stored as copies,
 * and reads copy too, so a caller mutating its vector cannot change the
 * cache or another caller's vector. The gateway clears it with its model
 * cache whenever the config or env that built the provider client changes; the
 * generation counter keeps an embed that started before a clear from storing
 * its vector after it. An engine's close drops only its own entries, and the
 * gateway skips the store of an embed whose engine closed while it was in
 * flight, so one engine's close leaves other engines' embeds in flight alone.
 *
 * One provider call is shared by every concurrent caller with the same key
 * (`queryEmbedInFlight`): the second identical caller awaits the first call
 * instead of paying for its own, which is what an agent's AND/OR prefetch and
 * a `query` escalation do. The entry leaves the map when its call settles,
 * when the last caller waiting on it gives up, when its engine closes and on a
 * clear, so a failed call is retried by the next caller and a call that
 * straddles a clear is never joined by a caller after it. A caller's own
 * signal bounds only that caller's wait and rejects it with its own abort
 * reason; it never cancels another caller's wait. The shared call itself is
 * aborted only when the last waiter gives up, and an entry older than
 * `INFLIGHT_MAX_AGE_MS` is never joined, so a provider call that never settles
 * cannot keep a key joinable.
 */

const MAX_ENTRIES = 512;
const TTL_MS = 10 * 60_000;
/**
 * A shared call older than this is never joined. The gateway bounds one embed
 * at GBRAIN_AI_EMBED_TIMEOUT_MS (60 s by default), so an older entry is dead or
 * past every caller's deadline; starting a fresh call keeps a transport that
 * ignores its signal from holding a key joinable forever.
 */
const INFLIGHT_MAX_AGE_MS = 60_000;

const entries = new Map<string, { vector: Float32Array; expiresAt: number }>();

/** The provider call in flight for `key`, shared by every caller waiting on it. */
interface InFlightQueryEmbed {
  promise: Promise<Float32Array>;
  /** Aborts the shared call once the last caller waiting on it has given up. */
  controller: AbortController;
  /** Callers still waiting (or about to start waiting) on `promise`. */
  waiters: number;
  settled: boolean;
  startedAt: number;
}

const inFlight = new Map<string, InFlightQueryEmbed>();
let generation = 0;

export function queryEmbedCacheKey(recipeId: string, modelId: string, baseUrl: string, dims: number, input: string): string {
  return JSON.stringify([recipeId, modelId, baseUrl, dims, 'query', input]);
}

/** A copy of the live entry for `key` (refreshed as most recently used), or null. */
export function cachedQueryEmbedding(key: string): Float32Array | null {
  const entry = entries.get(key);
  if (!entry) return null;
  entries.delete(key);
  if (entry.expiresAt <= Date.now()) return null;
  entries.set(key, entry);
  return new Float32Array(entry.vector);
}

export function queryEmbedGeneration(): number {
  return generation;
}

/** Store `vector` unless the cache was cleared since `startedAt` (a queryEmbedGeneration() value). */
export function storeQueryEmbedding(key: string, vector: Float32Array, startedAt: number): void {
  if (startedAt !== generation) return;
  entries.set(key, { vector: new Float32Array(vector), expiresAt: Date.now() + TTL_MS });
  if (entries.size > MAX_ENTRIES) entries.delete(entries.keys().next().value!);
}

/**
 * The vector for `key`, from one provider call that every concurrent caller
 * with that key shares. `start` runs at most once per key while a caller
 * waits; it receives the signal that aborts when the last waiter gives up.
 *
 * Each caller gets its own copy, and a caller's `signal` rejects only that
 * caller: it never abandons the others' wait. A rejected call leaves the map,
 * so the next caller starts a fresh call rather than replaying the rejection.
 */
export function queryEmbedInFlight(
  key: string,
  signal: AbortSignal | undefined,
  start: (signal: AbortSignal) => Promise<Float32Array>,
): Promise<Float32Array> {
  let entry = inFlight.get(key);
  if (entry && Date.now() - entry.startedAt > INFLIGHT_MAX_AGE_MS) {
    // Dead or past every caller's deadline: stop joining it. Its own waiters
    // keep the promise they hold, and `settled` stays false so the last of them
    // still aborts the abandoned call.
    if (inFlight.get(key) === entry) inFlight.delete(key);
    entry = undefined;
  }
  if (!entry) {
    const controller = new AbortController();
    let created: InFlightQueryEmbed = {
      controller,
      waiters: 0,
      settled: false,
      startedAt: Date.now(),
      promise: Promise.resolve()
        .then(() => start(controller.signal))
        .finally(() => forget(key, created)),
    };
    // Every waiter may have given up before the call settled: keep that
    // rejection from surfacing as an unhandledRejection.
    created.promise.catch(() => {});
    inFlight.set(key, created);
    entry = created;
  }
  return awaitInFlight(key, entry, signal);
}

function forget(key: string, entry: InFlightQueryEmbed): void {
  entry.settled = true;
  if (inFlight.get(key) === entry) inFlight.delete(key);
}

async function awaitInFlight(key: string, entry: InFlightQueryEmbed, signal: AbortSignal | undefined): Promise<Float32Array> {
  entry.waiters++;
  try {
    return new Float32Array(await ownAbort(entry.promise, signal));
  } finally {
    entry.waiters--;
    if (entry.waiters === 0 && !entry.settled) {
      // Nobody wants the vector any more: close the provider socket, and leave
      // the map so a later caller starts its own call instead of joining this
      // one's abort.
      forget(key, entry);
      entry.controller.abort(new Error('every query-embed caller gave up'));
    }
  }
}

/** `promise`, rejected as soon as `signal` aborts, without cancelling `promise` itself. */
function ownAbort<T>(promise: Promise<T>, signal: AbortSignal | undefined): Promise<T> {
  if (!signal) return promise;
  if (signal.aborted) return Promise.reject(signal.reason ?? new Error('query embed aborted'));
  return new Promise<T>((resolve, reject) => {
    const onAbort = () => reject(signal.reason ?? new Error('query embed aborted'));
    signal.addEventListener('abort', onAbort, { once: true });
    promise.then(
      value => { signal.removeEventListener('abort', onAbort); resolve(value); },
      err => { signal.removeEventListener('abort', onAbort); reject(err); },
    );
  });
}

/** Drop every entry an engine cached under `tag` (its unique cache tag, engine-gateway.ts) when it closes. */
export function dropQueryEmbeddingsTagged(tag: string): void {
  for (const key of entries.keys()) if (key.includes(tag)) entries.delete(key);
  // A call already in flight for that engine is not aborted: its waiters still
  // get their vectors, and `released` keeps them out of the cache. Dropping the
  // entry only stops a later caller from joining a released engine's call.
  for (const key of inFlight.keys()) if (key.includes(tag)) inFlight.delete(key);
}

/** @internal exported for tests: the cache keys, oldest first. */
export function __queryEmbedCacheKeysForTests(): string[] {
  return [...entries.keys()];
}

/** @internal exported for tests: the keys whose provider call is in flight. */
export function __queryEmbedInFlightKeysForTests(): string[] {
  return [...inFlight.keys()];
}

/** @internal exported for tests: how many callers wait on a provider call. */
export function __queryEmbedInFlightWaitersForTests(): number {
  let total = 0;
  for (const entry of inFlight.values()) total += entry.waiters;
  return total;
}

export function clearQueryEmbedCache(): void {
  entries.clear();
  // Waiters keep the promise they already hold (they get their vector, which
  // the generation counter keeps out of the new cache); a caller arriving
  // after the clear starts its own call.
  inFlight.clear();
  generation++;
}
