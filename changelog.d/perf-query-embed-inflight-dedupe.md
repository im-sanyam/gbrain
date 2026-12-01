**Two concurrent identical query embeddings now share one provider call.**

### Changed
- `gateway.embedQuery` memoizes the in-flight provider call per query-embed cache key, not only the resolved vector, so an agent's AND/OR prefetch or a `query` escalation that repeats a query pays for one embedding instead of one per caller. Each caller still receives its own copy. A caller's abort or timeout releases only its own wait (the shared call is aborted once the last waiter gives up), a failed call rejects every waiter with the provider's real error and leaves the map so the next caller retries, a cache clear drops in-flight entries so a pre-clear call never serves a post-clear caller, and per-engine close drops only that engine's in-flight entries.
