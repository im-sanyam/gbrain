**Keyword search on the embedded engine answers about 3% faster.**

### Changed
- On the embedded engine (PGLite), a keyword search used to ask, for every chunk the query matched, whether its page had a newer timeline entry. That question cost about a third of the query's database time, and the any-word retry that fills an under-filled keyword arm matches almost every chunk. The engine now asks it only for the pages it returns. The same pages, in the same order, with the same "stale" flag. On a 1,500-page brain, warm `search` p50 fell from 81.8 ms to 79.4 ms, and the keyword statement alone fell from 39.8 ms to 27.0 ms.
