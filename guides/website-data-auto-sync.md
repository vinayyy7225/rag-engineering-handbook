# Automatic Website Data Synchronization for RAG Chatbots: Incremental Re-indexing with TypeScript

**Knogents Team Guides · 09/20**

Imagine a customer asks a chatbot how long they have to return an order. The website says 14 days, but the chatbot confidently says 30. Both statements may have originated from the business's own website; the difference is that the vector index still contains an older version of the return policy.

This is a freshness failure, not necessarily a language model failure. A retrieval-augmented generation (RAG) system needs to maintain its indexed sources after initial ingestion, not just retrieve them successfully.

This guide implements an incremental website synchronization worker in TypeScript. It separates HTTP change detection from semantic content changes, prepares replacement chunks before publication, and uses an atomic compare-and-swap contract to prevent two workers from publishing competing revisions. The example is intentionally independent of the private Knogents application code.

If you have not built the initial ingestion pipeline yet, start with [Building a RAG Chatbot Using Website Data](./website-rag-chatbot.md). For a managed approach to connecting a website or help center, see the [Knogents website data training guide](https://knogents.com/blog/how-to-train-ai-chatbot-on-website-data).

## 1. Why full re-indexing on every schedule is wasteful

Suppose a documentation website contains 1,000 pages, with eight chunks per page. On a particular day, only 20 pages change. Re-embedding every page would generate 8,000 chunk embeddings; rebuilding just the changed pages would generate 160, assuming the same number of chunks per page. That is 98% fewer chunk embeddings in this illustrative workload, not a measured benchmark or guaranteed reduction in total cost. The crawler must still discover changes, and requests, extraction, storage and retrieval have their own costs.

The deeper problem is consistency. Deleting old vectors before replacements are ready introduces a window in which a page cannot be retrieved. Appending replacement vectors without retiring the old revision may produce answers that combine incompatible policies.

| Strategy | Work per sync | Failure behavior |
|---|---|---|
| Delete and rebuild everything | All pages | Potential retrieval outage |
| Append changed content | Changed pages | Old and new facts may coexist |
| Stage and atomically publish | Changed pages | Old revision remains active until replacement is ready |

## 2. Synchronization architecture

```mermaid
flowchart TD
    A[Scheduled job] --> B[Discover approved source URLs]
    B --> C[Queue due source jobs]
    C --> D[Read current revision and validators]
    D --> E[Conditional HTTP request]
    E --> F{Response}
    F -->|304| G[Refresh checked timestamp]
    F -->|200| H[Extract and fingerprint content]
    F -->|Retryable or ambiguous| I[Preserve state and retry]
    F -->|Validated 410| J[Deactivate source]
    H --> K{Fingerprint changed?}
    K -->|No| G
    K -->|Yes| L[Prepare chunks and embeddings]
    L --> M[Atomic version check and publish]
    J --> M
    G --> M
    M --> N[Active retrieval revision]
```

A scheduler is responsible for when to run; a worker is responsible for what to change. Keep the two separate so a failed job can be retried independently without starting a full site crawl. A source identity should include its workspace and stable URL, and in a multi-agent system also include the relevant agent or knowledge-base identifier when authorization boundaries require it.

Discovery is an upstream concern. [Guide 04](./xml-sitemap-extraction.md) explains how to turn XML indexes into URL inventories. [Guide 10](./building-xml-sitemap-finder.md) explains how to locate sitemap endpoints. A sitemap is a discovery signal, not a complete or authoritative deletion feed.

## 3. HTTP validators are not content fingerprints

An HTTP ETag is an opaque representation validator; a Last-Modified value is a server-supplied time. Send `If-None-Match` when an ETag is available, otherwise use `If-Modified-Since`. A valid `304 Not Modified` can avoid transferring and parsing the response body. Read the details in [RFC 9110: HTTP Semantics](https://www.rfc-editor.org/rfc/rfc9110).

A `200 OK` does not necessarily imply the chatbot's knowledge changed. Navigation, footer dates and styling can change while the main policy text stays identical. Hash the normalized extracted content and any metadata that affects the index. Include extraction, chunking and embedding configuration in the fingerprint so that changes to the pipeline trigger a rebuild even when the page itself is unchanged.

Use a stable representation: the same request language, rendering mode and authorization context. Validators cannot safely be shared across unrelated representations or tenants. A sitemap `lastmod` field can help prioritize work but is not an HTTP validator. Periodic unconditional checks are appropriate for origins with unreliable validators.

## 4. What happens when a page disappears?

| Observation | Reference worker policy | Production consideration |
|---|---|---|
| 200 with usable content | Compare fingerprint; rebuild only if needed | Detect soft 404 and unexpected login pages |
| 304 | Keep revision; refresh check time | Only accept when a conditional request was sent |
| 404 | Defer; keep existing revision temporarily | Confirm across attempts; enforce stale-content limits |
| 410 | Deactivate source | Verify response came from the intended origin |
| 429 / 503 | Defer without modifying source | Backoff, jitter, Retry-After and retry budget |
| Timeout or extraction failure | Propagate failure without publication | Alert and retry within a bounded policy |
| Missing from sitemap | No immediate deletion | Require a complete inventory and independent confirmation |

Retaining an old revision is not permission to answer with it forever. Retrieval must enforce freshness and access policies: for example, stop serving an expired refund or compliance policy and escalate rather than quote stale text. Explicit owner deletion or authorization revocation must override ordinary retry behavior immediately.

## 5. TypeScript reference implementation

Requires Node.js 22 or another compatible runtime with Web Crypto, and TypeScript. Save this block as `sync.ts`. It starts after the network and HTML extraction boundary. The fetch adapter returns a typed response, the prepare adapter generates chunks and vectors, and the store must implement an atomic publication contract. No network or model API is called by the test fixtures.

The example uses SHA-256 to fingerprint a JSON tuple rather than concatenating fields with an ambiguous separator. It tracks the committed validators only after a successful publication. A configuration identifier must change when the extraction, chunking, embedding model, dimension or other index-affecting settings change.

```typescript
export type Source = { workspace: string; url: string };
export type Snapshot = { version: number; config: string; digest: string | null;
  revision: string | null; etag?: string; modified?: string; checkedAt: number };
export type FetchResult = { status: 200; title: string; text: string;
  etag?: string; modified?: string } | { status: 304 | 404 | 410 | 429 | 503 };
export type Chunk = { text: string; vector: number[] };
export type Store = {
  read(source: Source): Promise<Snapshot | undefined>;
  // Atomically compare version, insert new chunks, and swap the active revision.
  commit(source: Source, expected: number, next: Snapshot, chunks?: Chunk[]): Promise<boolean>;
};
export type Dependencies = { store: Store;
  fetchPage(source: Source, headers: Record<string, string>): Promise<FetchResult>;
  prepare(title: string, text: string): Promise<Chunk[]>;
};
export function conditionalHeaders(old: Snapshot | undefined, config: string) {
  const headers: Record<string, string> = {};
  if (old?.revision && old.config === config) {
    if (old.etag) headers['If-None-Match'] = old.etag;
    else if (old.modified) headers['If-Modified-Since'] = old.modified;
  }
  return headers;
}
async function digest(value: string) {
  const bytes = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(value));
  return Array.from(new Uint8Array(bytes), b => b.toString(16).padStart(2, '0')).join('');
}
export async function syncPage(source: Source, config: string, now: number, d: Dependencies) {
  if (!source.workspace || !config || !Number.isFinite(now)) throw Error('Invalid sync input');
  const old = await d.store.read(source);
  const expected = old?.version ?? 0;
  const headers = conditionalHeaders(old, config);
  const result = await d.fetchPage(source, headers);
  async function commit(next: Omit<Snapshot, 'version'>, outcome: string, chunks?: Chunk[]) {
    const ok = await d.store.commit(source, expected, { ...next, version: expected + 1 }, chunks);
    return ok ? outcome : 'conflict';
  }
  if (result.status === 304) {
    if (!old?.revision || !Object.keys(headers).length) throw Error('Unexpected 304');
    return commit({ ...old, checkedAt: now }, 'not-modified');
  }
  if (result.status === 410) {
    // Only a trusted, validated origin response reaches this adapter.
    return commit({ config, digest: null, revision: null, checkedAt: now }, 'removed');
  }
  if (result.status !== 200) return 'deferred'; // preserve old state; retry or review
  const title = result.title.trim();
  const text = result.text.trim();
  if (!text) throw Error('Empty extraction; refusing replacement');
  const hash = await digest(JSON.stringify([config, title, text]));
  const next = { config, digest: hash, checkedAt: now, etag: result.etag, modified: result.modified };
  if (old?.revision && old.digest === hash && old.config === config) {
    return commit({ ...next, revision: old.revision }, 'unchanged');
  }
  const chunks = await d.prepare(title, text);
  if (!chunks.length || chunks.some(c => !c.text.trim() || !c.vector.length ||
      c.vector.some(n => !Number.isFinite(n)) || c.vector.length !== chunks[0].vector.length)) {
    throw Error('Invalid prepared chunks');
  }
  // Versioned identifier avoids reactivating a retired revision after a rollback.
  return commit({ ...next, revision: `${expected + 1}:${hash}` }, 'updated', chunks);
}
```

## 6. Reproduce the fixture tests

Save the following block as `sync.test.cjs` next to `sync.ts`. The fixture store uses a map keyed by workspace and URL, with a synchronous compare-and-swap inside its async commit method. Vectors are synthetic; these tests evaluate synchronization behavior, not semantic relevance.

```javascript
const assert = require('node:assert/strict');
const { syncPage } = require('./sync.js');
const key = s => JSON.stringify([s.workspace, s.url]);
const states = new Map(), revisions = new Map();
const store = {
  async read(s) { return states.get(key(s)); },
  async commit(s, expected, next, chunks) {
    if ((states.get(key(s))?.version ?? 0) !== expected) return false;
    if (chunks) revisions.set(JSON.stringify([key(s), next.revision]), chunks);
    states.set(key(s), next); return true;
  }
};
const s = { workspace: 'a', url: 'https://example.com/returns' };
let response = { status: 200, title: 'Returns', text: 'Return within 30 days.', etag: '"v1"' };
let seen, builds = 0, fail = false;
const deps = { store, async fetchPage(_s,h) { seen = h; return response; },
  async prepare(_t,text) { builds++; if (fail) throw Error('embedding failed'); return [{ text, vector: [1, 2] }]; } };
let n = 0;
async function check(name, f) { await f(); n++; console.log('PASS', name); }
(async () => {
  await check('initial indexing', async () => { assert.equal(await syncPage(s,'v1',1,deps),'updated'); assert.equal(builds,1); });
  await check('conditional request and 304', async () => { response={status:304}; assert.equal(await syncPage(s,'v1',2,deps),'not-modified'); assert.equal(seen['If-None-Match'],'"v1"'); assert.equal(builds,1); });
  await check('same content new ETag', async () => { response={status:200,title:'Returns',text:'Return within 30 days.',etag:'"v2"'}; assert.equal(await syncPage(s,'v1',3,deps),'unchanged'); assert.equal(builds,1); assert.equal((await store.read(s)).etag,'"v2"'); });
  await check('embedding failure keeps old state and validator', async () => { const before=await store.read(s); response={status:200,title:'Returns',text:'Return within 14 days.',etag:'"v3"'}; fail=true; await assert.rejects(syncPage(s,'v1',4,deps)); fail=false; assert.deepEqual(await store.read(s),before); });
  await check('retry publishes changed content', async () => { const before=await store.read(s); assert.equal(await syncPage(s,'v1',5,deps),'updated'); assert.notEqual((await store.read(s)).revision,before.revision); assert.equal(seen['If-None-Match'],'"v2"'); });
  await check('configuration change forces rebuild', async () => { assert.equal(await syncPage(s,'v2',6,deps),'updated'); assert.deepEqual(seen,{}); });
  await check('empty extraction rejected', async () => { const before=await store.read(s); response={status:200,title:'Returns',text:'  '}; await assert.rejects(syncPage(s,'v2',7,deps)); assert.deepEqual(await store.read(s),before); });
  for (const status of [404,429,503]) await check(`HTTP ${status} defers without mutation`, async () => { const before=await store.read(s); response={status}; assert.equal(await syncPage(s,'v2',8,deps),'deferred'); assert.deepEqual(await store.read(s),before); });
  await check('concurrent worker loses compare-and-swap', async () => { response={status:200,title:'Returns',text:'New policy'}; const out=await Promise.all([syncPage(s,'v2',9,deps),syncPage(s,'v2',9,deps)]); assert.deepEqual(out.sort(),['conflict','updated']); });
  await check('tenant isolation', async () => { const other={...s,workspace:'b'}; assert.equal(await store.read(other),undefined); assert.equal(await syncPage(other,'v2',10,deps),'updated'); assert.equal((await store.read(other)).version,1); });
  await check('410 deactivates only the requested source', async () => { response={status:410}; assert.equal(await syncPage(s,'v2',11,deps),'removed'); assert.equal((await store.read(s)).revision,null); assert.ok((await store.read({...s,workspace:'b'})).revision); });
  await check('unexpected 304 after removal rejected', async () => { response={status:304}; await assert.rejects(syncPage(s,'v2',12,deps)); });
  await check('invalid vectors rejected', async () => { response={status:200,title:'Returns',text:'New policy'}; await assert.rejects(syncPage(s,'v2',13,{...deps,prepare:async()=>[{text:'x',vector:[NaN]}]})); assert.equal((await store.read(s)).revision,null); });
  console.log(`${n} checks passed`);
})().catch(e=>{console.error(e);process.exitCode=1;});
```

Compile and run from a disposable example directory:

```bash
npm init -y
npm install -D typescript
npx tsc --strict --target ES2022 --module commonjs sync.ts
node sync.test.cjs
```

Observed local results (Node.js 22.16.0, TypeScript 5.8.3): all 15 fixture checks passed. The concurrency test ensures only one worker publishes when both read the same version. An embedding failure leaves the original ETag and active revision unchanged, allowing a subsequent retry to fetch the new content again.

## 7. Implementing publication in PostgreSQL and pgvector

The example store is an interface, not an actual database implementation. A relational design can use a source row and a separate immutable revision table:

| Entity | Important fields |
|---|---|
| `knowledge_sources` | workspace ID, source ID, canonical URL, active revision ID, version, validators, last successful check |
| `source_revisions` | workspace ID, source ID, revision ID, fingerprint, configuration ID, created time |
| `knowledge_chunks` | workspace ID, source ID, revision ID, chunk ordinal, content, vector, source metadata |
| `sync_attempts` | source ID, job ID, attempt time, status, retry time, error category |

Use composite foreign keys or equivalent enforced relationships so chunks cannot point to another tenant's revision. Apply row-level security and server-side authorization; never trust a workspace ID sent directly by a browser. Keep network requests and embedding calls outside a long-running database transaction.

For each prepared revision, begin a transaction, lock the source row or perform a conditional update against the expected version, insert the new revision and chunks, and publish the pointer. Roll back all writes on a version mismatch or insert failure. For an initial source, use an appropriate unique constraint and insert-on-conflict logic to prevent competing first writers. The source row must persist even when deactivated, otherwise resetting its version can introduce an ABA race.

A single retrieval query should select chunks joined to the active revision, with authorization applied before ranking. If using an external vector service that cannot participate in the same transaction, stage by revision, verify all vectors are visible, publish the authoritative manifest, then garbage-collect retired revisions only after in-flight readers and rollback requirements have been considered. Database isolation and the external index's consistency guarantees need integration tests.

### Worked example: a policy changes while a worker is running

| Time | Source | Active answer evidence |
|---|---|---|
| 09:00 | Version 7, 30-day policy | Version 7 |
| 09:05 | New HTML says 14 days; worker prepares version 8 | Version 7, subject to freshness policy |
| 09:06 | Embedding request fails | Version 7; error recorded |
| 09:10 | Retry prepares version 8 successfully | Version 7 until commit |
| 09:11 | Atomic publication succeeds | Version 8 only |

The original source URL stays the same. The revision identifier changes, so citations or response caches can identify exactly which content was used. Never cache answers across a policy revision without invalidation or revalidation.

## 8. Scheduling, inventory and safe crawling

- Queue only approved public origins and allowed paths. Apply robots directives, website permissions, rate limits and crawl budgets. Do not bypass authentication or access restrictions.
- Use per-origin concurrency controls and exponential backoff with jitter. Honor server-provided retry guidance where applicable. Prevent overlapping schedules from creating unbounded duplicate jobs.
- Validate every redirect and resolved address against network policy. Block private and reserved network targets for public crawlers, prevent DNS rebinding, bound response bytes and decompression, and enforce deadlines. The typed fetch adapter is not an SSRF defense.
- Use a complete, successful inventory before marking URLs missing; distinguish a broken sitemap from a removed page. Confirm canonical migrations, redirects and duplicates before merging identities.
- Set freshness budgets by information type. Release notes, live prices and security notices may require different policies than evergreen tutorials. Use authenticated live systems for transactional facts rather than trusting scheduled embeddings.
- Reconcile deletion, authorization and index cleanup independently of routine sync. Retired vectors must not remain retrievable merely because physical garbage collection is delayed.

## 9. Operational metrics and evaluation

| Metric | How to measure |
|---|---|
| Changed-content rate | Changed sources / successfully checked sources |
| Embedding avoidance rate | Compare newly embedded chunks against a full rebuild of the same inventory |
| Freshness lag | Time from known source change to successful publication |
| Stale active sources | Count sources beyond their permitted freshness window |
| Publication conflicts | Compare-and-swap conflicts / publication attempts |
| Retrieval regression | Evaluate questions before and after a controlled policy change |
| Deletion latency | Time from confirmed removal or revocation to retrieval exclusion |

Record failure rates separately from unchanged pages; a failed HTTP request should never count as successful freshness verification. Evaluate both the old and new policy queries and include a test where the updated answer is absent from all sources. See [RAG hallucination prevention](./rag-hallucination-prevention.md) for grounding and abstention techniques.

## 10. Frequently asked questions

**Does a website chatbot need fine-tuning whenever the website changes?** No. A typical RAG architecture can update its knowledge index without changing model weights. Model fine-tuning addresses a different set of requirements; see [RAG vs fine-tuning vs CAG](./rag-vs-fine-tuning-vs-cag.md).

**Should I sync every hour?** It depends on how quickly relevant content changes, acceptable staleness, site permissions, and processing capacity. Frequent scheduling alone does not guarantee fresh answers if jobs fail or the index is slow to publish.

**Can I reuse embeddings when only one paragraph changes?** Yes, if chunk identity, surrounding context, model configuration and authorization are preserved. Start with page-level atomic replacements; then add chunk-level reuse if profiling shows a meaningful benefit.

**Can I trust `lastmod` instead of crawling?** Treat it as a prioritization hint. The [Sitemaps protocol](https://www.sitemaps.org/protocol.html) distinguishes sitemap modification metadata from HTTP conditional validation. Verify critical sources independently.

## Conclusion

Incremental synchronization is about controlling what the chatbot can retrieve, not simply scheduling a scraper. Preserve committed validators, distinguish representation changes from content changes, publish complete revisions atomically and enforce freshness limits at query time.

For teams looking for a managed approach, the [Knogents knowledge base chatbot](https://knogents.com/knowledge-base-chatbot) and [Knogents RAG chatbot platform](https://knogents.com/rag-chatbot) describe scheduled website synchronization alongside other document sources. This independent example explains the engineering pattern; it does not assert that the platform implements this exact algorithm.

**Scope of verification:** The TypeScript worker and in-memory fixture suite were tested locally. Real HTTP requests, HTML extraction, database transactions, RLS, pgvector search, schedulers, and embedding services were not tested. The reference code is educational, not a production deployment or a benchmark of Knogents.
