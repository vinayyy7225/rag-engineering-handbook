# How to Index E-commerce Product Catalogs for RAG: A Platform-Neutral TypeScript Pipeline

*By Knogents Team · Guide 19 of the RAG Engineering Handbook*

A product search index should understand that a waterproof hiking jacket and a rain shell may describe similar products, but it must also know whether a particular variant is compatible with the shopper's requirements. A vector similarity score is not a substitute for an exact SKU, a size, a currency, or a verified stock status.

This guide builds a catalog indexing layer for retrieval-augmented generation (RAG) that can accept normalized records from CSV exports, product information management (PIM) systems, commerce APIs, or structured product pages. It focuses on identity, schema validation, typed filters, source ownership and safe snapshot reconciliation. The example is independent of any specific commerce API or Knogents production code.

For Shopify-specific live variant lookup and GraphQL integration, see [Guide 03: Shopify product catalog RAG](./shopify-product-rag.md). This article instead addresses the offline indexing contract shared across platforms.

## 1. Separate the searchable catalog from the transaction system

```mermaid
flowchart TD
    A[CSV / PIM / authorized commerce API] --> B[Platform adapter]
    B --> C[Validate normalized variant records]
    C --> D[Reconcile complete versioned snapshot]
    D --> E[Stable descriptive text and typed attributes]
    E --> F[Scoped search index]
    Q[Shopper query] --> G[Extract constraints]
    G --> F
    F --> H[Candidate variants]
    H --> I[Authoritative live offer lookup when available]
    I --> J[Answer with verified facts or uncertainty]
```

Use three different data classes:

| Data class | Examples | Storage and retrieval |
| --- | --- | --- |
| Identity | Source variant ID, product group ID, seller, SKU | Exact matching and relational keys |
| Descriptive facts | Material, size, compatibility, category, description | Search text and typed filters |
| Volatile offer facts | Price, inventory, currency, discounts, purchasability | Authoritative offer service or explicitly dated snapshot |

A SKU is usually a merchant-managed identifier, not a globally unique primary key. It can be reused, missing, or duplicated. Use a stable source variant ID within an authenticated catalog scope; report ambiguous SKU matches instead of arbitrarily picking one. A product group is useful for display, not as a replacement for variant identity.

For example, a fictional catalog contains two laptop sleeves with the same product name but distinct compatibility ranges. A question about a 14-inch device should retrieve the correct variant only after the compatibility constraint is applied. A query asking for an item under $30 additionally needs a current offer check in the right currency and market. Do not embed a historical price and later present it as current.

## 2. Normalize different sources into a shared contract

| Source | Adapter responsibility |
| --- | --- |
| CSV or Excel | Preserve header meanings, leading zeros in identifiers, row references and declared units. Reject malformed required fields. |
| PIM or ERP | Map stable external IDs, publication flags, localized descriptions and variant relationships. |
| Commerce API | Paginate completely, respect authorization and rate limits, and use platform-specific deletion semantics. |
| Product page JSON-LD | Extract published Product and ProductGroup records; distinguish variant IDs from page URLs. |

Google's [product variant structured data documentation](https://developers.google.com/search/docs/appearance/structured-data/product-variants/) is a useful reference for product and variant relationships, not a guarantee that public markup is accurate or complete. Product feeds can also contain offer data, but a merchant's current transaction system remains authoritative. See [Merchant API product management](https://developers.google.com/merchant/api/guides/products/overview) for an example of feed lifecycle and volatile attributes.

Do not silently interpret a blank stock field as zero or an unknown size as a match. Keep locale and market separate, normalize units with an explicit conversion policy, and preserve case-sensitive identifiers unless the source defines a case-insensitive contract. A comma-separated export requires a real CSV parser that understands quoted fields, newlines and encodings. The reference code starts after that parsing boundary; [Guide 01](./excel-csv-rag.md) covers table context preservation.

## 3. Implement a snapshot planner and deterministic candidate filter

The following dependency-free TypeScript reference uses a single authenticated catalog scope at a time. It validates complete snapshots before producing a mutation plan, treats equal or older revisions as stale, preserves existing records when the fetch is incomplete, and excludes volatile offer facts from the search text. It is intentionally not a database or network client. Its normalized input is assumed to have passed runtime schema decoding at the adapter boundary.

Save the complete next code block as `catalog-index.ts`.

```ts
export {};
type Scope = { tenant: string; catalog: string; market: string; locale: string };
type Variant = {
  id: string; groupId: string; sku: string; title: string; description: string;
  category: string; attributes: Record<string, string>; published: boolean;
  priceMinor?: number; currency?: string; stock?: number;
};
type Entry = { scope: string; id: string; groupId: string; sku: string;
  category: string; attributes: Record<string, string>; text: string };
type Snapshot = { scope: Scope; revision: number; complete: boolean; rows: Variant[] };
type Plan = { revision: number; upserts: Entry[]; deletes: string[] };
function required(s: string): string {
  if (typeof s !== 'string' || !s.trim()) throw new Error('Missing required string');
  return s.trim();
}
function scopeKey(s: Scope): string {
  return JSON.stringify([s.tenant, s.catalog, s.market, s.locale].map(required));
}
function canonicalAttributes(a: Record<string, string>): Record<string, string> {
  const entries = Object.entries(a).map(([k, v]) => [required(k).toLowerCase(), required(v)] as const);
  entries.sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0);
  if (new Set(entries.map(([k]) => k)).size !== entries.length) throw new Error('Duplicate attribute');
  return Object.fromEntries(entries);
}
function normalize(scope: string, row: Variant): Entry {
  const id = required(row.id), groupId = required(row.groupId);
  const title = required(row.title), category = required(row.category);
  const attributes = canonicalAttributes(row.attributes);
  const sku = row.sku.trim();
  const text = JSON.stringify({ title, description: row.description.trim(), category, attributes });
  return { scope, id, groupId, sku, category, attributes, text };
}
function planSnapshot(authScope: Scope, currentRevision: number,
  current: readonly Entry[], incoming: Snapshot): Plan {
  const scope = scopeKey(authScope);
  if (scopeKey(incoming.scope) !== scope) throw new Error('Scope mismatch');
  if (!Number.isSafeInteger(currentRevision) || currentRevision < 0 ||
      !Number.isSafeInteger(incoming.revision) || incoming.revision <= currentRevision)
    throw new Error('Stale or invalid revision');
  if (!incoming.complete) throw new Error('Incomplete snapshot');
  const old = new Map<string, Entry>();
  for (const item of current) {
    if (item.scope !== scope || old.has(item.id)) throw new Error('Invalid existing index');
    old.set(item.id, item);
  }
  const seen = new Set<string>();
  const next = new Map<string, Entry>();
  for (const row of incoming.rows) {
    const entry = normalize(scope, row);
    if (seen.has(entry.id)) throw new Error('Duplicate variant ID');
    seen.add(entry.id);
    if (row.published === true) next.set(entry.id, entry);
    else if (row.published !== false) throw new Error('Invalid publication flag');
  }
  const upserts = [...next.values()].filter(e => JSON.stringify(e) !== JSON.stringify(old.get(e.id)));
  const deletes = [...old.keys()].filter(id => !next.has(id));
  return { revision: incoming.revision, upserts, deletes };
}
type Constraints = { sku?: string; category?: string; attributes?: Record<string, string> };
function candidates(authScope: Scope, rows: readonly Entry[], c: Constraints): Entry[] {
  const scope = scopeKey(authScope);
  const attrs = canonicalAttributes(c.attributes ?? {});
  const fold = (s: string) => s.trim().toLowerCase();
  return rows.filter(e => e.scope === scope &&
    (c.sku === undefined || (c.sku.trim() !== '' && e.sku === c.sku.trim())) &&
    (c.category === undefined || fold(e.category) === fold(c.category)) &&
    Object.entries(attrs).every(([k, v]) => Object.hasOwn(e.attributes, k) && fold(e.attributes[k]) === fold(v)));
}
function exactSku(authScope: Scope, rows: readonly Entry[], sku: string) {
  const matches = candidates(authScope, rows, { sku });
  return matches.length === 1 ? { kind: 'unique' as const, entry: matches[0] } :
    { kind: matches.length ? 'ambiguous' as const : 'not-found' as const };
}

// Synthetic fixtures; no merchant credentials or external services needed.
let passed = 0;
function check(ok: boolean, name: string) {
  if (!ok) throw new Error('FAIL: ' + name);
  passed++; console.log('PASS: ' + name);
}
function throws(fn: () => unknown, name: string) {
  let failed = false; try { fn(); } catch { failed = true; } check(failed, name);
}
const scope = { tenant: 'merchant-a', catalog: 'main', market: 'US', locale: 'en-US' };
const other = { ...scope, tenant: 'merchant-b' };
const a: Variant = { id: 'v1', groupId: 'g1', sku: '0014', title: 'Laptop sleeve',
  description: 'Padded recycled fabric', category: 'Accessories', attributes: { Size: '14 in', Color: 'Black' },
  published: true, priceMinor: 2900, currency: 'USD', stock: 5 };
const b: Variant = { ...a, id: 'v2', sku: '0015', attributes: { Size: '15 in', Color: 'Blue' } };
const snap = (rows: Variant[], revision = 2): Snapshot => ({ scope, revision, complete: true, rows });
const initial = planSnapshot(scope, 0, [], snap([a, b]));
const entries = initial.upserts;
check(entries.length === 2, 'initial variants indexed');
check(initial.deletes.length === 0, 'initial deletion list empty');
check(entries[0].sku === '0014', 'leading zero SKU retained');
check(!entries[0].text.includes('2900') && !entries[0].text.includes('USD'), 'offer fields excluded');
check(planSnapshot(scope, 2, entries, snap([{ ...a, stock: 0, priceMinor: 4900 }, b], 3)).upserts.length === 0, 'offer-only update unchanged');
check(planSnapshot(scope, 2, entries, snap([{ ...a, title: 'Premium sleeve' }, b], 3)).upserts.length === 1, 'description change upsert');
check(planSnapshot(scope, 2, entries, snap([a], 3)).deletes[0] === 'v2', 'missing variant deleted in complete snapshot');
check(planSnapshot(scope, 2, entries, snap([a, { ...b, published: false }], 3)).deletes[0] === 'v2', 'unpublished variant removed');
check(planSnapshot(scope, 2, entries, snap([], 3)).deletes.length === 2, 'explicit complete empty snapshot');
throws(() => planSnapshot(scope, 2, entries, { ...snap([], 3), complete: false }), 'incomplete snapshot rejected');
throws(() => planSnapshot(scope, 2, entries, snap([a], 2)), 'equal revision rejected');
throws(() => planSnapshot(scope, 2, entries, snap([a], 1)), 'older revision rejected');
throws(() => planSnapshot(other, 2, [], snap([a], 3)), 'foreign snapshot rejected');
throws(() => planSnapshot(scope, 2, entries, snap([a, { ...b, id: 'v1' }], 3)), 'duplicate variant ID rejected');
throws(() => planSnapshot(scope, 2, entries, snap([{ ...a, attributes: { Size: '14', size: '15' } }], 3)), 'ambiguous attribute rejected');
throws(() => planSnapshot(scope, 2, entries, snap([{ ...a, id: '' }], 3)), 'blank ID rejected');
check(candidates(scope, entries, { attributes: { size: '14 IN', color: 'black' } }).length === 1, 'combined filters');
check(candidates(scope, entries, { attributes: { weight: '2 kg' } }).length === 0, 'unknown attribute does not match');
check(candidates(other, entries, {}).length === 0, 'tenant filter');
check(candidates({ ...scope, market: 'GB' }, entries, {}).length === 0, 'market filter');
check(exactSku(scope, entries, '0014').kind === 'unique', 'unique SKU');
check(exactSku(scope, entries, '14').kind === 'not-found', 'no lossy SKU coercion');
check(exactSku(scope, entries, '').kind === 'not-found', 'empty SKU not matched');
const dup = planSnapshot(scope, 0, [], snap([a, { ...b, sku: a.sku }])).upserts;
check(exactSku(scope, dup, '0014').kind === 'ambiguous', 'duplicate SKU is ambiguous');
check(planSnapshot(scope, 2, entries, snap([{ ...a, attributes: { Color: 'Black', Size: '14 in' } }, b], 3)).upserts.length === 0, 'attribute ordering stable');
console.log(`${passed} fixture checks passed`);
```

Run with Node.js 22 and TypeScript 5.x (or a compatible environment):

```bash
npx tsc catalog-index.ts --strict --target ES2022 --module commonjs --outDir dist
node dist/catalog-index.js
```

Expected final line: `25 fixture checks passed`. The example does not call an embedding model. It produces normalized searchable entries and deterministic candidate constraints that a production search adapter can consume.

### Expected behavior

| Event | Index mutation |
| --- | --- |
| New published variant | Insert descriptive record |
| Price changes from 29 to 49 | No descriptive re-embedding needed |
| Material or compatibility changes | Update descriptive record |
| SKU changes | Update exact-match metadata; reuse embedding if text unchanged |
| Partial feed fetch fails | Reject entire snapshot; preserve current index |
| Variant missing from authoritative complete snapshot | Delete scoped record |

## 4. Build a durable indexing pipeline

The example compares canonical records in memory. For a large catalog, store a content fingerprint of the canonical text and a separate metadata revision. Include embedding model identity, dimensions, serializer version and language in the embedding cache key. If only SKU changes, update lexical metadata without regenerating the vector. If the model changes, stage a new index generation rather than mixing incompatible vectors.

A database schema might have a catalog table keyed by tenant, catalog, market and locale; a variant table keyed by that scope plus stable variant ID; an attribute table for typed facets; and a versioned vector table for descriptive text. Enforce scope in foreign keys and retrieval policies. The trusted scope comes from server-side authentication, never a value proposed by the model. See [Guide 12](./multi-tenant-rag-architecture.md) for authorization boundaries and row-level security.

A production snapshot job should stage and validate the entire feed, generate vectors for changed texts, and atomically commit the new catalog revision only if the old revision still matches. Concurrent workers need compare-and-swap or transaction locking. If vector indexing runs in a different system, use versioned generations with an atomic active pointer, an outbox, retries and reconciliation. A memory plan alone does not provide atomicity. See [Guide 09](./website-data-auto-sync.md).

Completeness is not just a Boolean provided by an untrusted adapter: establish it through successful pagination, an upstream snapshot token or manifest, row counts where available, and a deletion sanity threshold. Require explicit approval or a second fetch for anomalous mass deletions. Keep tombstones or a revision watermark for out-of-order events; incremental events should not use this full-snapshot deletion algorithm.

## 5. Retrieve candidates without relaxing shopper constraints

For natural-language discovery, combine semantic ranking with lexical matches for product names, model numbers and SKUs. Parse explicit constraints into a validated schema. Apply exact compatibility, market and category filters in the authorized candidate query. If the shopper requests waterproof protection and the record only says water-resistant, do not silently treat them as equivalent. If a constraint cannot be interpreted, ask a clarifying question.

For large indexes, prefilter when feasible; approximate nearest-neighbor search with post-filtering may return too few eligible candidates. Measure filtered recall, increase candidate depth or use iterative scans where supported. Re-rank only authorized records. [Guide 13](./hybrid-rag-search.md) provides a hybrid ranking implementation.

After retrieval, check live availability and price by exact source variant ID, not title. Validate market, currency, seller, quantity and response freshness. A price filter should operate on an authoritative offer source, including currency and tax semantics; never compare unlike currencies as integers. If the offer system fails, return descriptive information only and clearly say that price or availability could not be verified. If only a static export exists, disclose its date and direct the shopper to the store for current terms.

Group variants for presentation after filtering, not before. A family-level recommendation can then show the matching sizes and colors without substituting an unavailable or incompatible variant. Source links should come from validated catalog metadata on approved domains, not from free-form generated URLs.

## 6. Evaluate catalog-specific failure modes

| Evaluation question | Expected behavior |
| --- | --- |
| Find SKU 0014 | Exact identifier; no conversion to 14 |
| Find black sleeve for 14-inch laptop | Both attributes must match |
| Is it under $30 today? | Check current offer; abstain if unavailable |
| Does a missing specification prove incompatibility? | No; communicate unknown information |
| Can a deleted product reappear after a failed refresh? | It must not be served from an obsolete active generation |
| Can merchant A retrieve merchant B's same SKU? | Never under the authorized scope |

Track variant-level Recall@K, exact-SKU resolution, constraint violation rate, stale offer claim rate, index lag and unauthorized retrieval rate. Segment by market, language, product category and rare SKU patterns. A human-reviewed relevance set should cover hard negatives, aliases, incomplete fields and group-level versus variant-level intents. [Guide 16](./rag-retrieval-evaluation.md) describes retrieval and answer evaluation metrics.

## 7. Applying catalog RAG to Knogents

The [Knogents e-commerce chatbot overview](https://knogents.com/solutions/ai-chatbot-for-ecommerce) describes separate integration paths for Shopify and other storefronts. For a recommendation-oriented workflow, see [AI product recommendations](https://knogents.com/solutions/ai-product-recommendations). Stores whose catalogs are maintained in workbooks can also read the [Excel and CSV chatbot training guide](https://knogents.com/blog/how-to-train-ai-chatbot-on-excel-csv).

The reference implementation above is a standalone educational example, not a claim that Knogents uses the same schema or supports live offer APIs on every platform.

## Conclusion

Treat a product catalog as a collection of versioned, scoped identities and typed facts rather than a pile of text. Preserve the source relationships, reconcile only authoritative snapshots, and let semantic retrieval find candidates without overriding hard constraints. Keep purchasing decisions tied to verified offer data. This makes catalog indexing more maintainable and gives developers concrete failure modes to test before deploying a shopping assistant.

**Next:** [Guide 20 — Reducing token costs in RAG pipelines](./rag-token-optimization.md).
