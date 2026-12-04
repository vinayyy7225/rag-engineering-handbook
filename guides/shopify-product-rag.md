# Building a Shopify Product Catalog RAG Pipeline: Variant-Aware Retrieval and Live Stock Checks

*Engineering guide by Knogents Team · Guide 03 in the RAG Engineering series*

A shopping assistant that recommends the right shoe in the wrong size is not useful. A chatbot that quotes yesterday's sale price or recommends a discontinued variant can be even more costly. Retrieval-augmented generation (RAG) helps customers discover products using natural language, but a vector index alone cannot establish whether a particular Shopify variant can be purchased right now.

This guide builds a variant-aware retrieval baseline in TypeScript and describes how to extend it with embeddings, hybrid search, and the Shopify Storefront GraphQL API. The central design decision is to separate **catalog discovery** from **live commerce verification**.

## 1. Why product-level embeddings are not enough

Consider this fictional footwear catalog:

| Product | Color | Size | SKU | Example price | Example availability |
| --- | --- | --- | --- | --- | --- |
| Trail Runner | Black | 9 | TR-BLK-9 | USD 79 | Available |
| Trail Runner | Black | 9.5 | TR-BLK-95 | USD 89 | Unavailable |
| Trail Runner | Blue | 9.5 | TR-BLU-95 | USD 85 | Available |

A customer asks: “Do you have Trail Runner in black, size 9.5?”

A product-level embedding might retrieve the correct product but mix the available blue variant with the requested black one. A product price range or overall availability flag cannot establish the price or purchasability of the exact selected variant. The right unit of identity is the variant ID, not the product name, a guessed SKU, or an embedding similarity score.

Another failure arises when a price changes between indexing and retrieval. The chatbot might find a semantically perfect match and still quote an obsolete price. Keep time-sensitive commerce facts out of authoritative answer context until they have been checked against the store.

## 2. Architecture: two sources of truth

```mermaid
flowchart TD
    A[Published Shopify catalog] --> B[Normalize product and variant attributes]
    B --> C[Scoped catalog index]
    D[Customer question] --> E[Extract product and option constraints]
    E --> F[Hybrid candidate retrieval]
    C --> F
    F --> G{Exact variant identified?}
    G -->|No| H[Ask for clarification or return alternatives]
    G -->|Yes| I[Live Storefront API lookup]
    I --> J{Variant and price verified?}
    J -->|Yes| K[Grounded answer with source and currency]
    J -->|No| L[Explain unavailable or unverified status]
    M[Size charts and policy documents] --> N[Document RAG]
    N --> K
```

Use the catalog index for titles, descriptive attributes, materials, compatibility, and option names. Use a live commerce API for current price, currency, availability, and cart operations. Policy and sizing documents can be indexed separately, with citations to the corresponding source.

The [Knogents Shopify integration](https://knogents.com/integrations/shopify-chatbot) is an example of a managed shopping assistant combining live storefront tools with document-based knowledge. This guide provides an independent reference design; it does not reproduce Knogents' private implementation.

## 3. Choose the right Shopify data source

For buyer-facing product discovery, use the Storefront GraphQL API and the intended storefront publication and market. An authorized Admin GraphQL integration can be appropriate for background catalog synchronization, but administrative visibility must not be confused with customer visibility. Do not expose drafts, internal notes, costs, or unpublished products to shoppers.

A minimal Storefront query for a product page of results is:

```graphql
query CatalogPage($after: String, $country: CountryCode!) @inContext(country: $country) {
  products(first: 25, after: $after) {
    pageInfo { hasNextPage endCursor }
    nodes {
      id
      title
      description
      onlineStoreUrl
      variants(first: 50) {
        pageInfo { hasNextPage endCursor }
        nodes {
          id
          sku
          selectedOptions { name value }
        }
      }
    }
  }
}
```

Paginate both connections. For products with more than 50 variants, fetch subsequent variant pages using the product ID and variant cursor independently. Do not treat the first page of results as a complete catalog. Use the shop's configured API version, appropriate access credentials, bounded retries, and rate-limit handling. Keep server credentials out of the browser, indexed text, and prompts.

See Shopify's [Storefront Product reference](https://shopify.dev/docs/api/storefront/latest/objects/Product) and [contextual queries documentation](https://shopify.dev/docs/storefronts/headless/building-with-the-storefront-api/in-context). The GraphQL snippets illustrate the integration contract; they have not been sent to a live Shopify store in this example.

## 4. Normalize each variant into a retrieval record

One record per variant is a straightforward baseline. Attach the product identity and description to each record, together with that variant's own SKU and option values. Scope all records by tenant, shop, and market. In a real application the authenticated server context, not the user's prompt, determines those identifiers.

For a single-language store this simple model is enough for a starting example. Multi-language or buyer-specific catalogs should extend the scope with language, publication and relevant pricing/access context as required. Do not index private customer-specific prices in a shared catalog.

The implementation below deliberately uses a deterministic token-overlap baseline rather than pretending to implement vector search. It is dependency-free, compilable, and useful for testing identity and option matching before adding a real embedding provider. All query terms must match unless an exact SKU is provided; pass extracted product terms rather than the entire natural-language question. Option names and values are matched as whole normalized strings, so size `9` cannot match `9.5`.

Save as `catalog.ts`:

```typescript
type Scope = { tenantId: string; shopId: string; market: string };
type Option = { name: string; value: string };
type Variant = { id: string; sku: string | null; selectedOptions: Option[] };
type Product = { id: string; title: string; description: string;
  onlineStoreUrl: string | null; variants: Variant[] };
type CatalogRecord = Scope & { productId: string; variantId: string;
  sku: string | null; title: string; options: Option[]; text: string;
  sourceUrl: string | null };
type Request = { query: string; options?: Option[]; sku?: string };
type LiveVariant = { id: string; sku: string | null; selectedOptions: Option[]; availableForSale: boolean;
  price: { amount: string; currencyCode: string } };
type LiveLookup = (scope: Scope, variantId: string) => Promise<LiveVariant | null>;

const normalize = (s: string) => s.normalize('NFKC').trim().toLowerCase();
const words = (s: string) => normalize(s).match(/[\p{L}\p{N}]+/gu) ?? [];
const sameScope = (a: Scope, b: Scope) => a.tenantId === b.tenantId &&
  a.shopId === b.shopId && a.market === b.market;

export function buildRecords(scope: Scope, products: Product[]): CatalogRecord[] {
  const result: CatalogRecord[] = [];
  const seen = new Set<string>();
  for (const p of products) {
    for (const v of p.variants) {
      if (seen.has(v.id)) throw new Error('Duplicate variant ID');
      seen.add(v.id);
      const options = v.selectedOptions.map(o => ({ ...o }));
      result.push({ ...scope, productId: p.id, variantId: v.id,
        sku: v.sku, title: p.title, options, sourceUrl: p.onlineStoreUrl,
        text: [p.title, p.description, v.sku ? `SKU: ${v.sku}` : '',
          ...options.map(o => `${o.name}: ${o.value}`)].filter(Boolean).join('\n') });
    }
  }
  return result;
}

// Small deterministic baseline; replace with scoped hybrid retrieval at scale.
export function retrieve(records: CatalogRecord[], scope: Scope, request: Request,
  limit = 5): CatalogRecord[] {
  if (!Number.isSafeInteger(limit) || limit < 1) throw new Error('Invalid limit');
  const terms = [...new Set(words(request.query))];
  const sku = request.sku?.trim();
  const options = request.options ?? [];
  if (!sku && !terms.length && !options.length) return [];
  return records.filter(r => sameScope(r, scope))
    .filter(r => !sku || r.sku === sku)
    .filter(r => options.every(wanted => r.options.some(actual =>
      normalize(actual.name) === normalize(wanted.name) &&
      normalize(actual.value) === normalize(wanted.value))))
    .map(r => { const tokens = new Set(words(r.text));
      return { r, score: terms.filter(t => tokens.has(t)).length }; })
    .filter(x => sku || (terms.length ? x.score === terms.length : options.length > 0))
    .sort((a, b) => b.score - a.score || a.r.variantId.localeCompare(b.r.variantId))
    .slice(0, limit).map(x => x.r);
}

type Answer = { status: 'not_found' | 'ambiguous' | 'unverified' | 'unavailable' }
  | { status: 'verified'; variantId: string; title: string; options: Option[];
      price: LiveVariant['price']; sourceUrl: string | null; checkedAt: string };

export async function verifySelection(records: CatalogRecord[], scope: Scope,
  request: Request, lookup: LiveLookup): Promise<Answer> {
  // Need explicit SKU or complete option selection; discovery is not verification.
  const candidates = retrieve(records, scope, request, 2);
  if (!candidates.length) return { status: 'not_found' };
  if (candidates.length !== 1) return { status: 'ambiguous' };
  const r = candidates[0];
  const selected = request.options ?? [];
  if (!request.sku?.trim() && (!r.options.length || !r.options.every(o =>
    selected.some(s => normalize(s.name) === normalize(o.name) &&
      normalize(s.value) === normalize(o.value))))) return { status: 'ambiguous' };
  try {
    const live = await lookup(scope, r.variantId);
    if (!live || live.id !== r.variantId || typeof live.availableForSale !== 'boolean')
      return { status: 'unverified' };
    const optionsMatch = live.selectedOptions.length === r.options.length &&
      r.options.every(o => live.selectedOptions.some(s =>
        normalize(s.name) === normalize(o.name) && normalize(s.value) === normalize(o.value)));
    if (!optionsMatch || live.sku !== r.sku) return { status: 'unverified' };
    if (!live.availableForSale) return { status: 'unavailable' };
    if (!/^[0-9]+(?:\.[0-9]+)?$/.test(live.price.amount) ||
      !/^[A-Z]{3}$/.test(live.price.currencyCode)) return { status: 'unverified' };
    return { status: 'verified', variantId: r.variantId, title: r.title,
      options: r.options, price: { ...live.price }, sourceUrl: r.sourceUrl,
      checkedAt: new Date().toISOString() };
  } catch { return { status: 'unverified' }; }
}
```

The reference keeps prices and availability out of the structured index fields. Product descriptions are still untrusted merchant content and could contain old prices or instruction-like text; do not treat descriptions as authoritative for live commerce facts. In production, sanitize and bound text lengths and consider indexing shared product descriptions once when products have many variants.

The result status is an explicit contract. Only `verified` permits quoting the freshly returned price and selected variant. `ambiguous` asks the customer for a more precise choice; `not_found` indicates that this retrieval baseline found no matching candidate, not that the entire shop has no relevant product. `unverified` means a live check did not establish the requested facts. `unavailable` means the exact variant is currently not marked available for sale in the checked context.

## 5. Verify the exact variant through the Storefront API

The injected `LiveLookup` function should call Shopify using a server-authorized shop configuration and the same market and buyer context as the shopping session. A possible query is:

```graphql
query VerifyVariant($id: ID!, $country: CountryCode!) @inContext(country: $country) {
  node(id: $id) {
    ... on ProductVariant {
      id
      sku
      selectedOptions { name value }
      availableForSale
      price { amount currencyCode }
    }
  }
}
```

Map the response into `LiveVariant`, rejecting GraphQL errors, malformed data, and mismatched identities. The adapter is not included in the local reference code. The fixture tests use a mock instead of contacting a merchant store.

`availableForSale` is not an exact inventory count, a delivery promise, or a reservation. A variant may support backorders or pickup, and availability can change before checkout. Recheck in the cart flow, respect the selected quantity and market, and let Shopify's checkout determine final charges. A price should remain a decimal string with its returned currency, not a floating-point approximation or a hardcoded USD value.

For budget filtering, compare values using currency-aware decimal arithmetic after verification; never compare different currencies as if they were equivalent. For buyer-specific pricing, use the appropriate authenticated buyer context. See the [ProductVariant API reference](https://shopify.dev/docs/api/storefront/latest/objects/ProductVariant).

## 6. Add vector search without sacrificing exact matching

Once deterministic matching works, replace the lexical candidate step with a hybrid retrieval layer:

1. Parse the shopper's query into product intent, requested options, and optional SKU. Validate extracted fields; ask when they are ambiguous.
2. Apply the authenticated tenant/shop/publication/market filters at the database query level before returning candidates.
3. Retrieve semantic candidates using product description embeddings and lexical candidates using names, identifiers, and attributes. Combine rankings, for example with reciprocal rank fusion.
4. Enforce exact option and SKU constraints on candidates. For exhaustive exact lookups, query the structured index directly rather than relying on a limited vector top-K result.
5. Ask the customer to choose if multiple variants remain plausible. Never silently substitute a different size or color.
6. Fetch live facts for selected variants and generate a response grounded in those verified facts.

The example uses a small in-memory array, not a database or an embedding service. At production scale, apply tenant permissions at the data layer and maintain indexes on shop, variant ID, SKU, and normalized options. Keep raw source identifiers and a validated public source URL for citations.

## 7. Catalog updates and deletion handling

A fresh live lookup protects price and availability answers, but the discovery index must also remain current. Process product and variant updates through authenticated background jobs. Upsert records by a composite key such as `(tenantId, shopId, market, variantId)` and remove variants no longer present in the eligible catalog.

Webhook deliveries can be repeated or arrive out of order. Verify signatures over the raw request body, deduplicate event deliveries, queue processing, and retrieve the latest authorized source state. Periodic reconciliation is necessary even when webhooks are enabled. Never delete records just because one API page was incomplete or a partial sync failed; finalize removals only after an authoritative completed reconciliation or a verified deletion event. For a large catalog, consider versioned index generations and atomic activation of a completed snapshot.

Avoid re-embedding text merely because a price or availability flag changed. A content hash of normalized stable attributes can help identify which embeddings need updating. Keep metadata updates separate. See [Shopify's webhook documentation](https://shopify.dev/docs/apps/build/webhooks) for delivery verification and reconciliation guidance.

## 8. Reproduce the reference tests

The following fixture tests exercise the TypeScript example without a real store, secret, or paid API. Save as `catalog.test.ts` next to `catalog.ts`:

```typescript
import { buildRecords, retrieve, verifySelection } from './catalog';
const scope = { tenantId: 'tenant-a', shopId: 'shop-a', market: 'US' };
const other = { ...scope, tenantId: 'tenant-b' };
const market = { ...scope, market: 'CA' };
const product = { id: 'p1', title: 'Trail Runner', description: 'Breathable mesh running shoe',
  onlineStoreUrl: 'https://example.com/products/trail-runner', variants: [
    { id: 'v1', sku: 'TR-BLK-9', selectedOptions: [{ name: 'Color', value: 'Black' }, { name: 'Size', value: '9' }] },
    { id: 'v2', sku: 'TR-BLK-95', selectedOptions: [{ name: 'Color', value: 'Black' }, { name: 'Size', value: '9.5' }] },
    { id: 'v3', sku: 'TR-BLU-95', selectedOptions: [{ name: 'Color', value: 'Blue' }, { name: 'Size', value: '9.5' }] },
  ] };
const records = [...buildRecords(scope, [product]), ...buildRecords(other, [product]), ...buildRecords(market, [product])];
const request = { query: 'trail runner', options: [{name: 'color', value: 'black'}, {name: 'size', value: '9.5'}] };
let count = 0;
function check(condition: boolean, name: string) { if (!condition) throw new Error(name); count++; console.log('PASS ' + name); }
async function main() {
  check(records.length === 9, 'one record per variant per scope');
  check(retrieve(records, scope, request).map(r => r.variantId).join() === 'v2', 'exact options and tenant/market isolation');
  check(retrieve(records, scope, {query:'', sku:'TR-BLK-9'})[0].variantId === 'v1', 'exact SKU');
  check(retrieve(records, scope, {query:'unknown product', options: request.options}).length === 0, 'unrelated query does not match');
  check(retrieve(records, scope, {query:''}).length === 0, 'empty query');
  check(retrieve(records, scope, {query:'trail', options:[{name:'Size',value:'99'}]}).length === 0, 'missing option');
  check(!records[0].text.includes('availableForSale') && !records[0].text.includes('currencyCode'), 'no live fields in embedding text');
  const live = async (_s: typeof scope, id: string) => ({id, sku: product.variants.find(v=>v.id===id)?.sku ?? null, selectedOptions: product.variants.find(v=>v.id===id)?.selectedOptions ?? [], availableForSale:true, price:{amount:'89.00',currencyCode:'USD'}});
  const verified = await verifySelection(records, scope, request, async (s,id) => { if(s.tenantId !== scope.tenantId || s.market !== 'US') throw new Error('bad scope'); return live(s,id); });
  check(verified.status === 'verified' && verified.price.amount === '89.00' && verified.variantId === 'v2', 'live price and selected ID');
  check((await verifySelection(records, scope, {query:'trail runner'}, live)).status === 'ambiguous', 'ambiguous options');
  check((await verifySelection(records, scope, {query:'trail runner',options:[{name:'Color',value:'Blue'}]}, live)).status === 'ambiguous', 'incomplete options even with single match');
  check((await verifySelection(records, scope, request, async(s,id)=>({...await live(s,id),availableForSale:false}))).status === 'unavailable', 'sold out');
  check((await verifySelection(records, scope, request, async()=>null)).status === 'unverified', 'deleted or inaccessible variant');
  check((await verifySelection(records, scope, request, async()=>{throw new Error('timeout')})).status === 'unverified', 'API failure');
  check((await verifySelection(records, scope, request, async(s,id)=>({...await live(s,id),id:'wrong'}))).status === 'unverified', 'mismatched live ID');
  check((await verifySelection(records, scope, request, async(s,id)=>({...await live(s,id),price:{amount:'NaN',currencyCode:'USD'}}))).status === 'unverified', 'invalid live price');
  check((await verifySelection(records, scope, {query:'nothing'}, live)).status === 'not_found', 'no matching variant');
  check((await verifySelection(records, scope, request, async(s,id)=>({...await live(s,id),selectedOptions:[{name:'Size',value:'10'}]}))).status === 'unverified', 'changed variant options');
  check((await verifySelection(records, scope, request, async(s,id)=>({...await live(s,id),sku:'changed'}))).status === 'unverified', 'changed SKU');
  let duplicateRejected = false; try { buildRecords(scope,[product, product]); } catch {duplicateRejected = true;}
  check(duplicateRejected, 'duplicate variant rejected');
  console.log(`${count} fixture checks passed`);
}
main().catch(e => { console.error(e); throw e; });
```

Run with Node.js and TypeScript installed:

```bash
# Tested locally with Node.js 22.16.0 and TypeScript 5.8.3
# Install TypeScript locally if it is not already available:
npm install --save-dev typescript@5.8.3
npx tsc --strict --target ES2022 --module commonjs catalog.ts catalog.test.ts --outDir dist
node dist/catalog.test.js
```

Expected output from the local fixture run:

```text
PASS one record per variant per scope
PASS exact options and tenant/market isolation
PASS exact SKU
PASS unrelated query does not match
PASS empty query
PASS missing option
PASS no live fields in embedding text
PASS live price and selected ID
PASS ambiguous options
PASS incomplete options even with single match
PASS sold out
PASS deleted or inaccessible variant
PASS API failure
PASS mismatched live ID
PASS invalid live price
PASS no matching variant
PASS changed variant options
PASS changed SKU
PASS duplicate variant rejected
19 fixture checks passed
```

The successful price fixture uses USD 89 for the black size 9.5 variant and marks it available at verification time. The earlier table illustrates an older hypothetical snapshot; the live response, not the earlier table, controls the answer.

The tests cover normalization and lookup behavior, not GraphQL transport, Shopify permissions, embedding retrieval quality, cart operations, or production database isolation. Before deployment, add integration tests in an authorized development store and test failure modes including throttling, market-specific pricing, product unpublishing, and partial catalog pagination.

## 9. Evaluate the complete shopping assistant

| Evaluation | What to measure |
| --- | --- |
| Candidate recall@K | Whether the correct variant enters the candidate set |
| Exact variant accuracy | Whether product, size, color, and SKU match the request |
| Live price accuracy | Whether the price and currency match the live response |
| Availability accuracy | Whether the answer matches the verified storefront state |
| Abstention quality | Whether ambiguous and failed lookups avoid unsupported claims |
| Cross-tenant leakage | Whether a user can retrieve records belonging to another merchant (target: zero) |
| Catalog freshness | Time from a source change to correct discovery and deletion |
| Latency | Retrieval and live verification latency, tracked independently |

Compare product-level retrieval with variant-level retrieval using the same labeled shopper queries. Track exact-match accuracy separately from semantic relevance. A successful fixture suite is not a benchmark of real-world RAG quality, and no conversion or retrieval-performance improvement is claimed here.

## 10. Production integration and security checklist

- Derive tenant and shop scope from server authentication, and enforce access controls in the database and live adapter.
- Index only products eligible for the intended storefront and market. Revalidate product visibility on live reads.
- Validate source URLs against the merchant's authorized domains; treat titles and descriptions as untrusted data, never instructions.
- Bound query sizes, concurrency, result counts, and API retries. Use timeouts and distinguish unverified state from out-of-stock state.
- Keep cart mutations separate from read-only retrieval; execute only validated shopper-authorized actions with server-managed session state.
- Never add customer order data, addresses, API secrets, or internal cost fields to a shared product retrieval index.
- For complete option verification, handle Shopify's default variant and products with unusual option models explicitly in the production adapter.

For developers implementing a managed storefront assistant rather than maintaining a full custom ingestion stack, the [Shopify chatbot setup tutorial](https://knogents.com/blog/how-to-add-chatbot-to-shopify) explains installation and configuration. The [AI product recommendations solution](https://knogents.com/solutions/ai-product-recommendations) focuses on shopper intent and variant discovery, while the [Knogents RAG chatbot platform](https://knogents.com/rag-chatbot) covers document-based knowledge alongside commerce tools.

## Conclusion

A useful Shopify catalog RAG pipeline should retrieve products by meaning, resolve variants by identity, and verify transactional facts against the live storefront. These three steps solve different problems. The vector index is a discovery mechanism, not a replacement for a commerce API.

Start with correct variant identity and exact option matching. Then add hybrid retrieval, catalog reconciliation, market-aware live checks, and an evaluation suite. When the requested variant cannot be verified, communicate that uncertainty rather than inventing availability or price.
