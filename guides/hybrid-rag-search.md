# Semantic Search vs Keyword Search: Building a Hybrid RAG Search Pipeline with TypeScript

*By Knogents Team · Guide 13 of the RAG Engineering Handbook*

A customer asks an AI assistant, “Does HX-240 support a 65 W charger?” A second customer asks, “Can I use a more powerful power adapter with this device?” Both questions can refer to the same product manual, but the first depends on an exact model identifier and the second on the meaning of a sentence. A vector-only retrieval pipeline can miss a rare identifier; a lexical-only pipeline can miss a paraphrase.

Hybrid retrieval uses both signals, combines their rankings, and supplies the answer model with a smaller, more useful evidence set. This guide implements a bounded BM25 and cosine-similarity retriever with reciprocal rank fusion (RRF), then explains how to replace the in-memory components with database-backed search. The code is a standalone educational reference, not Knogents' private implementation.

## 1. What each search method actually retrieves

| Method | Ranking signal | Particularly useful for | Typical weakness |
| --- | --- | --- | --- |
| Keyword search (BM25) | Term frequency, inverse document frequency and length normalization | SKUs, error codes, product names, literal terminology | Vocabulary mismatch and paraphrases |
| Dense semantic search | Similarity between query and passage embeddings | Natural-language questions and conceptual matches | Rare identifiers, near-identical products and numerical distinctions |
| Hybrid search | Combination of independent rankings | Mixed support and commerce workloads | Extra latency, tuning and candidate management |
| Cross-encoder reranking | Joint scoring of query and candidate text | Fine-grained relevance and ambiguous passages | Additional compute and latency |

Dense retrieval is not a synonym dictionary. Its behavior depends on the embedding model, training distribution, language, and input formatting. BM25 is not simply a count of repeated words: it dampens repeated terms, rewards relatively rare terms and adjusts for passage length. Neither method verifies the truth of a claim or authorizes access to a document.

For a broader introduction to the grounding architecture, see [what retrieval-augmented generation is](https://knogents.com/articles/what-is-retrieval-augmented-generation). This guide concentrates on the retrieval ranking stage, rather than repeating the ingestion and chunking implementation in [Guide 11](./rag-chunking-strategies.md).

## 2. Design the retrieval pipeline

```mermaid
flowchart TD
    Q[User question] --> A[Authenticate and authorize search scope]
    A --> L[Lexical query and keyword index]
    A --> V[Query embedding and vector index]
    L --> F[Reciprocal rank fusion]
    V --> F
    F --> R[Optional rerank authorized candidates]
    R --> C[Context budget and source citations]
    C --> G[Grounded generation or abstention]
```

At ingestion, assign a stable chunk ID, source document ID, version, heading and authorization scope. Both indexes must refer to the same active chunk version. At query time, establish scope from authenticated server-side membership before searching, then execute the lexical and vector branches over authorized data only. Fusion should use chunk IDs, not passage text or raw URLs. Distinct sources can legitimately contain identical text.

If the application serves several organizations, read [Guide 12: multi-tenant RAG architecture](./multi-tenant-rag-architecture.md) before adapting the code below. Database policies are the security boundary; the in-memory filter is illustrative and assumes that upstream authorization is already correct.

## 3. Why not simply add BM25 and cosine scores?

A BM25 score of 7.4 and a cosine similarity of 0.81 are not measurements on the same scale. BM25 depends on the corpus, terms and query, while cosine similarity is bounded between -1 and 1. Adding them without calibration can let one branch dominate unpredictably.

Reciprocal rank fusion combines positions instead of raw scores:

```text
RRF(d) = sum over lists containing d of 1 / (k + rank(d))
```

Ranks begin at one; a document absent from a list contributes zero for that list. The positive constant `k` controls the effect of early ranks. A common baseline is 60, from [Cormack, Clarke and Buettcher's original RRF work](https://doi.org/10.1145/1571941.1572114), not a universal optimum.

With `k = 60`:

| Chunk | Lexical rank | Semantic rank | RRF score (rounded) |
| --- | ---: | ---: | ---: |
| A | 1 | 3 | 0.03227 |
| B | 2 | 1 | 0.03252 |
| C | — | 2 | 0.01613 |
| D | 3 | — | 0.01587 |

Chunk B wins because both branches find it useful. This also illustrates a limitation: agreement can beat a strong result from just one branch. For a validated exact SKU, consider a separate exact-match lookup or a carefully evaluated identifier-specific reranking rule. Do not assume RRF alone guarantees exact matching. The fused score is not a probability that an answer is correct.

## 4. Runnable TypeScript reference implementation

The following code uses an in-memory corpus and supplied vectors. It implements real BM25 scoring and cosine similarity, but does not train or call an embedding model. Its tokenizer preserves common hyphenated identifiers; production tokenization should be tested for the target languages and SKU formats. The example treats one tenant/bot pair as a single authorized collection and accepts no client-supplied access decision.

Save the next code block as `hybrid.ts` and run:

```bash
npx tsc hybrid.ts --strict --target ES2022 --module commonjs --outDir dist
node dist/hybrid.js
```

Use Node.js 22 or another supported runtime and TypeScript 5.x. No runtime packages or API credentials are needed.

```typescript
type Scope = Readonly<{ tenant: string; bot: string }>;
type Chunk = Readonly<{
  id: string; tenant: string; bot: string; active: boolean;
  source: string; text: string; vector?: readonly number[];
}>;
type Ranked = { id: string; score: number };

function tokens(text: string): string[] {
  return text.normalize("NFC").toLowerCase()
    .match(/[\p{L}\p{N}]+(?:[-_][\p{L}\p{N}]+)*/gu) ?? [];
}

function lexical(query: string, chunks: readonly Chunk[]): Ranked[] {
  const terms = [...new Set(tokens(query))];
  const docs = chunks.map(c => ({ id: c.id, terms: tokens(c.text) }));
  if (!terms.length || !docs.length) return [];
  const avg = docs.reduce((s, d) => s + d.terms.length, 0) / docs.length;
  if (!avg) return [];
  const k1 = 1.2, b = 0.75;
  const df = new Map(terms.map(t => [t,
    docs.filter(d => d.terms.includes(t)).length]));
  return docs.map(d => {
    let score = 0;
    for (const t of terms) {
      const tf = d.terms.filter(x => x === t).length;
      if (!tf) continue;
      const n = df.get(t)!;
      const idf = Math.log(1 + (docs.length - n + 0.5) / (n + 0.5));
      score += idf * tf * (k1 + 1) /
        (tf + k1 * (1 - b + b * d.terms.length / avg));
    }
    return { id: d.id, score };
  }).filter(x => x.score > 0).sort(byScore);
}

function byScore(a: Ranked, b: Ranked): number {
  return b.score - a.score || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0);
}

function unit(v: readonly number[]): number[] | undefined {
  if (!v.length || v.some(x => !Number.isFinite(x))) return undefined;
  const scale = v.reduce((m, x) => Math.max(m, Math.abs(x)), 0);
  if (!scale) return undefined;
  const scaled = v.map(x => x / scale);
  const norm = Math.sqrt(scaled.reduce((s, x) => s + x * x, 0));
  return scaled.map(x => x / norm);
}

function semantic(queryVector: readonly number[], chunks: readonly Chunk[],
                  minSimilarity: number): Ranked[] {
  const q = unit(queryVector);
  if (!q) return [];
  const ranked: Ranked[] = [];
  for (const c of chunks) {
    if (!c.vector || c.vector.length !== q.length) continue;
    const v = unit(c.vector);
    if (!v) continue;
    const score = Math.max(-1, Math.min(1,
      q.reduce((s, x, i) => s + x * v[i], 0)));
    if (score >= minSimilarity) ranked.push({ id: c.id, score });
  }
  return ranked.sort(byScore);
}

function rrf(lists: readonly (readonly Ranked[])[], k = 60): Ranked[] {
  if (!Number.isFinite(k) || k <= 0) throw new Error("Invalid RRF k");
  const scores = new Map<string, number>();
  for (const list of lists) {
    const seen = new Set<string>();
    let rank = 0;
    for (const hit of list) {
      if (seen.has(hit.id)) continue;
      seen.add(hit.id);
      rank++;
      scores.set(hit.id, (scores.get(hit.id) ?? 0) + 1 / (k + rank));
    }
  }
  return [...scores].map(([id, score]) => ({ id, score })).sort(byScore);
}

function hybrid(query: string, vector: readonly number[] | undefined,
                scope: Scope, corpus: readonly Chunk[],
                options: { candidates?: number; topK?: number;
                  minSimilarity?: number; k?: number } = {}) {
  const { candidates = 20, topK = 5, minSimilarity = 0.25, k = 60 } = options;
  if (!scope.tenant.trim() || !scope.bot.trim() ||
      !Number.isSafeInteger(candidates) || candidates < 1 ||
      !Number.isSafeInteger(topK) || topK < 1 || topK > candidates ||
      !Number.isFinite(minSimilarity) || minSimilarity < -1 || minSimilarity > 1 ||
      !Number.isFinite(k) || k <= 0) throw new Error("Invalid search configuration");
  if (!tokens(query).length) return { hits: [], lexical: [], semantic: [] };
  const allowed = corpus.filter(c => c.active &&
    c.tenant === scope.tenant && c.bot === scope.bot);
  const byId = new Map(allowed.map(c => [c.id, c]));
  if (byId.size !== allowed.length) throw new Error("Duplicate active chunk IDs");
  const l = lexical(query, allowed).slice(0, candidates);
  const v = vector ? semantic(vector, allowed, minSimilarity).slice(0, candidates) : [];
  const hits = rrf([l, v], k).slice(0, topK).map(hit => ({
    ...hit, source: byId.get(hit.id)!.source, text: byId.get(hit.id)!.text,
  }));
  return { hits, lexical: l, semantic: v };
}

// Reproducible synthetic fixtures, not learned embeddings.
const scope = { tenant: "shop-a", bot: "support" };
const make = (id: string, text: string, vector?: number[]): Chunk => ({
  ...scope, id, text, vector, active: true, source: `manual/${id}`,
});
const a = make("a", "HX-240 charger supports 65 W USB-C power.", [1, 0]);
const b = make("b", "A higher wattage adapter can be used with compatible devices.", [0.98, 0.2]);
const c = make("c", "Return unopened items within 30 days.", [0, 1]);
const foreign = { ...a, id: "foreign", tenant: "shop-b" };
const otherBot = { ...a, id: "other-bot", bot: "sales" };
const inactive = { ...a, id: "old", active: false };
const corpus = [a, b, c, foreign, otherBot, inactive];
let passed = 0;
function check(ok: boolean, name: string) {
  if (!ok) throw new Error(`FAIL: ${name}`);
  passed++;
}
function rejects(fn: () => unknown): boolean {
  try { fn(); return false; } catch { return true; }
}
const result = hybrid("HX-240 charger", [1, 0], scope, corpus);
check(result.hits[0].id === "a", "mixed search ranks exact model first");
check(result.lexical[0].id === "a", "hyphenated SKU lexical match");
check(result.semantic.some(x => x.id === "b"), "semantic branch adds paraphrase");
check(!result.hits.some(x => ["foreign", "other-bot", "old"].includes(x.id)), "scope and active version");
check(result.hits[0].source === "manual/a", "citation metadata retained");
check(hybrid("HX-240", undefined, scope, corpus).hits[0].id === "a", "lexical-only fallback");
check(hybrid("adapter paraphrase", [1, 0], scope, [a]).hits[0].id === "a", "dense-only match");
check(hybrid("   ", [1, 0], scope, corpus).hits.length === 0, "blank query abstains");
check(hybrid("unknown", undefined, scope, corpus).hits.length === 0, "no match abstains");
check(hybrid("charger", [0, 0], scope, corpus).semantic.length === 0, "zero vector rejected");
check(hybrid("charger", [NaN, 1], scope, corpus).semantic.length === 0, "nonfinite vector rejected");
check(hybrid("charger", [1], scope, corpus).semantic.length === 0, "dimension mismatch skipped");
check(semantic([1, 0], [make("bad", "bad", [Infinity, 0])], 0).length === 0, "invalid stored vector");
check(semantic([1e300, 0], [a], 0)[0].score === 1, "stable vector normalization");
check(hybrid("charger", [1, 0], scope, corpus, { candidates: 1, topK: 1 }).hits.length === 1, "candidate and output limits");
check(rrf([[{id:"x",score:9},{id:"x",score:8}]],60)[0].score === 1/61, "duplicate rank not counted twice");
check(rrf([[{id:"b",score:1}],[{id:"a",score:1}]])[0].id === "a", "deterministic tie break");
check(rejects(() => hybrid("x", [1], scope, [a,a])), "duplicate IDs rejected");
check(rejects(() => hybrid("x", [1], scope, corpus, {topK: 0})), "invalid limits rejected");
check(rejects(() => rrf([], 0)), "invalid fusion constant rejected");
check(lexical("x", [make("empty", "")]).length === 0, "empty corpus content");
check(hybrid("HX-240", [1,0], {tenant:"unknown",bot:"support"}, corpus).hits.length === 0, "unknown scope empty");
console.log(`${passed} fixture checks passed`);
console.log(result.hits.map(({id, source}) => ({id, source})));
```

The expected result is chunk `a` first and chunk `b` second. The return policy is not selected by this query. The fixture vectors are deliberately small and hand-authored to make behavior reproducible, not to demonstrate real model performance. The example falls back to lexical search if a vector is unavailable; an operational system should distinguish an embedding outage from an intentional lexical-only request in telemetry.

## 5. Moving the two branches to PostgreSQL and pgvector

For large collections, do not scan every document in application memory. Store a full-text search column with a GIN index and a vector column with the appropriate pgvector distance operator and index. Full-text `ts_rank_cd` is PostgreSQL's cover-density ranking, **not BM25**. It can still act as a lexical branch for RRF.

The following SQL is illustrative. It assumes a `rag_chunks` table with `id`, `tenant_id`, `bot_id`, `active`, `content`, `search_text` (a `tsvector` generated from content with the `simple` configuration), and `embedding` columns. Adapt it to the schema and RLS policies in Guide 12, using a non-owner application role. `$1` and `$2` are authorized tenant/bot IDs, `$3` is the lexical query, `$4` the query vector, and `$5` the per-branch candidate count. Validate limits before binding parameters. Execute branches inside authorized transactions, or combine them in a single scoped statement.

```sql
-- Lexical branch
WITH q AS (SELECT plainto_tsquery('simple', $3::text) AS query)
SELECT id, ts_rank_cd(search_text, q.query) AS score
FROM rag_chunks CROSS JOIN q
WHERE tenant_id = $1 AND bot_id = $2 AND active
  AND search_text @@ q.query
ORDER BY score DESC, id
LIMIT $5;

-- Dense branch (cosine distance; smaller is better)
SELECT id, 1 - (embedding <=> $4::vector) AS score
FROM rag_chunks
WHERE tenant_id = $1 AND bot_id = $2 AND active
  AND embedding IS NOT NULL
ORDER BY embedding <=> $4::vector
LIMIT $5;
```

See [PostgreSQL full-text ranking documentation](https://www.postgresql.org/docs/current/textsearch-controls.html) and [pgvector](https://github.com/pgvector/pgvector) for index configuration and operator details. The dense branch should use the same model revision and dimensionality as the indexed vectors; reject incompatible inputs at the service boundary. Ties at the ANN candidate cutoff can be nondeterministic; apply stable tie ordering after fetching candidates when needed. Approximate search with restrictive tenant filters may return too few matches. Evaluate filtered recall against exact search; tune index parameters or partitioning rather than relaxing authorization. These SQL statements are not executed by the fixture test.

Use a dedicated equality index over normalized SKU/error-code fields if exact identifiers matter. A full-text parser may split a hyphenated SKU differently from the example tokenizer. For a query mentioning several identifiers, resolve the intended product before constructing a grounded answer; never silently assume the first matching SKU is the correct variant.

## 6. Retrieval is not answer validation

Once candidates are fused, optional reranking can compare the query against each candidate's text and section heading. Keep reranking scoped, cap candidate counts, and avoid sending unauthorized evidence to external services. An evidence assembler should enforce a token budget, preserve complete statements and relevant table headers, and cite the active document version. If two passages disagree about a return period or a product price, resolve authority and freshness or abstain.

A high RRF score means a passage appeared high in several candidate lists; it says nothing about factual correctness. See [Guide 05: hallucination prevention](./rag-hallucination-prevention.md) for evidence gates and [Guide 03: Shopify catalog RAG](./shopify-product-rag.md) for authoritative live price and inventory lookups. Never treat vector or lexical matches as permission to perform transactions.

## 7. Evaluate retrieval before choosing a default

Create a versioned test set containing query text, authorized scope, acceptable evidence IDs and an expected answer or expected abstention. Split tuning and held-out evaluation by question family or source to prevent paraphrase leakage. Include exact SKU queries, conceptual queries, abbreviations, conflicting documents, multilingual queries and questions with no supporting evidence.

| Metric | What it measures |
| --- | --- |
| Recall@K | Fraction of labeled relevant evidence retrieved in the top K |
| Hit rate@K | Fraction of answerable queries with at least one relevant hit |
| MRR@K | Reciprocal rank of the first relevant hit, averaged over queries |
| nDCG@K | Ranking quality when evidence relevance has graded labels |
| Unsupported-answer rate | Answers containing unsupported factual claims |
| p95 retrieval latency | Tail latency of the combined search path |

For example, if a question has four labeled relevant chunks and the top five contains two, Recall@5 is 0.5. If the first relevant result is at rank 2, its reciprocal rank is 0.5. Report no-evidence questions separately rather than assigning them artificial retrieval recall. Measure keyword-only, vector-only and hybrid configurations against the same corpus snapshot and permissions. Vary candidate sizes, RRF constant, lexical tokenizer and reranking separately. A synthetic test that validates fusion arithmetic is not a benchmark of answer quality.

Track branch timeout rates, empty results, duplicate candidate counts, fused candidate diversity and cost per query. A lexical-only fallback can improve availability during embedding failures, but it should be marked as degraded and governed by the same evidence rules. Do not allow a timeout to trigger an unfiltered search.

## 8. Production checklist

- Index identical active chunk IDs in both branches; switch versions consistently when refreshing sources.
- Bind both queries to authenticated scopes and apply document-level permissions before returning evidence.
- Normalize exact identifiers separately from natural-language text and test language-specific tokenization.
- Maintain matching embedding model versions and dimensions.
- Bound branch depth, latency, memory, reranking size and context tokens; document fallback behavior.
- Never interpret fused scores as calibrated probabilities or universal evidence thresholds.
- Measure ranking quality and answer grounding on real, labeled, permission-scoped queries.

For teams comparing grounding architectures, [Knogents' RAG grounding guide](https://knogents.com/articles/rag-grounding-benefits) explains the broader alternatives. For a managed knowledge-grounded assistant, explore the [Knogents RAG chatbot platform](https://knogents.com/rag-chatbot). The hybrid implementation above is a public reference; it is not a claim that any particular managed platform uses the exact same scoring algorithm.

**Takeaway:** use semantic retrieval for meaning, lexical retrieval for explicit terms, and rank fusion to combine evidence candidates. Validate the resulting evidence, not just the retrieval score.
