# RAG vs Fine-Tuning vs CAG: How to Choose an Architecture for Knowledge-Grounded AI

*An engineering guide by Knogents Team · Guide 08 of the RAG Engineering Handbook*

When a business needs an AI assistant to answer from private documentation, three common approaches are retrieval-augmented generation (RAG), fine-tuning and cache-augmented generation (CAG). They solve different problems. Choosing one solely because it wins a benchmark or promises lower latency can create expensive rework when the knowledge base changes, permissions become more granular or the assistant needs reliable source citations.

This guide compares the mechanisms, explains how cached context differs from response caching, and provides a runnable TypeScript architecture-selection example. It is a companion to [Knogents' RAG grounding comparison](https://knogents.com/articles/rag-grounding-benefits), focused on practical decision rules rather than a universal ranking.

## 1. Three mechanisms, three different responsibilities

```mermaid
flowchart TD
    Q[User question] --> R[RAG: retrieve authorized evidence]
    Q --> C[CAG: reuse eligible knowledge prefix cache]
    Q --> F[Fine-tuned model: adapted behavior]
    D[Versioned knowledge corpus] --> I[Search index]
    I --> R
    D --> P[Precomputed knowledge prefix]
    P --> C
    T[Curated training examples] --> F
    R --> G[Generate answer]
    C --> G
    F --> G
    G --> V[Validate claims and source attribution]
```

### Retrieval-augmented generation (RAG)

At request time, the system searches an external corpus, selects relevant passages, and adds them to the model's input. The model can use those passages to answer and cite sources. The corpus and model weights are separately managed.

RAG can use lexical search, vector search, hybrid retrieval, structured queries or a combination. The foundational [RAG paper by Lewis et al.](https://arxiv.org/abs/2005.11401) formalized a related approach using retrieval and parametric generation; modern application pipelines often implement the pattern without training the retriever and generator together.

RAG is especially useful when a corpus is too large to fit into the context window, changes frequently, or requires document-level permissions. It introduces retrieval failures, ranking errors and ingestion maintenance. A retrieved citation is not automatically evidence that the associated claim is correct.

### Cache-augmented generation (CAG)

In this guide, CAG means the knowledge-preloading approach described in [Don't Do RAG: When Cache-Augmented Generation is All You Need for Knowledge Tasks](https://arxiv.org/abs/2412.15605). A manageable collection of knowledge is placed in a reusable model-context prefix, and its key-value (KV) state can be reused to reduce repeated prefill work. In a pure CAG pipeline, query-time document selection is not required.

A KV cache stores internal attention states, not final answers. Exact prefix identity, model configuration, context-window limits and provider or serving-runtime behavior affect cache reuse. A changed document may invalidate part or all of a cached prefix depending on the engine. Caching does not make a long context free: cached tokens may still be billed, stored and attended to during generation.

This differs from caching an entire generated answer, caching query embeddings or caching RAG retrieval results. Those are complementary application-level optimizations. A system may use retrieval and prefix caching together without being pure CAG.

### Fine-tuning

Fine-tuning updates model parameters or trainable adapters using examples. It can improve task-specific behavior, such as a consistent response schema, domain terminology or a particular style. It is generally a poor sole source of truth for changing private facts: updating or removing information learned in weights is more involved than updating a document store, and weight recall does not naturally provide a source location.

Parameter-efficient approaches such as LoRA can reduce training and storage requirements relative to updating all weights. They still require curated training data, evaluation and version management. For an assistant that must cite current policies, combine behavioral adaptation with external evidence instead of relying on memorization alone.

## 2. Technical comparison

| Dimension | RAG | CAG (knowledge prefix) | Fine-tuning |
| --- | --- | --- | --- |
| Knowledge location | External index or store | Reusable input context and KV state | Parameters or adapters |
| Query-time selection | Usually required | Not required in pure CAG | Not inherently required |
| Corpus size | Can exceed context window | Entire selected corpus must fit with headroom | Not an explicit document capacity |
| Knowledge updates | Update or rebuild affected index revisions | Invalidate affected prefix state | May require additional training |
| Source attribution | Metadata attached to retrieved evidence | Explicit source markers within prefix | Requires external evidence for reliable citations |
| Access control | Filter at retrieval | Isolate caches by effective authorization | Model memorization is not an access-control mechanism |
| Main latency cost | Search plus model prefill and decode | Cache load/miss plus decode over context | Model inference |
| Main maintenance | Ingestion, retrieval, ranking | Prefix assembly, invalidation, cache capacity | Data curation, training, regression evaluation |

No row establishes an unconditional winner. A small corpus reused across many requests may benefit from CAG; a large knowledge base with granular permissions may favor RAG; a stable task requiring strict output formatting may benefit from fine-tuning. A hybrid can be appropriate when those requirements overlap.

## 3. Start with the workload, not the acronym

Ask six questions before making an architecture decision:

1. Does the assistant answer factual questions about external documents, or primarily perform a learned transformation?
2. How many tokens are required for all eligible knowledge, including instructions and source labels?
3. How frequently do documents or permission memberships change?
4. Can the same authorized prefix be reused across requests, and does the model runtime actually support reuse?
5. Must answers cite exact documents or policy versions?
6. Does the current model consistently meet behavior and schema requirements without fine-tuning?

For context fitting, budget the full input and output explicitly:

```text
usable knowledge budget = context window
                        - fixed instructions and metadata
                        - conversation and query reserve
                        - output reserve
                        - safety margin
```

Use the actual model tokenizer and count the serialized representation, not raw file size or a character estimate. Dynamic conversation growth can make a previously fitting prefix too large. Reject or fall back rather than silently truncating source documents or the reserved output.

## 4. Runnable TypeScript decision helper

The following implementation is a deterministic policy helper, not a real model router, vector database, fine-tuning job or KV cache. It chooses a knowledge strategy based on explicit constraints, independently recommends behavioral fine-tuning when justified by labeled examples, and produces a cache identity that changes with authorization, corpus and model versions.

The heuristics are intentionally conservative: CAG is eligible only when the full authorized corpus fits, knowledge is stable, prefix reuse is supported, and cache identity can be correctly isolated. Other workloads use RAG. A trained model may still be used with either strategy.

Save as `architecture-selector.ts`:

```typescript
export type Workload = {
  needsExternalFacts: boolean;
  needsCitations: boolean;
  corpusTokens: number;
  contextWindow: number;
  fixedTokens: number;
  queryReserve: number;
  outputReserve: number;
  safetyMargin: number;
  knowledgeChanges: "frequent" | "infrequent";
  prefixReuseSupported: boolean;
  cacheScopeVerified: boolean;
  expectedPrefixReuse: boolean;
  behaviorGapMeasured: boolean;
  labeledExamplesReady: boolean;
};
type Decision = {
  knowledge: "rag" | "cag" | "none";
  fineTuneBehavior: boolean;
  usableKnowledgeTokens: number;
  reason: string;
};

export function chooseArchitecture(w: Workload): Decision {
  const counts = [w.corpusTokens, w.contextWindow, w.fixedTokens,
    w.queryReserve, w.outputReserve, w.safetyMargin];
  if (counts.some(n => !Number.isSafeInteger(n) || n < 0) || w.contextWindow === 0) {
    throw new Error("Invalid token budget");
  }
  const budget = w.contextWindow - w.fixedTokens - w.queryReserve - w.outputReserve - w.safetyMargin;
  if (budget < 0) throw new Error("Instructions and reserves exceed the context window");
  const fineTuneBehavior = w.behaviorGapMeasured && w.labeledExamplesReady;
  const common = { fineTuneBehavior, usableKnowledgeTokens: budget };
  if (!w.needsExternalFacts && !w.needsCitations) {
    return { ...common, knowledge: "none", reason: "No external knowledge requirement." };
  }
  if (budget === 0) throw new Error("No context budget for evidence");
  if (w.corpusTokens === 0) throw new Error("No knowledge corpus supplied");
  if (w.corpusTokens <= budget && w.knowledgeChanges === "infrequent" &&
      w.prefixReuseSupported && w.cacheScopeVerified && w.expectedPrefixReuse) {
    return { ...common, knowledge: "cag", reason: "Authorized corpus fits and reusable prefix is eligible." };
  }
  return { ...common, knowledge: "rag", reason: "Use scoped retrieval; full-prefix reuse is not eligible." };
}

type CacheIdentity = {
  tenantId: string;
  authorizationDigest: string;
  corpusRevision: string;
  modelRevision: string;
  tokenizerRevision: string;
  promptRevision: string;
  prefixDigest: string;
};

// Identity fields must come from trusted server-side metadata. Digests must
// be computed over canonical data using a collision-resistant hash upstream.
export function cacheIdentityKey(x: CacheIdentity): string {
  const parts = [x.tenantId, x.authorizationDigest, x.corpusRevision,
    x.modelRevision, x.tokenizerRevision, x.promptRevision, x.prefixDigest];
  if (parts.some(p => typeof p !== "string" || !p.trim())) {
    throw new Error("Incomplete cache identity");
  }
  return JSON.stringify(["knowledge-prefix-v1", ...parts]);
}

type TokenPrices = { uncachedPerMillion: number; cachedPerMillion: number; outputPerMillion: number };
export function tokenCost(
  inputTokens: number, cachedTokens: number, outputTokens: number, prices: TokenPrices,
): number {
  if ([inputTokens, cachedTokens, outputTokens].some(n => !Number.isSafeInteger(n) || n < 0) ||
      cachedTokens > inputTokens || Object.values(prices).some(p => !Number.isFinite(p) || p < 0)) {
    throw new Error("Invalid usage or prices");
  }
  return ((inputTokens - cachedTokens) * prices.uncachedPerMillion +
    cachedTokens * prices.cachedPerMillion + outputTokens * prices.outputPerMillion) / 1_000_000;
}

function runTests() {
  const base: Workload = {
    needsExternalFacts: true, needsCitations: true, corpusTokens: 8000,
    contextWindow: 16000, fixedTokens: 1000, queryReserve: 2000,
    outputReserve: 1000, safetyMargin: 1000, knowledgeChanges: "infrequent",
    prefixReuseSupported: true, cacheScopeVerified: true, expectedPrefixReuse: true,
    behaviorGapMeasured: false, labeledExamplesReady: false,
  };
  const identity: CacheIdentity = {
    tenantId: "a", authorizationDigest: "acl-1", corpusRevision: "docs-1",
    modelRevision: "model-1", tokenizerRevision: "tok-1", promptRevision: "prompt-1",
    prefixDigest: "prefix-1",
  };
  let passed = 0;
  function check(name: string, condition: boolean) {
    if (!condition) throw new Error(name);
    passed++; console.log(`PASS ${name}`);
  }
  function throws(fn: () => unknown) {
    try { fn(); return false; } catch { return true; }
  }
  check("small stable corpus", chooseArchitecture(base).knowledge === "cag");
  check("token budget", chooseArchitecture(base).usableKnowledgeTokens === 11000);
  check("exact fit", chooseArchitecture({ ...base, corpusTokens: 11000 }).knowledge === "cag");
  check("one token over", chooseArchitecture({ ...base, corpusTokens: 11001 }).knowledge === "rag");
  check("frequent changes", chooseArchitecture({ ...base, knowledgeChanges: "frequent" }).knowledge === "rag");
  check("no cache capability", chooseArchitecture({ ...base, prefixReuseSupported: false }).knowledge === "rag");
  check("unverified cache scope", chooseArchitecture({ ...base, cacheScopeVerified: false }).knowledge === "rag");
  check("no expected reuse", chooseArchitecture({ ...base, expectedPrefixReuse: false }).knowledge === "rag");
  check("behavior only", chooseArchitecture({ ...base, needsExternalFacts: false, needsCitations: false, behaviorGapMeasured: true, labeledExamplesReady: true }).fineTuneBehavior);
  check("no external context", chooseArchitecture({ ...base, needsExternalFacts: false, needsCitations: false }).knowledge === "none");
  check("citations need evidence", chooseArchitecture({ ...base, needsExternalFacts: false }).knowledge === "cag");
  check("hybrid RAG and tuning", (() => { const d = chooseArchitecture({ ...base, corpusTokens: 90000, behaviorGapMeasured: true, labeledExamplesReady: true }); return d.knowledge === "rag" && d.fineTuneBehavior; })());
  check("no labeled data", !chooseArchitecture({ ...base, behaviorGapMeasured: true }).fineTuneBehavior);
  check("invalid budget", throws(() => chooseArchitecture({ ...base, contextWindow: 1 })));
  check("empty corpus", throws(() => chooseArchitecture({ ...base, corpusTokens: 0 })));
  check("stable identity", cacheIdentityKey(identity) === cacheIdentityKey({ ...identity }));
  for (const field of Object.keys(identity) as (keyof CacheIdentity)[]) {
    check(`cache invalidation: ${field}`, cacheIdentityKey(identity) !== cacheIdentityKey({ ...identity, [field]: "changed" }));
  }
  check("missing identity", throws(() => cacheIdentityKey({ ...identity, authorizationDigest: "" })));
  const prices = { uncachedPerMillion: 2, cachedPerMillion: 0.5, outputPerMillion: 8 };
  check("token cost", Math.abs(tokenCost(10500, 10000, 300, prices) - 0.0084) < 1e-10);
  check("invalid cached tokens", throws(() => tokenCost(100, 101, 10, prices)));
  console.log(`${passed} fixture checks passed`);
}
runTests();
```

Compile and run:

```bash
tsc --strict --target ES2022 --module commonjs architecture-selector.ts
node architecture-selector.js
```

The cache identity is a serialization of already-computed digests and versions. It does not implement hashing, cache access, eviction, storage encryption or authorization. A real system must calculate the effective document permissions server-side and verify them on every request before cache access. Revoked access must stop cache reuse immediately even if a stale cache remains physically present. Use provider-compatible prefix serialization and enforce deletion and retention rules for cached sensitive content.

## 5. Cost example: why cache hit rates matter

Suppose a hypothetical model charges $2 per million uncached input tokens, $0.50 per million cached input tokens and $8 per million output tokens. These are invented numbers for arithmetic, not vendor pricing. Compare a 2,000-token retrieved input against a 10,500-token full-context input, both producing 300 output tokens.

| Request type | Uncached input | Cached input | Output | Illustrative token cost |
| --- | ---: | ---: | ---: | ---: |
| RAG | 2,000 | 0 | 300 | $0.0064 |
| CAG cache hit | 500 | 10,000 | 300 | $0.0084 |
| CAG cache miss | 10,500 | 0 | 300 | $0.0234 |

At a 90% hit rate, this example's expected CAG token cost is $0.0099 per request. If retrieval, embedding, storage and orchestration add $0.004 per RAG request, its illustrative total becomes $0.0104, which is slightly higher. Neither calculation includes cache construction, persistence, model hosting, engineering time or training cost. The numbers demonstrate how conclusions can change when infrastructure costs and actual reuse rates are included.

A real comparison should measure billed tokens from provider telemetry, not assume that prefix caching occurred. Measure cache-warm and cache-cold latency separately, including loading or creation. Longer contexts may still increase decode time even when prefill is cached.

## 6. A fair evaluation protocol

Use the same corpus snapshot, question set, base model where possible, source citation rules and maximum output size. Keep fine-tuning training examples separate from the held-out evaluation set; check for near-duplicate leakage. If training changes the model, report that as a different experimental condition.

Include four representative workload slices:

- Stable, small corpus: FAQ handbook with repeated questions.
- Large corpus: technical documentation that cannot fit into a single prompt.
- Frequently updated facts: revised policies and changing product information.
- Behavior-oriented tasks: structured summaries or classification with explicit expected output.

Evaluate pure RAG, full-context without caching, full-context with verified prefix reuse, and the fine-tuned variant where appropriate. For factual tasks, fine-tuning alone and fine-tuning plus RAG are separate baselines. Use real access-control scopes and test changed permissions between requests.

| Metric | How to measure |
| --- | --- |
| Answer accuracy | Compare against expert-labeled answers or deterministic exact-match tasks |
| Citation support | Verify cited passages actually support each factual claim |
| Retrieval recall@k | For RAG, measure whether relevant evidence is in the top-k results |
| Cache hit rate | Eligible requests with confirmed prefix reuse / eligible requests |
| Freshness lag | Time from source update to correct answers from the new revision |
| Time to first token | Measure cold and warm paths independently |
| p95 end-to-end latency | Include retrieval, cache loading, generation and validation |
| Cost per correct answer | Total measured cost / correctly answered requests |
| Unauthorized disclosure | Count any cross-scope evidence or output leakage; treat as a release blocker |

Report sample sizes, model versions, configuration, exclusions and uncertainty. Repeat measurements after changing corpus size or update frequency. Avoid presenting the deterministic fixture tests in this guide as empirical comparisons of model quality.

## 7. Hybrid patterns that are often overlooked

### RAG with cached instructions and reusable prefixes

Cache stable system instructions and shared, authorized context where the runtime permits it. Retrieve query-specific evidence after the stable prefix. This may lower prefill cost without requiring the entire corpus to fit. Cache segmentation and concatenation behavior depend on the serving engine; arbitrary KV states cannot necessarily be combined correctly.

### Fine-tuned generation with RAG

Use fine-tuning to improve response formatting, vocabulary or tool selection, while retrieving current business facts separately. Validate the model's ability to follow citations and abstain after training; behavioral adaptation can introduce regressions in grounding.

### Structured data tools with either RAG or CAG

An order status, inventory count or account balance should come from an authorized live API. Spreadsheet aggregation and calculations are often better served by deterministic queries than by embedding similarity. Read [Excel and CSV RAG](./excel-csv-rag.md) and [Shopify product catalog RAG](./shopify-product-rag.md) for examples of these boundaries.

## 8. Applying the decision to customer support

For a help-center assistant that covers a growing set of website articles, PDF manuals and spreadsheet policies, start by testing a retrieval baseline. A small stable FAQ may qualify for cached full-context experiments. An output-formatting problem may justify fine-tuning if prompt and schema constraints do not already solve it. Different subsets of a single product can use different approaches.

The [customer support chatbot architecture guide](./ai-customer-support-chatbot.md) explains how to route document questions and authenticated live transactions separately. For retrieval quality, see [RAG hallucination prevention](./rag-hallucination-prevention.md).

For foundational terminology, read [What is Retrieval-Augmented Generation?](https://knogents.com/articles/what-is-retrieval-augmented-generation). If evaluating a managed retrieval system rather than maintaining custom infrastructure, see the [Knogents RAG chatbot platform](https://knogents.com/rag-chatbot).

## Frequently asked questions

**Is CAG faster than RAG?** It can be when a suitable prefix is reused and retrieval is removed. Cache misses, loading time, long-context decoding and different retriever latencies can reverse the result. Benchmark the workload.

**Does CAG require fine-tuning?** No. The cached knowledge is supplied through model context, not necessarily learned in model parameters.

**Can fine-tuning replace a knowledge base?** It can encode information, but it does not offer the same update, deletion, document authorization and attribution controls as an external source of truth. For changing factual data, use explicit evidence.

**Can RAG eliminate hallucinations?** No. Retrieval can improve grounding, but irrelevant, conflicting or stale evidence and unsupported generation remain possible. Evaluate retrieval and factual output independently.

**Can I combine all three?** Yes. A fine-tuned model may answer using retrieved passages while benefiting from eligible prefix caching. The hybrid must still meet permission, freshness, context-budget and cost requirements.

## Conclusion

Choose knowledge architecture based on corpus size, update frequency, authorization, attribution, verified cache reuse and measured behavior gaps. RAG, CAG and fine-tuning are not mutually exclusive, and none guarantees accuracy by itself. Measure the full request path with a representative workload before deciding which trade-offs are acceptable.

*Scope: independent reference code and hypothetical costs. No live model inference, real KV-cache operation, fine-tuning or production Knogents infrastructure has been benchmarked.*
