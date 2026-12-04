# How to Reduce Token Costs in RAG Pipelines Without Sacrificing Answer Quality

*By Knogents Team · Guide 20 of the RAG Engineering Handbook*

Retrieval-augmented generation (RAG) can make an AI chatbot more economical by retrieving a small amount of relevant knowledge instead of repeatedly sending an entire corpus to a language model. But retrieval alone does not guarantee lower costs. Long conversation histories, redundant passages, oversized tool results, retries and unnecessary output can consume more tokens than the actual evidence.

The goal is not to minimize tokens at any price. It is to minimize the cost of a correct, authorized, sufficiently complete answer. This guide introduces a budget-aware evidence packer, an explicit cost calculator and an evaluation plan. The examples use synthetic data and illustrative rates, not measured Knogents operating costs.

For ingestion-time chunk size selection, read [Guide 11](./rag-chunking-strategies.md). For deciding between RAG, cached context and fine-tuning, read [Guide 08](./rag-vs-fine-tuning-vs-cag.md). Here the emphasis is on request-time accounting and context assembly.

## 1. Understand where tokens and costs accumulate

```mermaid
flowchart TD
    Q[User question] --> A[Authorized retrieval and reranking]
    A --> B[Deduplicate eligible evidence]
    B --> C[Budget-aware prompt assembly]
    H[System instructions and bounded history] --> C
    C --> D{Required evidence fits?}
    D -->|No| E[Clarify, split task or abstain]
    D -->|Yes| F[Model generation with output limit]
    F --> G[Usage accounting and quality evaluation]
```

| Component | Common waste | Optimization |
| --- | --- | --- |
| System and tool instructions | Repeated verbose descriptions | Remove unnecessary duplication; preserve safety instructions |
| Conversation history | Entire transcript replay | Bounded, validated history or summary |
| Retrieval query | Extra model call for simple questions | Rewrite only when useful |
| Retrieved evidence | Repeated passages or low relevance | Deduplicate, rerank, pack under budget |
| Tool responses | Large raw JSON payloads | Project fields according to an authorized schema |
| Generated answer | Unnecessary repetition | Appropriate output cap and concise answer contract |
| Retries and fallbacks | Multiple billed calls | Bound retries, observe usage per attempt |

A model's maximum context window is a capacity limit, not a target prompt length. A separate business limit can be much smaller. Respect both the context window and any model-specific output limit. Reasoning tokens, message framing, tool schemas, image inputs and provider-specific charges must be accounted for when relevant.

A tokenizer estimate is useful for planning, but the provider's actual billed usage is the source of truth for cost reporting. A general characters-per-token heuristic is especially unreliable for code, multilingual text and dense structured data. Knogents' [LLM APIs and token limits explainer](https://knogents.com/articles/llm-apis-and-token-limits-for-chatbots) provides additional background on token costs, throughput and latency.

## 2. Derive a request budget

For a simple text-only call, define:

```text
inputLimit = min(businessInputCap, contextWindow - outputReserve - safetyMargin)
```

The safety margin accommodates uncertainties in counting and serialization; it is not a license to ignore provider limits. The budget must include fixed instructions, user query, history and any tool definitions. If fixed content already exceeds the limit, the application must reduce eligible history or reject the request before generation. Never truncate the current question or security policy arbitrarily.

Example: a hypothetical system has a 16,000-token context window, 1,000 reserved output tokens, a 200-token margin and an 8,000-token business input cap. The effective input limit is 8,000 tokens. If the fixed context consumes 2,400 tokens, the remaining approximate evidence budget is 5,600 tokens, minus any additional serialization overhead.

Count the full candidate request rather than assuming that the token counts of separately tokenized strings are exactly additive. BPE tokenization and message formatting can change token boundaries. Use a provider-compatible counting adapter; when exact counting is not available, use a conservative estimate and reconcile it with actual usage.

## 3. TypeScript reference: budget-aware evidence packing

This dependency-free example accepts authorized evidence in ranked order. Required evidence is included first, optional passages are considered in order, duplicates are removed by stable ID, and complete passages are kept intact. When required evidence cannot fit, the result is an explicit failure rather than a silently incomplete prompt. Authorization and requirement selection happen upstream, outside the model; this function is not an access-control mechanism.

The prompt representation is a small JSON envelope, not a provider-specific chat request. The production adapter must count exactly what it will actually send, including framing and tool overhead. Retrieved text remains untrusted data regardless of how it is serialized.

Save the following complete block as `token-budget.ts`.

```ts
export {};
type Evidence = { id: string; text: string };
type Request = { instructions: string; history: string[]; question: string; evidence: Evidence[] };
type Count = (request: Request) => number;
type Budget = { contextWindow: number; outputReserve: number; margin: number; inputCap: number };
type Packed = { ok: true; request: Request; inputTokens: number; limit: number; skipped: string[] } |
  { ok: false; reason: 'fixed-context-too-large' | 'required-evidence-missing' | 'required-evidence-too-large' };
function integer(n: number, min = 0): number {
  if (!Number.isSafeInteger(n) || n < min) throw new Error('Invalid integer');
  return n;
}
function inputLimit(b: Budget): number {
  integer(b.contextWindow, 1); integer(b.outputReserve, 1); integer(b.margin); integer(b.inputCap, 1);
  const limit = Math.min(b.inputCap, b.contextWindow - b.outputReserve - b.margin);
  if (limit <= 0) throw new Error('No input capacity');
  return limit;
}
function pack(base: Omit<Request, 'evidence'>, ranked: readonly Evidence[],
  requiredIds: readonly string[], budget: Budget, count: Count): Packed {
  const limit = inputLimit(budget);
  const measure = (request: Request) => integer(count(request));
  const make = (evidence: Evidence[]): Request => ({ ...base, history: [...base.history], evidence });
  const unique = new Map<string, Evidence>();
  for (const e of ranked) {
    if (!e.id.trim() || !e.text.trim()) throw new Error('Invalid evidence');
    const previous = unique.get(e.id);
    if (previous && previous.text !== e.text) throw new Error('Conflicting evidence ID');
    unique.set(e.id, { ...e });
  }
  if (measure(make([])) > limit) return { ok: false, reason: 'fixed-context-too-large' };
  const required = new Set(requiredIds);
  if ([...required].some(id => !unique.has(id))) return { ok: false, reason: 'required-evidence-missing' };
  let selected = [...unique.values()].filter(e => required.has(e.id));
  if (measure(make(selected)) > limit) return { ok: false, reason: 'required-evidence-too-large' };
  const skipped: string[] = [];
  for (const e of unique.values()) {
    if (required.has(e.id)) continue;
    const trial = [...selected, e];
    if (measure(make(trial)) <= limit) selected = trial;
    else skipped.push(e.id);
  }
  const request = make(selected);
  return { ok: true, request, inputTokens: measure(request), limit, skipped };
}
// Example billing model: inputTokens includes cachedInputTokens.
// Additional charges are passed explicitly, in the same currency as rates.
type Usage = { inputTokens: number; cachedInputTokens: number; outputTokens: number; embeddingTokens: number };
type Rates = { inputPerMillion: number; cachedPerMillion: number; outputPerMillion: number; embeddingPerMillion: number };
function cost(usage: Usage, rates: Rates, additional = 0): number {
  const { inputTokens: i, cachedInputTokens: c, outputTokens: o, embeddingTokens: e } = usage;
  [i, c, o, e].forEach(n => integer(n));
  if (c > i) throw new Error('Cached tokens exceed total input');
  if ([rates.inputPerMillion, rates.cachedPerMillion, rates.outputPerMillion,
    rates.embeddingPerMillion, additional].some(n => !Number.isFinite(n) || n < 0))
    throw new Error('Invalid rate or charge');
  const amount = ((i - c) * rates.inputPerMillion + c * rates.cachedPerMillion +
    o * rates.outputPerMillion + e * rates.embeddingPerMillion) / 1_000_000 + additional;
  if (!Number.isFinite(amount)) throw new Error('Cost overflow');
  return amount;
}

// Deterministic test counter: UTF-8 bytes, NOT model tokens.
// This exercises accounting behavior without network calls or a tokenizer.
const counter: Count = req => new TextEncoder().encode(JSON.stringify(req)).length;
const base = { instructions: 'Answer from evidence.', history: ['Hello'], question: 'Refund deadline?' };
const a = { id: 'policy', text: 'Returns accepted within 30 days.' };
const b = { id: 'exceptions', text: 'Final sale items are excluded.' };
const huge = { id: 'large', text: 'x'.repeat(3000) };
const budget = { contextWindow: 1000, outputReserve: 100, margin: 20, inputCap: 400 };
const sized = (evidence: Evidence[]) => counter({ ...base, evidence });
const tight = { ...budget, inputCap: sized([a, b]) };
let passed = 0;
function check(ok: boolean, name: string) {
  if (!ok) throw new Error('FAIL: ' + name);
  passed++; console.log('PASS: ' + name);
}
function throws(fn: () => unknown, name: string) {
  let failed = false; try { fn(); } catch { failed = true; } check(failed, name);
}
function near(a: number, b: number) { return Math.abs(a - b) < 1e-10; }
check(inputLimit(budget) === 400, 'business cap');
check(inputLimit({ ...budget, inputCap: 2000 }) === 880, 'context limit');
throws(() => inputLimit({ ...budget, outputReserve: 1000 }), 'impossible budget');
throws(() => inputLimit({ ...budget, margin: -1 }), 'negative margin');
const result = pack(base, [huge, a, b], [], tight, counter);
check(result.ok && result.request.evidence.length === 2, 'large optional item skipped');
check(result.ok && result.skipped.join() === 'large', 'skipped list');
check(result.ok && result.inputTokens === tight.inputCap, 'exact boundary accepted');
check(result.ok && result.inputTokens === counter(result.request), 'full request recounted');
const required = pack(base, [huge, a, b], ['exceptions'], { ...budget, inputCap: sized([b]) }, counter);
check(required.ok && required.request.evidence[0].id === 'exceptions', 'required evidence prioritized');
const missing = pack(base, [a], ['exceptions'], budget, counter);
check(!missing.ok && missing.reason === 'required-evidence-missing', 'missing required evidence');
const oversize = pack(base, [huge], ['large'], budget, counter);
check(!oversize.ok && oversize.reason === 'required-evidence-too-large', 'oversized required evidence');
const fixed = pack(base, [], [], { ...budget, inputCap: 1 }, counter);
check(!fixed.ok && fixed.reason === 'fixed-context-too-large', 'fixed context overflow');
const dup = pack(base, [a, a, b], ['policy', 'policy'], budget, counter);
check(dup.ok && dup.request.evidence.length === 2, 'duplicate evidence removed');
throws(() => pack(base, [a, { ...a, text: 'Different' }], [], budget, counter), 'conflicting ID rejected');
throws(() => pack(base, [{ id: '', text: 'x' }], [], budget, counter), 'invalid evidence rejected');
throws(() => pack(base, [a], [], budget, () => NaN), 'invalid count rejected');
const empty = pack(base, [], [], budget, counter);
check(empty.ok && empty.request.evidence.length === 0, 'empty evidence permitted at packing layer');
check(result.ok && result.request.question === base.question && result.request.instructions === base.instructions, 'fixed context preserved');
const rates = { inputPerMillion: 2, cachedPerMillion: 0.5, outputPerMillion: 8, embeddingPerMillion: 0.1 };
const usage = { inputTokens: 3000, cachedInputTokens: 1000, outputTokens: 300, embeddingTokens: 200 };
check(near(cost(usage, rates), 0.00692), 'cached and uncached token accounting');
check(near(cost({ ...usage, cachedInputTokens: 0 }, rates), 0.00842), 'cache miss cost');
check(near(cost(usage, rates, 0.01), 0.01692), 'additional charge');
check(near(cost({ inputTokens: 0, cachedInputTokens: 0, outputTokens: 0, embeddingTokens: 0 }, rates), 0), 'zero usage');
throws(() => cost({ ...usage, cachedInputTokens: 4000 }, rates), 'invalid cache usage');
throws(() => cost({ ...usage, outputTokens: -1 }, rates), 'negative token usage');
throws(() => cost(usage, { ...rates, inputPerMillion: Infinity }), 'nonfinite rate');
throws(() => cost(usage, rates, -1), 'negative extra charge');
console.log(`${passed} fixture checks passed`);
```

Run with Node.js 22 and TypeScript 5.x:

```bash
npx tsc token-budget.ts --strict --target ES2022 --module commonjs --outDir dist
node dist/token-budget.js
```

Expected final line: `26 fixture checks passed`. The counter is a deterministic byte-count fixture. Replace it with a model-compatible request counter before using any of these limits in production. The example never claims that byte counts equal tokens.

## 4. Calculate costs using billed usage rather than prompt length alone

For a provider where cached input is included in total input and separately priced:

```text
cost = (uncachedInput × inputRate + cachedInput × cachedRate
        + output × outputRate + embedding × embeddingRate) / 1,000,000
        + additionalCharges
```

The rates are per million tokens. Providers may use different usage semantics, pricing tiers, cache-write or storage charges, tool fees, reasoning-token accounting and batch discounts. Adapt the formula to the chosen model. For example, consult the [OpenAI API pricing reference](https://platform.openai.com/pricing/) for that provider's current rates rather than copying the hypothetical rates in this guide.

Illustrative comparison at $2 per million uncached input tokens, $0.50 cached input, $8 output and $0.10 embedding tokens; all rates are hypothetical USD amounts:

| Scenario | Total input | Cached subset | Output | Query embedding | Cost per call |
| --- | ---: | ---: | ---: | ---: | ---: |
| Large unoptimized context | 20,000 | 0 | 500 | 200 | $0.04402 |
| Compact context | 3,000 | 0 | 300 | 200 | $0.00842 |
| Compact context, eligible cache hit | 3,000 | 1,000 | 300 | 200 | $0.00692 |

At 10,000 identical successful calls, these would cost $440.20, $84.20 and $69.20 respectively, before indexing costs, retries, tools, cache writes, taxes and other infrastructure. These are arithmetic examples, not real latency or accuracy benchmarks. The compact and cache-hit scenarios may not achieve the same quality as the larger prompt; evaluate them before selecting a strategy.

Track all calls associated with a logical question: query rewrites, embeddings, rerankers if billed, generation attempts and fallback models. A retry may have incurred costs even if no answer was returned. Maintain separate provider currency and rate-version metadata; avoid rounding per token or per call when accumulating a ledger.

## 5. Reduce waste while protecting answer quality

### Adaptive retrieval and evidence diversity

Use a narrow candidate set for exact FAQ or SKU queries, and broaden it for complex comparisons or multi-hop questions. A fixed top-k value may either waste context or miss necessary evidence. Combine lexical and dense retrieval, then rerank based on relevance and applicable metadata. [Guide 13](./hybrid-rag-search.md) implements hybrid ranking.

Preserve required complementary passages: a return policy and its exceptions, a product specification and compatibility notes, or a contract clause and its applicable definition. Simply selecting the shortest chunks or highest score can omit crucial context. Required IDs in the example are a hook for this policy, not a solution for identifying them automatically. When no evidence remains, a grounded chatbot must apply its answer or abstention policy.

### Deduplicate and compress carefully

Remove repeated IDs or verified duplicate passages within the authorized scope. Near-duplicate text may differ in a price, date, negation or exception; never collapse it blindly. Extractive compression can preserve verbatim sentences and their original offsets; abstractive summaries can introduce errors and add model calls. Compare net cost and fidelity before adopting compression. See [Guide 14](./rag-document-deduplication.md).

### Keep history and tools bounded

Retain essential user constraints and recent references. For older conversation turns, use a reviewed summary or structured state, with provenance and privacy controls. Do not let a summary override system policy or carry stale authorization. Bound tool output to the necessary fields and paginate large lists. Avoid putting secrets or raw personal data in model context. Follow [Guide 18](./rag-prompt-injection-prevention.md) for untrusted content and tool authorization.

### Separate provider prompt caching from application answer caching

Provider prompt caching can discount or accelerate eligible repeated prefixes depending on the model and service. Preserve stable instructions where possible, but do not restructure permissions merely to improve cache hits. Cached input still consumes context capacity. An application answer cache is a separate feature: key it by authenticated scope, corpus revision, model, configuration and applicable personalization, and expire stale or sensitive answers. Never share private answer caches across tenants. [Guide 08](./rag-vs-fine-tuning-vs-cag.md) discusses related architectural tradeoffs.

## 6. Measure cost per useful answer

A cost-reduction experiment needs a fixed evaluation set, comparable model settings and a consistent corpus snapshot. Include exact facts, multilingual questions, exception-heavy policies, questions that require multiple sources and unanswerable requests. Log token usage, latency, citation validity and answer quality for every variant.

| Metric | Why it matters |
| --- | --- |
| Cost per attempted question | Includes failed calls and retries |
| Cost per acceptable answer | Penalizes cost reductions that harm quality |
| Input/output token percentiles | Finds oversized tail requests |
| Cache hit rate and cached tokens | Distinguishes actual savings from assumed savings |
| Recall@K and required-evidence coverage | Detects over-aggressive retrieval reduction |
| Supported claim rate and abstention accuracy | Detects incomplete or ungrounded answers |
| p95 latency | Captures slow retrieval and repeated model calls |
| Unauthorized evidence rate | Must remain zero in security regression fixtures |

For example, if a test variant costs $5 for 100 questions but only 50 answers meet the rubric, its cost per acceptable answer is $0.10. Another variant costing $7 with 90 acceptable answers costs about $0.078 per acceptable answer. The cheaper per-attempt option is not necessarily the more economical system. If no answers are acceptable, report the ratio as undefined rather than zero. See [Guide 16](./rag-retrieval-evaluation.md) for a reproducible metric harness.

Use quality gates before rolling out: required evidence coverage, answer correctness and authorization checks must meet your established thresholds. Compare performance by segment, not just averages. Use a shadow or canary deployment and retain the ability to revert prompt, retrieval and budget settings.

## 7. Related Knogents resources

For broader architecture context, read [What is retrieval-augmented generation?](https://knogents.com/articles/what-is-retrieval-augmented-generation). The [Knogents RAG chatbot platform](https://knogents.com/rag-chatbot) describes a managed approach to knowledge ingestion and retrieval. These links explain the product and related concepts; the code in this article is an independent reference, not a production billing implementation or a claim about actual platform savings.

## Conclusion

Token optimization is a request-design and evaluation problem. Count the actual request, reserve capacity for generation, keep mandatory evidence intact, and measure billed usage across every attempt. Reduce redundant evidence and history before sacrificing answer completeness. The most useful optimization target is cost per acceptable, authorized answer, not the smallest possible prompt.
