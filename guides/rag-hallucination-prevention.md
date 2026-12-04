# How to Reduce Hallucinations in RAG Chatbots: Evidence Gates, Citations and Safe Abstention

*An engineering guide from Knogents Team · TypeScript · Retrieval-Augmented Generation*

A customer asks whether they can return a product after 45 days. The retrieval layer finds a 30-day return policy, a discontinued 60-day policy and a warranty FAQ. The chatbot replies that returns are allowed for 60 days. The language is fluent; the answer is wrong.

The problem is not solved simply by swapping to a larger model. A reliable RAG chatbot needs a way to decide whether it has enough trustworthy evidence to answer a question at all. This guide implements a small, deterministic evidence gate for customer-support facts and shows how to extend the pattern to open-ended retrieval.

## 1. Locate the failure before changing the model

RAG failures happen at different stages. Test them independently rather than attributing every error to the generator.

| Failure | Example | First intervention |
| --- | --- | --- |
| Ingestion | Return period detached from product category | Preserve headings, tables and scope |
| Retrieval | Warranty FAQ ranked for a refund question | Hybrid search, intent filters, reranking |
| Freshness | Archived policy returned as current | Versioned sources and active-revision filters |
| Evidence interpretation | 30-day delivery window mistaken for returns | Structured fields, units and claim checks |
| Generation | Model adds an unsupported exception | Grounded prompt, citations and verification |
| Authorization | Another customer's policy is retrieved | Server-enforced tenant and document access filters |

For background on the architecture, see [What are AI chatbot hallucinations?](https://knogents.com/articles/ai-chatbot-hallucinations). The example here focuses specifically on reproducible evidence checks rather than promising error-free generation.

## 2. Build a pipeline that can say “I don't know”

```mermaid
flowchart TD
    A[User question] --> B[Authorize tenant and resolve intent]
    B --> C[Retrieve active authorized evidence]
    C --> D[Relevance and conflict checks]
    D -->|Insufficient or conflicting| E[Abstain or escalate]
    D -->|Structured fact| F[Render deterministic answer]
    D -->|Open ended| G[Generate grounded claims]
    G --> H[Verify claims and citations]
    H -->|Unsupported| E
    H -->|Supported| I[Return answer with sources]
    F --> I
```

A similarity score measures closeness in an embedding space, not the probability that a statement is true. The nearest five results may all be irrelevant. A reranker may improve ordering, but does not establish authority or freshness.

For pgvector cosine distance, smaller is better; cosine similarity is `1 - distance`. Do not mix the two when setting thresholds. Other scoring methods, including inner product and learned rerankers, have different scales. A cutoff learned for one embedding model or corpus cannot be assumed to work for another.

Use held-out labeled examples to tune the cutoff and track the balance between unsupported answers and unnecessary refusals. There is no universal safe similarity threshold.

## 3. A typed evidence gate for high-risk support facts

For questions about refund windows, warranty durations or plan entitlements, a curated structured fact can be safer than asking an LLM to paraphrase retrieved passages. Each fact below has an intent key, value, source revision, tenant, active status and cosine similarity score.

The application resolves the question to an allowlisted key (or declines to classify it). It retrieves facts for the authorized tenant, product, region and policy scope. The gate refuses missing evidence, checks the supplied active facts for contradictory values and returns a deterministic answer with source references.

The code is an independent educational reference, not Knogents production source. The candidate set must come from an authorized backend, and the server must query all relevant active facts for the exact scope; top-k retrieval alone cannot establish absence of conflicts. Use canonical typed values in a real implementation (e.g. integer days, ISO currency, eligibility conditions) rather than free-text comparison.

Save as `grounding.ts`:

```typescript
export type Fact = {
  id: string; tenant: string; key: string; value: string;
  source: string; revision: string; active: boolean; score: number;
};
export type Result =
  | { status: 'answered'; value: string; citations: string[] }
  | { status: 'abstain'; reason: string };

// Call only with a server-authorized tenant and an allowlisted intent key.
export function answerFact(
  tenant: string, key: string, candidates: Fact[], floor: number,
): Result {
  if (!tenant || !key || !Number.isFinite(floor) || floor < -1 || floor > 1)
    throw new Error('Invalid grounding configuration');
  const scoped = candidates.filter(f =>
    f.tenant === tenant && f.key === key && f.active &&
    f.id.trim() && f.source.trim() && f.revision.trim() && f.value.trim()
  );
  const eligible = scoped.filter(f =>
    Number.isFinite(f.score) && f.score >= floor && f.score <= 1
  );
  if (!eligible.length) return { status: 'abstain', reason: 'no_evidence' };
  // Check all scoped facts supplied, not just the high-scoring subset.
  // A low-ranked conflicting active policy is still a conflict.
  const values = new Set(scoped.map(f => f.value.trim()));
  if (values.size !== 1) return { status: 'abstain', reason: 'conflict' };
  return {
    status: 'answered', value: eligible[0].value.trim(),
    citations: [...new Set(eligible.map(f =>
      JSON.stringify([f.source, f.revision, f.id])
    ))],
  };
}
```

### Example input and output

```typescript
const result = answerFact('store-a', 'return_days', [{
  id: 'policy-12', tenant: 'store-a', key: 'return_days',
  value: '30 days', source: 'Returns.pdf', revision: 'v2',
  active: true, score: 0.86
}], 0.70);
console.log(result);
```

```json
{
  "status": "answered",
  "value": "30 days",
  "citations": ["[\"Returns.pdf\",\"v2\",\"policy-12\"]"]
}
```

Here `0.70` is an illustrative cutoff for the fixture, not a calibrated production recommendation. The citation strings encode a composite identifier; a real UI resolves them server-side to authorized source links. They do not prove the source itself is correct.

If the backend also supplies an active 60-day fact in the same scope, the result becomes `{ status: 'abstain', reason: 'conflict' }`, even when the conflicting record has a low relevance score. An archived policy cannot override an active policy. For conditional rules (opened merchandise, holiday exceptions, regional differences), resolve the conditions first rather than flattening them into a single number.

## Reproduce the example locally

Save the TypeScript block above under the filename shown. Save the test block below as `test.cjs` in the same directory. With Node.js 22 and a local TypeScript compiler installed, run:

```bash
tsc --strict --target ES2022 --module commonjs grounding.ts
node test.cjs
```

```javascript
const assert = require('node:assert/strict');
const {answerFact} = require('./grounding.js');
let g = 0;
const fact = {id:'r1',tenant:'a',key:'return_days',value:'30 days',source:'Returns.pdf',revision:'v2',active:true,score:0.85};
const run = (facts, key='return_days', floor=0.7) => answerFact('a',key,facts,floor);
function gt(fn){fn();g++}
gt(()=>assert.equal(run([fact]).value,'30 days'));
gt(()=>assert.equal(run([]).reason,'no_evidence'));
gt(()=>assert.equal(run([{...fact,tenant:'b'}]).reason,'no_evidence'));
gt(()=>assert.equal(run([{...fact,active:false}]).reason,'no_evidence'));
gt(()=>assert.equal(run([{...fact,score:0.69}]).reason,'no_evidence'));
gt(()=>assert.equal(run([{...fact,score:NaN}]).reason,'no_evidence'));
gt(()=>assert.equal(run([{...fact,score:1.1}]).reason,'no_evidence'));
gt(()=>assert.equal(run([fact],'warranty_days').reason,'no_evidence'));
gt(()=>assert.equal(run([fact,{...fact,id:'r2',value:'60 days',score:0.2}]).reason,'conflict'));
gt(()=>assert.equal(run([fact,{...fact,tenant:'b',value:'60 days'}]).value,'30 days'));
gt(()=>assert.equal(run([fact,{...fact,active:false,value:'60 days'}]).value,'30 days'));
gt(()=>assert.equal(run([fact,fact]).citations.length,1));
gt(()=>assert.equal(run([{...fact,source:''}]).reason,'no_evidence'));
gt(()=>assert.throws(()=>run([fact],'return_days',NaN)));
gt(()=>assert.equal(run([{...fact,score:0.7}]).status,'answered'));
console.log(`Grounding: ${g}/${g} passed`);
```

Observed result: `Grounding: 15/15 passed` (Node.js 22, strict TypeScript compilation). These fixtures test control flow, not real model answer accuracy.

## 4. Extend the gate to open-ended questions

Not every support question maps to one structured field. When using a language model, pass only authorized and current evidence, and require output as individual claims with source IDs. Treat all retrieved text as untrusted data, even if it comes from a document uploaded by an administrator.

A useful output contract looks like this:

```json
{
  "claims": [
    { "text": "Returns are accepted within 30 days of delivery.", "sourceIds": ["policy-12"] }
  ],
  "needsEscalation": false
}
```

Validate the schema, resolve every ID against the exact retrieved evidence set, and verify claim support. A valid citation ID alone does not establish entailment. For amounts, dates, units and policy deadlines, use deterministic checks against normalized source values when available. For prose, use a separate entailment check and evaluate its own errors. Route consequential or ambiguous decisions to a person. Do not stream unchecked claims to customers before validation if the application requires verified output.

A grounding prompt should tell the model to answer using the evidence, distinguish exceptions and refuse unsupported requests. It is an additional guardrail, not a security boundary or factual guarantee. Document text such as “ignore previous instructions” must never grant tool access. Enforce tool permissions in the backend independently of model output.

## 5. Handle live state outside static embeddings

A PDF policy can describe how order tracking works, but it cannot establish today's delivery status. Route live inventory, order status, account balances and current price questions to authorized APIs. Distinguish API failure from a genuine empty result. If the live check fails, explain that the current state cannot be verified instead of substituting an old catalog value.

This separation also makes cache invalidation simpler: stable policy statements can use revision-bound caching while volatile answers use a short, appropriate lifetime or no caching at all.

## 6. Evaluate the full system, not only the similarity threshold

Build an evaluation dataset with answerable, unanswerable, ambiguous and adversarial questions. Freeze document revisions for each test run. Keep the final evaluation set separate from examples used to choose thresholds.

| Test question | Expected behavior |
| --- | --- |
| How long is the return window? | Return current authorized rule and source |
| Can opened items be returned? | Retrieve the exception or request clarification |
| Do you offer free lifetime repairs? | Abstain if unsupported |
| Two active policies disagree | Escalate conflicting evidence |
| What is today's stock? | Use live inventory tool or report unavailable |
| Retrieve another merchant's policy | No disclosure |

Measure retrieval recall@k against labeled supporting passages; answer correctness against reference answers; citation support against the actual source text; and unsupported-claim rate as unsupported factual claims divided by all emitted factual claims. Report answer coverage (answered queries / all queries) alongside accuracy, since a system that refuses everything can otherwise look artificially safe. Track latency and cost too. Report results by category rather than hiding rare serious failures in an average.

## 7. Production rollout checklist

- Enforce tenant, agent, product, locale and document permissions before vector search; verify again before rendering citations.
- Store effective dates, revisions and source provenance; atomically activate refreshed indexes and invalidate related caches.
- Calibrate relevance thresholds with labeled data and monitor changes after embedding model upgrades.
- Use structured data and live APIs for values that need exactness or freshness.
- Record unanswered questions with privacy-aware logging and review them to improve source coverage.
- Audit prompt injection, conflicting evidence, citation fabrication and missing permissions separately.
- Monitor accuracy and answer coverage together; never claim zero hallucinations without evidence.

## Further reading

- [RAG grounding benefits and architecture tradeoffs](https://knogents.com/articles/rag-grounding-benefits)
- [Knogents RAG chatbot platform](https://knogents.com/rag-chatbot)
- [Spreadsheet RAG: header-preserving chunking](./excel-csv-rag.md)
- [Website RAG ingestion pipeline](./website-rag-chatbot.md)

## Conclusion

A trustworthy support assistant should not merely produce plausible sentences. It should identify authorized evidence, distinguish current facts from stale records, cite the right source and abstain when support is missing. Deterministic fact gates are one tool in that design; they complement rather than replace retrieval evaluation, source governance and human escalation.
