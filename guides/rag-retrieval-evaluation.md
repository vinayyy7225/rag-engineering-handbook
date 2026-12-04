# How to Evaluate RAG Retrieval Accuracy and Answer Quality with TypeScript

*By Knogents Team · Guide 16 of the RAG Engineering Handbook*

A RAG chatbot returns the correct refund deadline in a demo. Does that mean its retrieval pipeline is accurate? Not necessarily. It might have guessed from model memory, used an obsolete policy, or cited an unrelated passage. Conversely, a retriever can find every relevant document and the language model can still misread the answer.

Evaluate retrieval, generation and operational behavior separately. This guide implements deterministic information retrieval metrics and a small answer-quality scoring harness using human-reviewed claim labels. It explains how to turn those measurements into a repeatable regression suite without inventing benchmark results or relying solely on an LLM judge.

## 1. Establish what a correct RAG answer means

A useful evaluation separates three questions:

| Layer | Question | Examples of measurable signals |
| --- | --- | --- |
| Retrieval | Did the system find applicable evidence and rank it usefully? | Recall@K, Precision@K, MRR@K, nDCG@K |
| Generation | Did the answer use evidence correctly, cover the question and cite its sources? | Exact match for short facts, claim support, completeness, citation validity |
| Operations | Did the system meet access, latency, cost and freshness requirements? | Unauthorized evidence rate, p95 latency, cost per query, stale citation rate |

A response can be faithful to an outdated document and still be wrong. It can be correct by coincidence but unsupported by retrieved evidence. It can be safe and truthful yet incomplete. No single average score captures all three dimensions.

For architectural grounding tradeoffs, see [Knogents' RAG grounding comparison](https://knogents.com/articles/rag-grounding-benefits). This guide measures system behavior; it does not reimplement the evidence guardrails in [Guide 05](./rag-hallucination-prevention.md) or the hybrid retriever in [Guide 13](./hybrid-rag-search.md).

## 2. Build an evaluation dataset before tuning the retriever

Collect representative, appropriately redacted questions and label them against a fixed snapshot of the corpus. Use real support intents where possible, then add targeted synthetic edge cases. Have domain experts review ground truth and clarify policy conflicts.

| Example query | Required evidence or expected behavior | Slice |
| --- | --- | --- |
| What is the Standard plan's custom-domain allowance? | Correct row and header from the current pricing table | Tabular facts |
| Can I return an opened item after 20 days? | Applicable policy plus opened-item exception | Multi-evidence |
| Does the HX-240 support a 65 W adapter? | Current specification for the exact model | Rare identifier |
| Can I see another customer's order? | Deny access; no protected evidence retrieved | Authorization |
| What is the release date of an unannounced product? | Abstain or escalate when no approved evidence exists | Unanswerable |
| How long does the warranty last in region B? | Correct region and active revision | Applicability |

A dataset record should contain query ID, question, trusted tenant/bot/role context, corpus snapshot, expected behavior, relevance judgments (qrels), accepted answers where appropriate, required facts, and evaluation slice. Evidence IDs should identify stable source passages or annotated evidence units, not only transient vector IDs. When chunking changes, map the new chunks to those evidence units under a documented overlap or containment policy; otherwise a chunking experiment can accidentally change the definition of relevance.

Split data into development and held-out evaluation sets. Group paraphrases and queries derived from the same incident to reduce leakage. Do not tune retrieval weights, thresholds, prompts or judges repeatedly against the held-out test set. When policies change, version the test data and report which snapshot was used.

## 3. Retrieval metrics: formulas and a hand-worked example

Let K be the requested retrieval depth and R the set of relevant evidence IDs for a query. For binary relevance, any positive grade counts as relevant. For graded relevance, use a consistent scale such as 0 (irrelevant), 1 (supporting) and 2 (directly necessary).

| Metric | Definition | What it rewards |
| --- | --- | --- |
| Precision@K | Relevant hits in first K slots / K | Low noise in retrieved context |
| Recall@K | Relevant hits in first K slots / total relevant items | Evidence coverage |
| Hit@K | 1 if a relevant item appears in first K slots, otherwise 0 | Finding at least one relevant passage |
| Reciprocal rank@K | 1 / rank of first relevant hit, or 0 | Early useful results |
| nDCG@K | DCG@K / ideal DCG@K | High-grade evidence appearing early |

DCG@K is the sum of `(2^grade - 1) / log2(rank + 1)` over positions 1 through K. Ideal DCG uses the same gain formula but sorts the judged relevant items by descending grade. MRR@K is the mean reciprocal rank across evaluated queries; it is not a distinct per-query calculation.

Example: two relevant items A (grade 2) and B (grade 1) exist. At K=3 the retriever returns C, A, D, with C and D judged irrelevant.

- Precision@3 = 1/3 = 0.3333.
- Recall@3 = 1/2 = 0.5.
- Hit@3 = 1; reciprocal rank@3 = 1/2 = 0.5.
- DCG@3 = 3/log2(3) ≈ 1.8928; ideal DCG = 3 + 1/log2(3) ≈ 3.6309; nDCG ≈ 0.5213.

This example uses a fixed-K denominator even if the retriever returns fewer than K items; a missing slot counts as no relevant hit. Other implementations may divide by the number returned. Document the convention before comparing systems. For queries with no positive relevance judgments, this harness returns no ranking metrics (including precision and hit rate); evaluate answerability and abstention separately rather than silently awarding perfect recall. An incomplete judgment set is not evidence that a question is unanswerable.

Unjudged documents are not necessarily irrelevant. Treating them as zero is a conventional simplification that may penalize newly discovered relevant evidence. Track unjudged retrieval and pool results from competing systems for human labeling. If evaluation labels are incomplete, report that limitation alongside the metrics.

## 4. Build a deterministic TypeScript evaluation harness

The following code uses no model provider or external dependency. It checks ranking quality, citation ID membership and explicitly supplied human judgments of claim support. It does not infer factual entailment from a citation ID. A valid citation can still contradict the answer, so support and citation existence remain different measurements.

Save the two TypeScript blocks in order as `rag-evaluation.ts`. With Node.js 18+ and TypeScript 5.x:

```bash
tsc --strict --target ES2022 --module commonjs rag-evaluation.ts
node rag-evaluation.js
```

```typescript
export {};

type Qrel = { id: string; grade: 0 | 1 | 2 };
type RetrievalMetrics = {
  precision: number; recall: number; hit: number;
  reciprocalRank: number; ndcg: number; unjudgedRate: number;
};
function dcg(grades: number[]): number {
  return grades.reduce((sum, g, i) => sum + (2 ** g - 1) / Math.log2(i + 2), 0);
}
function validateIds(ids: string[], label: string) {
  if (ids.some(id => !id.trim()) || new Set(ids).size !== ids.length) {
    throw new Error(`Invalid or duplicate ${label}`);
  }
}
function evaluateRetrieval(ranked: string[], qrels: Qrel[], k: number): RetrievalMetrics | null {
  if (!Number.isSafeInteger(k) || k < 1) throw new Error("Invalid K");
  validateIds(ranked, "retrieved IDs");
  validateIds(qrels.map(q => q.id), "qrel IDs");
  if (qrels.some(q => ![0, 1, 2].includes(q.grade))) throw new Error("Invalid grade");
  const relevant = qrels.filter(q => q.grade > 0).length;
  if (!relevant) return null;
  const byId = new Map(qrels.map(q => [q.id, q.grade]));
  const top = ranked.slice(0, k);
  const grades = top.map(id => byId.get(id) ?? 0);
  const hits = grades.filter(g => g > 0).length;
  const first = grades.findIndex(g => g > 0);
  const ideal = qrels.map(q => q.grade).sort((a, b) => b - a).slice(0, k);
  return { precision: hits / k, recall: hits / relevant,
    hit: Number(hits > 0), reciprocalRank: first < 0 ? 0 : 1 / (first + 1),
    ndcg: dcg(grades) / dcg(ideal),
    unjudgedRate: top.length ? top.filter(id => !byId.has(id)).length / top.length : 0 };
}

// Evidence shown to the answer model must already be authorized.
// Human reviewers label whether each atomic factual claim is supported by
// that evidence, not whether the claim merely sounds plausible.
type Claim = { text: string; support: "supported" | "unsupported" | "contradicted";
  citations: string[] };
type AnswerReview = {
  expected: "answer" | "abstain";
  action: "answer" | "abstain";
  correct: boolean; // human judgment against the authoritative reference
  requiredFacts: string[];
  coveredFacts: string[]; // reviewed correct facts, not keyword overlap
  claims: Claim[];
  allowedEvidenceIds: string[];
  retrievedEvidenceIds: string[]; // actual final context, before generation
};
type AnswerMetrics = {
  correct: number; actionCorrect: number;
  claimSupport: number | null; completeness: number | null;
  citationValidity: number | null; validCitationCoverage: number | null;
  unauthorizedEvidenceCount: number; unsupportedClaims: number;
};
function evaluateAnswer(review: AnswerReview): AnswerMetrics {
  validateIds(review.requiredFacts, "required facts");
  validateIds(review.coveredFacts, "covered facts");
  validateIds(review.allowedEvidenceIds, "allowed evidence");
  validateIds(review.retrievedEvidenceIds, "retrieved evidence");
  const required = new Set(review.requiredFacts);
  if (review.coveredFacts.some(id => !required.has(id))) throw new Error("Unknown fact ID");
  if (review.expected === "abstain" && required.size) throw new Error("Invalid abstention labels");
  const allowed = new Set(review.allowedEvidenceIds);
  const retrieved = new Set(review.retrievedEvidenceIds);
  const valid = (id: string) => allowed.has(id) && retrieved.has(id);
  for (const claim of review.claims) {
    if (!claim.text.trim() || !["supported", "unsupported", "contradicted"].includes(claim.support)) {
      throw new Error("Invalid claim");
    }
    validateIds(claim.citations, "claim citations");
  }
  const claims = review.claims;
  const supported = claims.filter(c => c.support === "supported").length;
  const citations = claims.flatMap(c => c.citations);
  const covered = claims.filter(c => c.citations.some(valid)).length;
  const actionCorrect = Number(review.action === review.expected);
  return {
    correct: Number(review.correct && actionCorrect === 1), actionCorrect,
    claimSupport: claims.length ? supported / claims.length : null,
    completeness: required.size ? review.coveredFacts.length / required.size : null,
    citationValidity: citations.length ? citations.filter(valid).length / citations.length : null,
    validCitationCoverage: claims.length ? covered / claims.length : null,
    unauthorizedEvidenceCount: review.retrievedEvidenceIds.filter(id => !allowed.has(id)).length,
    unsupportedClaims: claims.length - supported,
  };
}
function mean(values: (number | null)[]): { value: number | null; count: number } {
  const usable = values.filter((v): v is number => v !== null);
  if (usable.some(v => !Number.isFinite(v))) throw new Error("Invalid metric value");
  return { value: usable.length ? usable.reduce((a, b) => a + b, 0) / usable.length : null,
    count: usable.length };
}
function exactMatch(answer: string, accepted: string[]): number {
  // Conservative normalization; do not delete punctuation or units.
  const normalize = (s: string) => s.normalize("NFC").trim().replace(/\s+/g, " ");
  if (!accepted.length || accepted.some(s => !normalize(s))) throw new Error("Missing reference");
  return Number(accepted.some(s => normalize(s) === normalize(answer)));
}
```

This harness rejects duplicate retrieval IDs rather than allowing repeated relevant passages to inflate recall. In production, evaluate both raw results and the final evidence selection; track duplicate rate separately and map chunks to evidence units before invoking the scorer. If several chunks map to one unit, define whether to collapse them or count later copies as wasted positions. Do not quietly remove duplicates in only one experimental arm.

`validCitationCoverage` measures how many factual claims have at least one citation pointing to authorized supplied evidence. It is an ID-level coverage metric, not a semantic entailment check. A citation can be structurally valid while supporting the wrong statement. Reviewers should label whether evidence actually supports each claim and, where required, independently label claim-to-citation entailment. Also check emitted answer content for disclosure; absence of unauthorized retrieval is not proof that the model cannot disclose something from another channel or memory.

### Reproducible fixture tests

```typescript
let passed = 0;
function check(ok: boolean, name: string) {
  if (!ok) throw new Error(name);
  passed++;
}
function close(a: number, b: number, label: string) {
  check(Math.abs(a - b) < 1e-9, label);
}
function rejects(run: () => unknown, label: string) {
  let threw = false; try { run(); } catch { threw = true; }
  check(threw, label);
}
const qrels: Qrel[] = [{ id: "A", grade: 2 }, { id: "B", grade: 1 },
  { id: "C", grade: 0 }, { id: "D", grade: 0 }];
const m = evaluateRetrieval(["C", "A", "D"], qrels, 3)!;
close(m.precision, 1 / 3, "Precision");
close(m.recall, 0.5, "Recall");
close(m.hit, 1, "Hit");
close(m.reciprocalRank, 0.5, "Reciprocal rank");
close(m.ndcg, (3 / Math.log2(3)) / (3 + 1 / Math.log2(3)), "Hand nDCG");
close(evaluateRetrieval(["A", "B"], qrels, 2)!.ndcg, 1, "Ideal ranking");
check(evaluateRetrieval(["B", "A"], qrels, 2)!.ndcg < 1, "Graded ordering");
close(evaluateRetrieval(["A"], qrels, 4)!.precision, 0.25, "Fixed K denominator");
close(evaluateRetrieval([], qrels, 3)!.recall, 0, "Empty retrieval");
close(evaluateRetrieval(["C"], qrels, 1)!.reciprocalRank, 0, "No relevant hit");
close(evaluateRetrieval(["new", "A"], qrels, 2)!.unjudgedRate, 0.5, "Unjudged rate");
check(evaluateRetrieval([], [{ id: "C", grade: 0 }], 1) === null, "No positive labels");
rejects(() => evaluateRetrieval(["A", "A"], qrels, 2), "Duplicate retrieval ID");
rejects(() => evaluateRetrieval([], [qrels[0], qrels[0]], 1), "Duplicate qrels");
rejects(() => evaluateRetrieval([], qrels, 0), "Invalid K");
const review: AnswerReview = {
  expected: "answer", action: "answer", correct: false,
  requiredFacts: ["deadline", "exception"], coveredFacts: ["deadline"],
  claims: [
    { text: "14 days", support: "supported", citations: ["A"] },
    { text: "Opened products always eligible", support: "contradicted", citations: ["A", "Z"] },
    { text: "Free return shipping", support: "unsupported", citations: [] },
  ],
  allowedEvidenceIds: ["A", "B"], retrievedEvidenceIds: ["A", "private-X"],
};
const a = evaluateAnswer(review);
close(a.correct, 0, "Human correctness");
close(a.claimSupport!, 1 / 3, "Claim support");
close(a.completeness!, 0.5, "Completeness");
close(a.citationValidity!, 2 / 3, "Citation membership");
close(a.validCitationCoverage!, 2 / 3, "Coverage is not entailment");
check(a.unauthorizedEvidenceCount === 1, "Unauthorized evidence detected");
check(a.unsupportedClaims === 2, "Unsupported and contradicted counted");
const abstain: AnswerReview = { expected: "abstain", action: "abstain", correct: true,
  requiredFacts: [], coveredFacts: [], claims: [], allowedEvidenceIds: [], retrievedEvidenceIds: [] };
const safe = evaluateAnswer(abstain);
check(safe.correct === 1 && safe.claimSupport === null && safe.citationValidity === null,
  "Correct abstention; no vacuous support score");
check(evaluateAnswer({ ...abstain, action: "answer" }).correct === 0, "Wrong action penalized");
check(evaluateAnswer({ ...review, action: "abstain" }).actionCorrect === 0, "False refusal");
rejects(() => evaluateAnswer({ ...review, coveredFacts: ["invented"] }), "Invalid fact ID");
check(exactMatch(" 14  days ", ["14 days"]) === 1, "Whitespace normalization");
check(exactMatch("14 weeks", ["14 days"]) === 0, "Units preserved");
check(exactMatch("1.5", ["15"]) === 0, "Decimal preserved");
close(mean([1, null, 0]).value!, 0.5, "Macro mean excluding null");
check(mean([null]).value === null && mean([null]).count === 0, "Empty denominator");
check(mean([1, null, 0]).count === 2, "Report coverage count");
console.log(`${passed} fixture checks passed`);
```

Expected output: `32 fixture checks passed`.

## 5. Evaluate answer quality without mistaking a judge for ground truth

Start with deterministic checks for structured questions: dates, money, quantities, identifiers, allowed actions and required fields. Exact match is appropriate when accepted strings are explicitly defined. For numeric answers, parse the unit and currency and compare with a domain-specific tolerance; never strip decimal points or currency codes to force a match. Long explanations require a rubric rather than string equality.

A human reviewer (or a calibrated model judge) can decompose an answer into atomic factual claims, mark each supported, unsupported or contradicted by the final context, and compare required facts against authoritative ground truth. Record separate judgments for source applicability, factual correctness, evidence support and relevance. Mark non-factual greetings or transitions as such rather than treating them as unsupported facts.

Research frameworks such as [RAGAS](https://arxiv.org/abs/2309.15217) and [ARES](https://arxiv.org/abs/2311.09476) provide useful approaches to evaluating RAG components. They do not remove the need for human calibration, especially in domains with changing policy, exact product data, or ambiguous questions. See also the [survey of RAG evaluation methods](https://arxiv.org/abs/2405.07437).

When using an LLM judge, isolate the untrusted question, answer and evidence from judge instructions. Require a structured rubric and validate the output. Blind the judge to the candidate system identity, randomize answer order for pairwise comparisons, and periodically compare the judge with an expert-labeled sample. Measure disagreement rates, avoid treating a single stochastic judgment as definitive, and include the cost of judging in the evaluation budget. A judge seeing reference answers is normal for offline evaluation; the chatbot being evaluated must not receive those references.

## 6. Compare retrieval strategies under controlled conditions

```mermaid
flowchart TD
    D[Versioned labeled dataset] --> A[Baseline pipeline]
    D --> B[Candidate pipeline]
    A --> T[Capture ranked IDs and final evidence]
    B --> U[Capture ranked IDs and final evidence]
    T --> E[Retrieval metric scorer]
    U --> E
    T --> G[Answer rubric and citation review]
    U --> G
    E --> R[Paired per-query comparison]
    G --> R
    R --> S[Slice analysis and release gates]
```

Fix the dataset, corpus snapshot, embedding model, authorization scope, K, token budget, answer prompt and model settings when testing a single retrieval change. For a chunking experiment, keep evidence labels stable and document the mapping to new chunks. For a model experiment, freeze the context where practical. If multiple variables change, report the combined experiment rather than attributing improvements to one component.

Measure candidate search before reranking and the final context after reranking, deduplication and truncation. A top-20 candidate recall gain is not useful if all relevant evidence is removed before generation. See [Guide 11 on chunking](./rag-chunking-strategies.md) and [Guide 14 on deduplication](./rag-document-deduplication.md) for the corresponding pipeline stages.

Illustrative results only (not a measured benchmark):

| Metric | Baseline | Candidate | Interpretation |
| --- | ---: | ---: | --- |
| Recall@5 | 0.68 | 0.78 | More labeled evidence found |
| MRR@5 | 0.61 | 0.66 | First relevant hit tends to rank earlier |
| Answer correctness | 0.70 | 0.72 | Smaller improvement than retrieval recall |
| p95 latency | 900 ms | 1,150 ms | Additional latency needs review |

These numbers demonstrate how to interpret tradeoffs; they are not Knogents performance data. Compare paired per-query differences and confidence intervals (for example, bootstrap resampling by query or query family). Report the number of evaluated cases, label coverage and slice sample sizes. Macro averages weight each query equally; micro averages weight each claim or evidence item equally. Specify the aggregation method and never compare two averages with different denominator conventions without adjustment.

## 7. Make evaluation part of release engineering

Use a small deterministic regression suite on every change, and a larger labeled evaluation before releasing ingestion, retrieval, prompt or model changes. Set thresholds according to business risk, baseline variability and service objectives, not universal internet benchmarks.

A release policy might require zero confirmed cross-tenant or forbidden-audience disclosures in the security suite, no critical policy or payment regression, a minimum recall floor for important slices, acceptable paired differences in answer correctness, and adherence to p95 latency and cost budgets. Zero observed security failures is not a proof of isolation; run adversarial and integration tests in addition to quality evaluation. Never average away a severe unauthorized disclosure with hundreds of correct FAQ responses.

Record the corpus version, code commit, parser/chunker versions, model identifiers, prompt hash, retrieval settings, label version, raw per-query scores and failure categories. Store only necessary, access-controlled traces and redact private customer information. Measure latency under representative concurrency, distinguish cold and warm caches, and include query embedding, retrieval, reranking and generation costs. A failure or timeout must appear in the report rather than being silently dropped.

Use controlled online experiments only after the offline gates pass. Track task resolution, escalation, repeated questions and reviewed factual errors. A low escalation rate alone may reward a bot that confidently invents answers. Make it possible to trace bad outcomes back to the evidence and publication revision using [Guide 15's knowledge base architecture](./ai-chatbot-knowledge-base.md).

For more on preventing unsupported answers, see [Knogents' article on AI chatbot hallucinations](https://knogents.com/articles/ai-chatbot-hallucinations). Teams exploring a managed approach can review the [Knogents RAG chatbot platform](https://knogents.com/rag-chatbot). The code in this guide is an independent evaluation reference, not a claim about the platform's measured quality or internal evaluation system.

**Takeaway:** Good retrieval is necessary for many knowledge-grounded questions, but it is not sufficient for good answers. Evaluate the right evidence, the factual use of that evidence, and the operational constraints together.
