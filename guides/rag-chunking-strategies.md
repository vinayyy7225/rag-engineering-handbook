# Best Chunking Strategies for RAG: Fixed-Size, Recursive, Semantic and Parent–Child Retrieval

*By Knogents Team · Guide 11 of the RAG Engineering Handbook*

The best chunk size for Retrieval-Augmented Generation (RAG) is not a universal number. It depends on what must remain together to answer a question, how your embedding model represents the text, and how much evidence the generation model can consume. A 400-token chunk might work for a help-center FAQ yet fail for a multi-step troubleshooting procedure or a legal exception that appears in the next paragraph.

This guide explains how to select a chunking strategy, implement a bounded section-aware splitter in TypeScript, and compare strategies using a reproducible retrieval evaluation. The examples are independent reference implementations, not private Knogents production code.

## 1. Why chunk boundaries affect retrieval

Imagine a help-center article with these sections:

```text
Returns > Domestic orders
Unopened items may be returned within 30 days of delivery.
Return shipping is paid by the customer unless the item is defective.

Returns > International orders
International orders may be returned within 14 days of delivery.
Customs duties are not refundable.
```

If a splitter cuts after `returned within`, the number and the condition can end up in different vectors. If it merges both regions into a long chunk, the retriever may find a relevant passage but the answer model may confuse the two deadlines. Even a correct nearest-neighbor result is not necessarily complete evidence.

Separate three design decisions:

- **Retrieval unit:** the text represented by a vector or lexical index entry.
- **Evidence unit:** the complete passage delivered to the answer model.
- **Source unit:** the stable document, version, section and original offsets used to cite or update evidence.

These units do not have to be identical. Small searchable children can identify a relevant section while a larger parent supplies its exceptions. For the fundamentals of the retrieval pipeline, see [Knogents' introduction to retrieval-augmented generation](https://knogents.com/articles/what-is-retrieval-augmented-generation).

```mermaid
flowchart TD
    A[Normalized document] --> B[Detect structural boundaries]
    B --> C{Content type}
    C -->|Prose| D[Section-aware or semantic chunks]
    C -->|Table| E[Header-preserving row chunks]
    C -->|Code| F[Symbol or block chunks]
    D --> G[Attach source and version metadata]
    E --> G
    F --> G
    G --> H[Embed searchable units]
    H --> I[Retrieve and rerank]
    I --> J[Expand parents within context budget]
    J --> K[Answer with source citations]
```

## 2. Compare the main RAG chunking strategies

| Strategy | Boundary | Suitable for | Main trade-off |
| --- | --- | --- | --- |
| Fixed-size token windows | Token count | Unstructured, uniform prose; baseline experiments | Can cut sentences and conditions apart |
| Recursive splitting | Headings, paragraphs, sentences, then smaller units | General documentation | Requires separator and language choices |
| Structure-aware splitting | HTML headings, document sections, table rows or code symbols | Help centers and structured files | Depends on a reliable parser |
| Semantic chunking | Changes in meaning between adjacent text spans | Long narrative documents with weak structure | Additional embedding work; threshold sensitivity |
| Parent–child retrieval | Small searchable children, larger evidence parents | Policies, manuals, contextual questions | Context expansion can increase prompt costs |
| Sliding windows | Repeated boundary context | Long continuous prose | Duplicate evidence and additional storage |

These approaches can be combined. For example, extract sections from HTML, recursively split each section, apply a small overlap, and attach each child to a parent. Semantic chunking is not automatically better: it can split a list of similar instructions or group unrelated facts that share vocabulary.

### Suggested starting experiments (not universal defaults)

| Corpus | Searchable unit | Initial size experiment | Overlap experiment |
| --- | --- | --- | --- |
| FAQ | One question and its answer | 128–384 tokens when splitting is needed | 0–32 tokens |
| Help-center articles | Heading and paragraph groups | 256, 384, 512 tokens | 0%, 10%, 20% |
| Policy documents | Clause or subsection | 256–768 tokens | Small, within a section |
| Technical manuals | Procedure or subsection | 384–768 tokens | Preserve complete numbered steps |
| Source code | Function, method or class | Budget based on symbol size | Prefer imports/signatures as context |
| Spreadsheets | Full rows and column labels | Budget based on row length | Usually unnecessary for independent rows |

A size experiment is a parameter sweep, not a recommendation to cut every FAQ at 128 tokens. Very short passages can be retained intact. Very long indivisible structures need a specialized representation. See [Excel and CSV header-preserving chunks](./excel-csv-rag.md) and [page-aware PDF RAG](./pdf-rag-chatbot.md) for format-specific examples; the rest of this guide focuses on choosing and evaluating strategies for prose.

## 3. Build a section-aware splitter in TypeScript

The example below accepts already parsed sections, preserves original offsets, and never merges across section boundaries. It prefers paragraph or sentence boundaries when they fit near the target budget, then falls back to word boundaries. It includes the heading in the budget, retains original whitespace inside the source slice, and validates every emitted chunk.

A `count` function is injectable so the application can use the embedding model's tokenizer. The included whitespace counter is only a deterministic test substitute, not a true token count. Overlap is measured in whitespace-delimited units in this reference; to make it strictly token-based, use tokenizer offsets instead. Long unbroken strings are rejected rather than silently truncated. Offsets are JavaScript UTF-16 code-unit offsets within the section, not byte positions or PDF coordinates.

Save this block as `chunking.ts`.

```typescript
export interface Section {
  documentId: string;
  version: string;
  sectionId: string;
  heading: string;
  text: string;
}
export interface Chunk {
  id: string;
  documentId: string;
  version: string;
  sectionId: string;
  start: number;
  end: number;
  text: string;
  content: string;
  units: number;
}
export interface Options {
  maxUnits: number;
  overlapWords: number;
  count: (text: string) => number;
}
export const countWords = (s: string): number =>
  (s.match(/\S+/gu) ?? []).length;

export function splitSections(sections: Section[], opt: Options): Chunk[] {
  if (!Number.isSafeInteger(opt.maxUnits) || opt.maxUnits < 1 ||
      !Number.isSafeInteger(opt.overlapWords) || opt.overlapWords < 0) {
    throw new Error('Invalid chunk settings');
  }
  const measure = (s: string): number => {
    const n = opt.count(s);
    if (!Number.isSafeInteger(n) || n < 0) throw new Error('Invalid count');
    return n;
  };
  const result: Chunk[] = [];
  const seen = new Set<string>();
  for (const section of sections) {
    const key = JSON.stringify([section.documentId, section.version, section.sectionId]);
    if (!section.documentId || !section.version || !section.sectionId || seen.has(key)) {
      throw new Error('Missing or duplicate section identity');
    }
    seen.add(key);
    const words = Array.from(section.text.matchAll(/\S+/gu), m => ({
      start: m.index!, end: m.index! + m[0].length, word: m[0]
    }));
    if (!words.length) continue;
    const prefix = section.heading.trim() ? `${section.heading.trim()}\n\n` : '';
    if (measure(prefix) >= opt.maxUnits) throw new Error('Heading exhausts budget');
    const body = (a: number, b: number) =>
      section.text.slice(words[a].start, words[b - 1].end);
    let start = 0;
    let previousEnd = 0;
    while (start < words.length) {
      let fit = start;
      let preferred = start;
      for (let end = start + 1; end <= words.length; end++) {
        const units = measure(prefix + body(start, end));
        if (units > opt.maxUnits) break;
        fit = end;
        const gap = end < words.length
          ? section.text.slice(words[end - 1].end, words[end].start) : '';
        if (units >= opt.maxUnits * 0.65 &&
            (/[.!?]["')\]]?$/u.test(words[end - 1].word) || /\n\s*\n/u.test(gap))) {
          preferred = end;
        }
      }
      // If overlap consumed the space, retry from the first uncovered word.
      if (fit <= previousEnd && start < previousEnd) {
        start = previousEnd;
        continue;
      }
      if (fit === start) throw new Error('Indivisible span exceeds budget');
      const end = fit === words.length || preferred <= previousEnd ? fit : preferred;
      const text = body(start, end);
      const content = prefix + text;
      const units = measure(content);
      if (units > opt.maxUnits) throw new Error('Chunk exceeds budget');
      const from = words[start].start;
      const to = words[end - 1].end;
      result.push({
        id: JSON.stringify([section.documentId, section.version, section.sectionId, from, to]),
        documentId: section.documentId, version: section.version,
        sectionId: section.sectionId, start: from, end: to,
        text, content, units
      });
      previousEnd = end;
      if (end === words.length) break;
      start = Math.max(start + 1, end - opt.overlapWords);
    }
  }
  return result;
}

export interface RankedCase {
  relevantIds: string[];
  rankedIds: string[];
}
export function evaluateRanking(cases: RankedCase[], k: number) {
  if (!Number.isSafeInteger(k) || k < 1 || !cases.length) throw new Error('Invalid evaluation');
  let recall = 0, reciprocal = 0, hit = 0;
  for (const c of cases) {
    const relevant = new Set(c.relevantIds);
    if (!relevant.size) throw new Error('Expected at least one relevant evidence ID');
    const ranked = [...new Set(c.rankedIds)].slice(0, k);
    recall += ranked.filter(id => relevant.has(id)).length / relevant.size;
    const first = ranked.findIndex(id => relevant.has(id));
    if (first !== -1) { hit++; reciprocal += 1 / (first + 1); }
  }
  return { recallAtK: recall / cases.length, hitAtK: hit / cases.length,
    mrrAtK: reciprocal / cases.length };
}
```

### Reproduce the fixture tests

Save this second block as `chunking.test.ts` in the same directory. Use Node.js and TypeScript (`npm install --save-dev typescript` if needed), then compile and execute:

```bash
npx tsc --strict --target ES2022 --module commonjs --outDir dist chunking.ts chunking.test.ts
node dist/chunking.test.js
```

```typescript
import { splitSections, countWords, evaluateRanking, Section } from './chunking';
let passed = 0;
function check(ok: boolean, label: string) {
  if (!ok) throw new Error(label); passed++;
}
function throws(fn: () => unknown) { try { fn(); return false; } catch { return true; } }
const s: Section = { documentId: 'policy', version: 'v1', sectionId: 'domestic',
  heading: 'Domestic returns', text: 'One two three four five. Six seven eight nine ten. Eleven twelve.' };
const opt = { maxUnits: 8, overlapWords: 2, count: countWords };
const chunks = splitSections([s], opt);
check(chunks.length > 1, 'splits long sections');
check(chunks.every(c => c.units <= 8 && countWords(c.content) === c.units), 'budget includes heading');
check(chunks.every(c => c.content.startsWith('Domestic returns\n\n')), 'heading preserved');
check(chunks.every(c => s.text.slice(c.start, c.end) === c.text), 'source offsets');
check(chunks.some((c, i) => i > 0 && c.start < chunks[i - 1].end), 'overlap');
check([...s.text.matchAll(/\S+/gu)].every(w => chunks.some(c => c.start <= w.index! && c.end >= w.index! + w[0].length)), 'complete coverage');
check(new Set(chunks.map(c => c.id)).size === chunks.length, 'unique IDs');
check(JSON.stringify(chunks) === JSON.stringify(splitSections([s], opt)), 'deterministic');
check(splitSections([{...s, text: '   '}], opt).length === 0, 'blank section');
check(splitSections([s, {...s, sectionId: 'international', heading: 'International', text: 'Different rules.'}], opt).every(c => c.sectionId === 'domestic' ? !c.text.includes('Different') : c.text === 'Different rules.'), 'section separation');
check(throws(() => splitSections([s, s], opt)), 'duplicate identity rejected');
check(throws(() => splitSections([s], {...opt, maxUnits: 0})), 'invalid limit rejected');
check(throws(() => splitSections([s], {...opt, count: () => NaN})), 'invalid count rejected');
check(throws(() => splitSections([s], {...opt, maxUnits: 2})), 'heading budget rejected');
check(throws(() => splitSections([{...s, heading: '', text: 'abcdefgh'}], {maxUnits: 3, overlapWords: 0, count: t => t.length})), 'oversized span rejected');
check(splitSections([s], {...opt, overlapWords: 100}).at(-1)?.end === s.text.length, 'large overlap terminates');
const m = evaluateRanking([{relevantIds:['a','b'],rankedIds:['x','a','a','b']},{relevantIds:['z'],rankedIds:['x']}], 3);
check(m.recallAtK === 0.5 && m.hitAtK === 0.5 && m.mrrAtK === 0.25, 'ranking metrics');
check(throws(() => evaluateRanking([], 3)), 'empty evaluation rejected');
console.log(`${passed} fixture checks passed`);
```

## 4. When to use semantic splitting

A semantic splitter compares adjacent sentences or small sentence groups. For normalized embeddings `u` and `v`, cosine distance is `1 - dot(u, v)`. A larger distance may indicate a topic change. In practice:

1. Segment a document into sentences using a language-aware parser.
2. Embed adjacent sentence windows to reduce noise from very short sentences.
3. Calculate boundary scores and select candidate breaks above a calibrated percentile or threshold.
4. Enforce minimum and maximum size constraints, with mandatory boundaries for unrelated sections.
5. Compare against a simpler section-aware baseline on a held-out question set.

Sentence-level embeddings increase ingestion cost. Embedding distances also vary by model and domain; a universal distance threshold is not defensible. Preserve titles and surrounding metadata even when semantic boundaries are used. For languages that do not use spaces between words, replace the reference splitter's whitespace segmentation with a language-aware segmenter or tokenizer.

## 5. Parent–child retrieval and overlap

Store a parent section once and reference it from each searchable child. Retrieve children first, group them by parent, and select the highest-scoring parent or bounded local spans. Deduplicate overlapping offsets before context assembly. Never expand a child into a parent unless both have passed the same document authorization and version checks.

For example, a child matching `30-day return` may not contain the defective-item exception. The parent section can supply the exception, while the full international return policy remains outside the evidence budget. For an oversized parent, fetch neighboring passages instead of copying the entire document.

Overlap improves continuity only where the boundary matters. With a regular 400-token window and 80-token overlap, the stride is 320 tokens. Ignoring the final partial window, indexed token volume is approximately `400 / 320 = 1.25` times the non-overlapping baseline. Repeated headings add further overhead. Measure actual token use and duplicated citations before increasing overlap. Overlap is not a substitute for preserving a table row or an access-control boundary.

## 6. Evaluate chunking without fooling yourself

A good offline evaluation holds the corpus snapshot, embedding model, retrieval method, reranker and generation prompt constant while changing one chunking setting at a time. Index configurations independently; do not let chunks from competing experiments contaminate one another.

Use stable evidence labels such as document ID, version and original character span rather than generated chunk IDs, because chunk IDs change when the strategy changes. Map retrieved chunks to gold evidence spans with a documented coverage rule. For multi-part answers, require the complete supporting spans, not just one matching word. The small `evaluateRanking` helper expects evidence IDs that have already been mapped in this way; the fixture demonstrates arithmetic only, not retrieval quality.

| Query | Gold evidence | Failure being tested |
| --- | --- | --- |
| What is the return window for domestic orders? | Domestic clause with deadline | Region ambiguity |
| Who pays return shipping for defective products? | Shipping clause plus exception | Missing exception |
| Can international buyers recover customs duties? | International clause | Wrong section |
| What are steps 3 and 4 of device setup? | Two adjacent procedure steps | Boundary loss |
| What is the price of an unsupported product? | No supporting evidence | Unsupported answer |

Measure recall@k (fraction of gold evidence recovered), hit@k (at least one relevant item), mean reciprocal rank at k (first relevant position), and complete-evidence coverage. Then separately evaluate factual answer accuracy, citation correctness, abstention on unanswerable queries, index size, ingestion time, prompt tokens and end-to-end latency. Unanswerable questions are excluded from the ranking helper and belong in a separate abstention evaluation.

For an honest comparison, fill a table with observed values from your own dataset:

| Configuration | Recall@5 | Complete evidence | Answer accuracy | Context tokens p50 | Latency p95 |
| --- | --- | --- | --- | --- | --- |
| Fixed windows | TBD | TBD | TBD | TBD | TBD |
| Section-aware | TBD | TBD | TBD | TBD | TBD |
| Semantic | TBD | TBD | TBD | TBD | TBD |
| Parent–child | TBD | TBD | TBD | TBD | TBD |

Do not treat the reference tests as evidence that one strategy improves real retrieval. In particular, evaluate queries that paraphrase facts, contain product codes, depend on numeric conditions, or reference outdated policies. A higher recall score can coexist with worse answers if retrieved context contains contradictions.

## 7. Production implementation checklist

- Use the embedding model's actual tokenizer and reserve input capacity for headings, metadata and any provider-specific overhead. Limit maximum source size and per-section work; the simple repeated counting loop is not optimized for very large documents.
- Keep source versions and chunking configuration versions in index metadata. Change the index namespace when embedding models or incompatible splitters change; never compare incompatible vector spaces.
- Preserve original page or DOM anchor references alongside section offsets. When text is normalized, retain a mapping back to the source for citations.
- Route structured rows, code symbols, and image-heavy documents through their own parsers rather than forcing them through a prose splitter.
- Enforce tenant and document permissions before retrieval and parent expansion. Treat document contents as untrusted data.
- Use a deterministic fallback for oversized text, such as tokenizer-based bounded spans, with a visible ingestion warning; avoid silently dropping evidence.
- Re-index changed documents atomically. See [automatic website synchronization](./website-data-auto-sync.md) for versioned replacement patterns.

For upstream content design, the [Knogents knowledge base creation guide](https://knogents.com/articles/how-to-create-a-knowledge-base) discusses how to write sections that remain understandable independently. Good source structure often removes the need for more complex downstream splitting.

## 8. Frequently asked questions

**What is the best chunk size for RAG?** Start with a few candidate sizes appropriate to your content and measure them on representative questions. The best setting is the one that preserves complete evidence while meeting quality, cost and latency requirements.

**Is semantic chunking always more accurate?** No. It can help when headings are unavailable, but its boundary scores can be noisy and domain-dependent. Compare it with a structure-aware baseline.

**Should every chunk have overlap?** No. Independent FAQs and structured rows generally need contextual labels more than overlap. Continuous prose can benefit from a small overlap, but measure redundant storage and prompt tokens.

**Does smaller chunking reduce hallucinations?** It can improve retrieval specificity but may remove qualifications. Grounding, source checks and explicit abstention remain necessary; see [RAG hallucination prevention](./rag-hallucination-prevention.md).

## Conclusion

Chunk for the evidence your users need, not just the character count your splitter happens to support. Use structure first, bounded context second, and measured evaluation throughout. If you prefer a managed ingestion and retrieval workflow over maintaining these components yourself, explore the [Knogents RAG chatbot platform](https://knogents.com/rag-chatbot).

Related guides: [Website RAG ingestion](./website-rag-chatbot.md) · [Multi-tenant RAG architecture](./multi-tenant-rag-architecture.md).
