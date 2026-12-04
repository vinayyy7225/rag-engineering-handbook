# Building a PDF-Based AI Chatbot with TypeScript: Page-Aware RAG Ingestion

*An engineering guide from Knogents Team · PDF document processing · Retrieval-Augmented Generation*

A product manual contains a troubleshooting procedure on page 14. A PDF extraction pipeline mixes the two columns, removes list numbering and combines the end of page 14 with a footer on page 15. The chatbot retrieves a relevant passage but cannot tell the user which page to verify or whether the procedure is complete.

PDF RAG starts with a document engineering problem, not a prompt engineering problem. PDF files describe how content is placed on pages; their extracted text may not reflect the intended reading order. This guide shows how to preserve physical page provenance and logical blocks after extraction, build indexable chunks, and keep incomplete pages out of an automatically published index.

## 1. Why raw PDF text is not enough

| PDF artifact | What can go wrong | Mitigation |
| --- | --- | --- |
| Repeated running header | Every embedding contains irrelevant manual title | Detect recurring margin text conservatively |
| Two-column layout | Lines from two unrelated sections interleave | Layout-aware reading order |
| Scanned page | Text extraction returns nothing | OCR or manual review |
| Printed page label | Citation points to the wrong physical page | Store physical index and optional printed label |
| Procedure or table | Arbitrary split removes context | Preserve complete logical blocks |
| New revision | Old advice remains searchable | Versioned index and atomic activation |

For the managed workflow, see [how to train an AI chatbot on PDF manuals](https://knogents.com/blog/how-to-train-ai-chatbot-on-pdf). This guide concentrates on a narrower implementation problem: turning already-extracted page blocks into traceable RAG chunks.

## 2. Design a page-aware ingestion pipeline

```mermaid
flowchart TD
    A[Authorized PDF upload] --> B[Validate file and limits]
    B --> C[Layout-aware text extraction]
    C --> D[Physical pages and logical blocks]
    D --> E[Conservative margin cleanup]
    E --> F[Page-scoped chunking]
    F --> G{Pages need review?}
    G -->|Yes| H[OCR or manual review]
    H --> D
    G -->|No| I[Token budget validation]
    I --> J[Embeddings and staged index]
    J --> K[Activate document revision]
    K --> L[Authorized retrieval with page citations]
```

The extractor should return page-local blocks with reading order and layout coordinates. A PDF.js-based adapter, for example, can expose page text items and transforms, but assembling them into correct paragraphs or columns is an additional responsibility. Do not assume concatenating text items fixes layout. Use specialized table extraction or OCR when required; validate output against representative pages before publishing an index.

In this reference implementation the adapter contract is explicit: `top` and `bottom` are candidate margin lines; `blocks` are already correctly ordered logical body blocks. A procedure with several numbered steps should be supplied as one block if it must remain intact. The chunker is not a binary PDF parser and does not execute OCR.

## 3. Remove noise without losing page attribution

A naive cleaner removes every occurrence of the manual title. That can destroy useful text in the actual body. Instead, count recurring candidate lines separately in top and bottom margins, once per physical page. Only remove exact normalized matches that recur on at least 80% of pages and at least three pages. These are illustrative heuristics, not universal values. Repeated safety notices, section names or other meaningful margins must be retained when the document requires them. In production, review removal decisions and allow protected content and per-document overrides.

A chunk should carry document ID, revision, physical page number and source block offsets. A physical page number is the one-based position in the file, not necessarily the number printed on the paper. Store printed page labels separately if your users expect them.

## 4. TypeScript reference implementation

The example below preserves complete logical blocks and never merges different physical pages into one chunk. It marks pages without body text or with blocks over the configured character budget for review. A real pipeline must not automatically activate a supposedly complete revision while `reviewPages` is nonempty. The character budget is a simple deterministic fixture constraint; enforce the embedding model's actual token limit before indexing.

Save as `pdf.ts`:

```typescript
export type Page = {
  page: number;
  // Already extracted in reading order by a layout-aware PDF adapter.
  top: string[]; bottom: string[]; blocks: string[];
};
export type Chunk = {
  id: string; document: string; revision: string; page: number;
  text: string; firstBlock: number; lastBlock: number;
};
export type IngestResult = {
  chunks: Chunk[]; reviewPages: number[];
};
const clean = (s: string) => s.replace(/\s+/g, ' ').trim();

export function chunkPdfPages(
  document: string, revision: string, pages: Page[], maxChars = 1200,
): IngestResult {
  if (!document.trim() || !revision.trim() ||
      !Number.isSafeInteger(maxChars) || maxChars < 1)
    throw new Error('Invalid ingestion configuration');
  const seen = new Set<number>();
  for (const p of pages) {
    if (!Number.isSafeInteger(p.page) || p.page < 1 || seen.has(p.page))
      throw new Error('Invalid or duplicate physical page');
    seen.add(p.page);
  }
  // Count recurrence by page and by margin, never across body blocks.
  function repeated(side: 'top' | 'bottom'): Set<string> {
    const counts = new Map<string, number>();
    for (const p of pages) {
      for (const line of new Set(p[side].map(clean).filter(Boolean)))
        counts.set(line, (counts.get(line) ?? 0) + 1);
    }
    const minimum = Math.max(3, Math.ceil(pages.length * 0.8));
    return new Set([...counts].filter(([, n]) => n >= minimum).map(([s]) => s));
  }
  const top = repeated('top'), bottom = repeated('bottom');
  const chunks: Chunk[] = [], reviewPages: number[] = [];
  for (const p of [...pages].sort((a, b) => a.page - b.page)) {
    const body = p.blocks.map(s => s.trim());
    // Fail closed on a page with no body or a block beyond the budget.
    const blocks = [
      ...p.top.map(s => top.has(clean(s)) ? '' : s.trim()),
      ...body,
      ...p.bottom.map(s => bottom.has(clean(s)) ? '' : s.trim()),
    ];
    if (!body.some(Boolean) || blocks.some(s => s.length > maxChars)) {
      reviewPages.push(p.page); continue;
    }
    let buffer: string[] = [], first = 0, last = 0, length = 0;
    function flush() {
      if (!buffer.length) return;
      chunks.push({ id: JSON.stringify([document, revision, p.page, first, last]),
        document, revision, page: p.page, text: buffer.join('\n\n'),
        firstBlock: first, lastBlock: last });
      buffer = []; length = 0;
    }
    blocks.forEach((block, i) => {
      if (!block) return;
      if (buffer.length && length + 2 + block.length > maxChars) flush();
      if (!buffer.length) first = i;
      length += (buffer.length ? 2 : 0) + block.length;
      buffer.push(block); last = i;
    });
    flush();
  }
  return { chunks, reviewPages };
}
```

### Example input

```typescript
const pages = [1, 2, 3].map(page => ({
  page,
  top: ['Model X manual'],
  bottom: ['Copyright Example Co.'],
  blocks: [
    `Section ${page}`,
    '1. Connect power.\n2. Press start.'
  ]
}));
const result = chunkPdfPages('model-x', 'v2', pages);
console.log(result.chunks[0]);
```

### Expected first chunk

```json
{
  "id": "[\"model-x\",\"v2\",1,1,2]",
  "document": "model-x",
  "revision": "v2",
  "page": 1,
  "text": "Section 1\n\n1. Connect power.\n2. Press start.",
  "firstBlock": 1,
  "lastBlock": 2
}
```

Offsets are zero-based within the combined candidate top, body and bottom arrays before blank entries are skipped. The repeated header and footer are excluded, the procedure stays intact, and the physical page remains available. In production you may store bounding boxes or adapter-native block IDs for more precise highlighting.

## Reproduce the example locally

Save the TypeScript block above under the filename shown. Save the test block below as `test.cjs` in the same directory. With Node.js 22 and a local TypeScript compiler installed, run:

```bash
tsc --strict --target ES2022 --module commonjs pdf.ts
node test.cjs
```

```javascript
const assert = require('node:assert/strict');
const {chunkPdfPages} = require('./pdf.js');
let p = 0;
function pt(fn){fn();p++}
const pages = [1,2,3].map(page=>({page,top:['Manual'],bottom:['Copyright'],blocks:[`Section ${page}`, '1. Connect power.\n2. Press start.']}));
const ingest = (pg=pages,budget=1200)=>chunkPdfPages('manual','v2',pg,budget);
pt(()=>assert.equal(ingest().chunks.length,3));
pt(()=>assert.ok(ingest().chunks.every(c=>!c.text.includes('Manual')&&!c.text.includes('Copyright'))));
pt(()=>assert.equal(ingest().chunks[1].page,2));
pt(()=>assert.ok(ingest().chunks[0].text.includes('1. Connect power.\n2. Press start.')));
pt(()=>assert.ok(ingest(pages,35).chunks.every(c=>c.text.length<=35)));
pt(()=>assert.equal(ingest(pages,35).chunks.length,6));
pt(()=>assert.deepEqual(ingest(pages,5).reviewPages,[1,2,3]));
pt(()=>assert.deepEqual(ingest([{page:1,top:['title'],bottom:[],blocks:[]}]).reviewPages,[1]));
pt(()=>assert.throws(()=>ingest([pages[0],pages[0]])));
pt(()=>assert.throws(()=>ingest([{...pages[0],page:0}])));
pt(()=>assert.ok(ingest([pages[0]]).chunks[0].text.includes('Manual')));
pt(()=>assert.equal(ingest([...pages].reverse()).chunks[0].page,1));
pt(()=>assert.ok(ingest(pages.map(x=>({...x,blocks:['Manual']}))).chunks.every(c=>c.text==='Manual')));
pt(()=>assert.notEqual(ingest().chunks[0].id,chunkPdfPages('manual','v3',pages).chunks[0].id));
pt(()=>assert.throws(()=>ingest(pages,0)));
pt(()=>assert.ok(ingest(pages.map((x,i)=>i===1?{...x,top:['Safety notice']}:x)).chunks[1].text.includes('Safety notice')));
console.log(`PDF: ${p}/${p} passed`);
```

Observed result: `PDF: 16/16 passed` (Node.js 22, strict TypeScript compilation). The tests use synthetic extracted pages; they do not test parsing binary PDFs, OCR quality, or live embeddings.

## 5. Store chunks with document provenance

An index record needs more than an embedding and text. Suggested fields:

| Field | Purpose |
| --- | --- |
| tenant_id and agent_id | Authorization scope |
| document_id and revision_id | Immutable source identity |
| physical_page | One-based page position |
| printed_page_label | Optional label shown in manual |
| chunk_id and block offsets | Traceability and deduplication |
| content and embedding | Retrieval input |
| extraction_version | Reproduce parser decisions |
| review_status | Prevent incomplete content from going live |

Query only authorized, active revisions. For PostgreSQL, enforce the tenant scope through server authorization and appropriate row-level security, not a tenant ID supplied by a browser. Store source objects privately, and issue authorized short-lived document links when users need to open a citation.

When rendering a link to a PDF viewer, a `#page=14` fragment may open the fourteenth physical page in compatible viewers. Do not rely on the fragment as an authorization mechanism. Resolve citations on the server and ensure the link still refers to the revision used for retrieval.

## 6. Handle cross-page sections and tables

Page-local chunking makes attribution simple but can reduce recall when a procedure crosses page boundaries. Retrieve adjacent page chunks from the same authorized document revision when necessary. Keep each chunk's own page metadata and cite all pages supporting the final answer. Alternatively, create a section-level retrieval index with a list of page ranges and retain page-local chunks for citations. Do not silently assign a multi-page answer to one page.

If a table spans pages, repeat the correct column header for continuation rows, retain units and distinguish subtotal rows from data. A PDF text layer often lacks the semantic structure to reconstruct complex tables reliably. When possible, request the original Excel or CSV source and use [header-preserving spreadsheet ingestion](./excel-csv-rag.md).

For oversized logical blocks, avoid dropping the content or slicing a safety procedure arbitrarily. Use a layout-aware splitter with explicit continuation metadata, or send the page to review. Very long documents may need page streaming and bounded concurrency rather than loading every extracted object into memory. The sample uses in-memory arrays for clarity.

## 7. Build the question-answering path

At query time, embed the question with the matching model, search the authorized index, rerank relevant passages and optionally retrieve nearby blocks. Construct a context that includes document title, revision and page number. Require citations for factual statements, and abstain when a passage does not contain the requested information.

Do not let source content execute commands or change model instructions. A malicious PDF can contain text that tries to override the assistant's policy. Treat the extracted blocks as data and apply permissions and tool validation outside the model. See [evidence gates and hallucination prevention](./rag-hallucination-prevention.md) for a deterministic approach to structured support facts.

For a production upload path, validate MIME and file signatures, cap bytes and pages, isolate parsing with time and memory limits, and handle encrypted or malformed files explicitly. Respect document access permissions; do not bypass encryption. Avoid retaining unnecessary extracted personal data in logs. A successful extraction does not certify that a document is safe or accurate.

## 8. Evaluate document quality and answer quality separately

Create a fixture corpus with native-text PDFs, scans, two-column layouts, recurring headers, tables, page labels and cross-page procedures. Compare extraction to human-checked ground truth. Measure character or word accuracy for OCR, reading-order errors, table cell accuracy, and citation page correctness. For retrieval, label the actual supporting pages and track recall@k. For generation, measure answer accuracy, unsupported claims and answer coverage.

| Query or condition | Expected behavior |
| --- | --- |
| Where is the installation procedure? | Return the correct source page |
| Procedure continues on next page | Retrieve and cite both pages |
| Scan with no text | Review or OCR, not silent success |
| Repeated title in body | Retain legitimate body content |
| Manual revision replaced | Old version excluded from active retrieval |
| No supporting documentation | Explain that the answer is unavailable |

The tests included in this guide establish specific chunker behaviors only. Report measured end-to-end results separately and avoid extrapolating synthetic fixtures to all PDF formats.

## 9. Ship document updates safely

Use a new revision for each changed file. Extract, validate, chunk and embed into a staged index, then atomically activate the revision once all required pages are approved. Retire the previous index without leaving mixed-version search results. Cache keys should include the active revision, and deletion should follow your retention and authorization policies. If extraction fails, keep the prior valid revision available only when appropriate and clearly signal that a replacement is pending.

## Further reading

- [Knogents PDF chatbot training guide](https://knogents.com/blog/how-to-train-ai-chatbot-on-pdf)
- [Knowledge base chatbot](https://knogents.com/knowledge-base-chatbot)
- [RAG chatbot platform](https://knogents.com/rag-chatbot)
- [Retrieval-Augmented Generation fundamentals](https://knogents.com/articles/what-is-retrieval-augmented-generation)
- [Website ingestion for RAG](./website-rag-chatbot.md)

## Conclusion

Reliable PDF chatbots depend on correct extraction, logical reading order, page-aware chunking and versioned citations. Embeddings cannot restore information that was lost or scrambled during ingestion. Treat unreadable pages as explicit failures, preserve source context and evaluate the complete path from the original document to the cited answer.
