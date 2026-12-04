# Excel and CSV RAG: Preserve Table Headers When Chunking Spreadsheets

A spreadsheet row is not a standalone sentence. Its values only make sense in the context of the column names, the table, and the worksheet it belongs to. A retrieval-augmented generation (RAG) pipeline that discards that structure can retrieve the right numbers and still produce an incorrect answer.

This guide demonstrates a small TypeScript reference implementation that preserves spreadsheet context during ingestion. It is an independent example from Knogents Team, not a copy of the production parser.

## Reproduce the problem

Consider a fictional pricing workbook:

| Plan | Monthly price (USD) | Message credits | Custom domains |
| --- | ---: | ---: | ---: |
| Starter | 19 | 2000 | 3 |
| Standard | 59 | 10000 | 10 |
| Business | 199 | 50000 | 25 |

A character-based splitter might retrieve only this fragment:

```text
| Standard | 59 | 10000 | 10 |
```

For the question “How many custom domains does Standard include?”, the correct value is present, but its meaning is missing. Increasing the embedding dimension will not restore a missing header.

## Preserve the table structure

```text
Excel / CSV parser
       |
       v
Normalize cells and detect table headers
       |
       v
Group complete rows by worksheet
       |
       v
Repeat headers + retain source row numbers
       |
       v
Embed chunks and index metadata
       |
       v
Retrieve relevant evidence -> Generate grounded answer
```

Use a proper CSV parser (including quoted delimiters and multiline fields) or workbook reader before chunking. The example below accepts already parsed cells and original worksheet row numbers. It assumes one flat header row per table.

## TypeScript implementation

```ts
type SourceRow = { rowNumber: number; cells: unknown[] };
type Chunk = {
  content: string;
  metadata: { sheet: string; rows: number[]; oversized: boolean };
};

function cellText(value: unknown): string {
  return String(value ?? "")
    .replace(/\\/g, "\\\\")
    .replace(/\|/g, "\\|")
    .replace(/\r\n|\r|\n/g, " ")
    .trim();
}

export function chunkSpreadsheet(
  sheet: string,
  headers: string[],
  rows: SourceRow[],
  maxRows = 25,
  maxChars = 6000,
): Chunk[] {
  if (!Number.isSafeInteger(maxRows) || maxRows < 1 ||
      !Number.isSafeInteger(maxChars) || maxChars < 1) {
    throw new Error("Invalid chunk limits");
  }
  if (!headers.length) throw new Error("Missing headers");

  const labels = headers.map((h, i) => cellText(h) || `Column ${i + 1}`);
  const tableLine = (cells: string[]) => `| ${cells.join(" | ")} |`;
  const prefix = [
    `### Sheet: ${cellText(sheet)}`,
    "",
    tableLine(labels),
    tableLine(labels.map(() => "---")),
  ].join("\n");

  const chunks: Chunk[] = [];
  let lines: string[] = [];
  let sourceRows: number[] = [];
  let length = prefix.length;

  function flush() {
    if (!lines.length) return;
    const content = [prefix, ...lines].join("\n");
    chunks.push({
      content,
      metadata: { sheet, rows: sourceRows, oversized: content.length > maxChars },
    });
    lines = [];
    sourceRows = [];
    length = prefix.length;
  }

  for (const row of rows) {
    if (row.cells.length > labels.length) {
      throw new Error(`Unexpected column count on row ${row.rowNumber}`);
    }
    const line = tableLine(labels.map((_, i) => cellText(row.cells[i])));
    if (lines.length && (lines.length >= maxRows || length + line.length + 1 > maxChars)) {
      flush();
    }
    lines.push(line);
    sourceRows.push(row.rowNumber);
    length += line.length + 1;
  }
  flush();
  return chunks;
}
```

The character budget is a heuristic, not a model token limit. An oversized row is preserved and flagged rather than silently truncated; handle it before embedding with a token-aware fallback or a structured record store.

## Test the chunker

```ts
const chunks = chunkSpreadsheet(
  "Pricing",
  ["Plan", "Monthly price (USD)", "Message credits", "Custom domains"],
  [
    { rowNumber: 2, cells: ["Starter", 19, 2000, 3] },
    { rowNumber: 3, cells: ["Standard", 59, 10000, 10] },
    { rowNumber: 5, cells: ["Business", 199, 50000, 25] },
  ],
  1,
);
console.log(chunks[1].content);
```

Expected output:

```markdown
### Sheet: Pricing

| Plan | Monthly price (USD) | Message credits | Custom domains |
| --- | --- | --- | --- |
| Standard | 59 | 10000 | 10 |
```

The metadata contains `sheet: "Pricing"` and `rows: [3]`. Original row numbers survive even when the parser skips blank rows.

## What to handle in production

| Edge case | Recommended handling |
| --- | --- |
| Formula cells | Extract cached calculated values; flag missing or stale results. |
| Blank cells | Keep their column positions; never filter them out individually. |
| Pipes and multiline values | Escape table delimiters and normalize line breaks. |
| Merged or multi-row headers | Flatten header hierarchy into meaningful labels. |
| Duplicate column labels | Disambiguate labels before embedding. |
| Multiple tables on one sheet | Detect table boundaries; attach a table identifier. |
| Exact SKUs and product IDs | Combine lexical or exact-match retrieval with vector search. |
| Sensitive documents | Enforce document access permissions before retrieval. |

For a workbook-specific walkthrough, see [how to train an AI chatbot on Excel and CSV files](https://knogents.com/blog/how-to-train-ai-chatbot-on-excel-csv), including spreadsheet preparation and ingestion limitations.

## Evaluate retrieval and answer quality separately

Use the same model, dataset, retrieval depth and prompts to compare character-based chunking with header-preserving chunking.

| Question | Expected answer |
| --- | --- |
| How many custom domains does Standard include? | 10 |
| What is the Starter monthly price? | USD 19 |
| Which plan offers 50,000 message credits? | Business |
| Does Standard include telephone support? | Not specified in the source |

Measure evidence Recall@K, exact numeric answer accuracy, source attribution accuracy, unsupported-answer rate, and retrieval latency. These are proposed evaluation cases, not reported benchmark results.

## When vector retrieval is not enough

Header preservation improves interpretability, but semantic retrieval is not a substitute for a database query engine. Questions such as “What is the total revenue for all orders this month?” may require SQL, filtering, or deterministic aggregation over the complete dataset. A top-k vector search can omit rows needed for a correct total.

For a broader architecture comparison, read [RAG grounding vs. fine-tuning and CAG](https://knogents.com/articles/rag-grounding-benefits).

## Conclusion

Preserve table structure before optimizing embeddings. Repeat headers, retain row identifiers, normalize values, enforce token budgets, and verify answers against source evidence. This addresses one important cause of spreadsheet RAG errors without promising to eliminate hallucinations.

This guide is maintained by [Knogents](https://knogents.com/rag-chatbot), a managed RAG chatbot platform. The example is intended for educational use and does not expose proprietary application code or customer data.
