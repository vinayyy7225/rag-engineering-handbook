# How to Handle Duplicate Documents and Content in RAG Pipelines with TypeScript

*By Knogents Team · Guide 14 of the RAG Engineering Handbook*

A knowledge base may contain the same return policy in a PDF, a website article and an uploaded Word document. It may also contain five copies of an old policy and one revised version. If each copy is independently embedded and retrieved, the five old passages can crowd a limited context window and make outdated information look well supported.

Deduplication is not just a storage optimization. It is a way to improve evidence diversity, avoid unnecessary embedding requests and retain a clear history of where information came from. Done incorrectly, it can silently remove citations, merge documents with different permissions or discard a critical policy exception.

This guide implements a content-addressed reference registry with scoped SHA-256 fingerprints, reference counting, revision checks and non-destructive near-duplicate detection. The TypeScript example is independently written for public education; it does not expose private Knogents code.

## 1. Identify the duplicate before removing anything

| Duplicate type | Example | Recommended action |
| --- | --- | --- |
| Exact upload | Same PDF uploaded twice | Reuse content processing where authorized; retain upload identities |
| Extracted text duplicate | PDF and HTML have identical extracted text | Reuse compatible embedding artifacts; retain source-specific citation maps |
| Near duplicate | Two policy pages differ in a sentence | Flag for review; retain both until authority is resolved |
| Repeated chunk | Shared boilerplate or intentional overlap | Suppress redundant retrieval evidence where safe |
| Duplicate URL | Tracking variants of one website page | Apply source-specific canonicalization policy |
| Historical revision | Refund period changed from 30 to 14 days | Version the source; deactivate obsolete evidence atomically |

These categories have different semantics. A raw file checksum identifies byte equality, not meaning. Extracted-text equality does not establish that two original files have identical page layouts, access rules or dates. A similarity score does not establish that two policies are interchangeable.

For background on knowledge-base organization, see [Knogents' knowledge base creation guide](https://knogents.com/articles/how-to-create-a-knowledge-base). This article focuses on content identity and evidence duplication, not how to crawl websites or choose chunk boundaries.

## 2. Separate source identity, content identity and embedding identity

A robust ingestion system stores three independent identities:

- **Source identity:** the tenant, authorized collection, stable source ID, version, original URL or filename, and citation metadata.
- **Content identity:** a fingerprint of the extracted text under an explicit normalization policy, scoped to an authorization boundary.
- **Embedding identity:** content identity plus the parser, chunker, normalization, embedding model revision, and other input-affecting configuration.

If two URLs contain identical text, they may share content artifacts without becoming the same source. Deleting one URL must not invalidate the other. If a model changes, its embeddings cannot be silently reused just because the source text is unchanged. If titles or section paths are prepended to embedding input, those values must be included in the fingerprint as well.

```mermaid
flowchart TD
    A[Authorized source and version] --> B[Extract exact embedding input]
    B --> C[Hash content and pipeline signature]
    C --> D{Artifact exists within scope?}
    D -->|Yes| E[Reuse compatible artifact]
    D -->|No| F[Stage new artifact and embeddings]
    F --> G[Publish verified source reference]
    E --> G
    G --> H[Retrieve active authorized references]
    H --> I[Suppress redundant evidence and cite source]
    J[Delete or update source] --> K[Remove reference transactionally]
    K --> L[Collect only unreferenced artifacts]
```

Guide 09, [automatic website data synchronization](./website-data-auto-sync.md), covers deciding when to refresh a page and safely publishing a new index. Deduplication answers a different question: when multiple sources or versions are allowed to reuse an artifact, and when that artifact can be reclaimed.

## 3. Choose conservative normalization rules

Hash the original bytes if you need to detect exact file reuploads. Hash the exact text intended for embedding if you need to reuse embedding work after extraction. For example, a PDF and a web page might produce the same normalized paragraph, while preserving entirely different source offsets for citations.

The reference implementation hashes exact UTF-8 text. It deliberately does not lowercase, remove digits, collapse whitespace, strip punctuation or replace units. A return period of `30 days` must never be treated as identical to `14 days`. Whitespace can encode structure in Markdown tables, source code or CSV. If a pipeline normalizes line endings or Unicode, do that upstream with a versioned transformation and retain the original content and source-offset map.

Do not use a content hash as an access token. Hash values are deterministic and can be guessed from known content. The example isolates artifacts by a tenant and collection; all sources within that collection must have equivalent access permissions. For per-document ACLs, either use a finer-grained permission partition or require an authorized active source join before exposing shared content. See [Guide 12: multi-tenant RAG](./multi-tenant-rag-architecture.md).

## 4. Runnable TypeScript: scoped content registry

This implementation demonstrates an in-memory registry, not a complete vector database. Its artifact represents exact embedding input and a pipeline revision; a production system would attach a verified, completed embedding artifact to that identity. An upsert hashes input before changing state and rechecks the source revision after hashing to reject stale updates. Source deletion creates a revision tombstone, preventing a delayed create from reviving an old record. Source aliases retain independent citation strings.

Save the following as `dedup.ts`. Run with Node.js 22 and TypeScript 5.x (the example uses built-in Web Crypto):

```bash
npx tsc dedup.ts --strict --target ES2022 --module commonjs --lib ES2022,DOM --outDir dist
node dist/dedup.js
```

```typescript
type Scope = Readonly<{ tenant: string; collection: string }>;
type Input = Readonly<{
  scope: Scope; sourceId: string; citation: string;
  text: string; pipeline: string;
}>;
type Source = Readonly<{
  revision: number; artifactKey: string | null; citation: string;
}>;
type Artifact = { text: string; references: Set<string> };

async function sha256(text: string): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return [...new Uint8Array(digest)].map(x => x.toString(16).padStart(2, "0")).join("");
}

function scopeKey(scope: Scope): string {
  if (!scope.tenant.trim() || !scope.collection.trim()) throw new Error("Invalid scope");
  return JSON.stringify([scope.tenant, scope.collection]);
}
function sourceKey(scope: Scope, id: string): string {
  if (!id.trim()) throw new Error("Invalid source ID");
  return JSON.stringify([scopeKey(scope), id]);
}

class Registry {
  private sources = new Map<string, Source>();
  private artifacts = new Map<string, Artifact>();

  getRevision(scope: Scope, id: string): number {
    return this.sources.get(sourceKey(scope, id))?.revision ?? 0;
  }

  async upsert(input: Input, expectedRevision: number) {
    // Snapshot primitive inputs before awaiting hashing.
    const sk = scopeKey(input.scope);
    const id = sourceKey(input.scope, input.sourceId);
    const { text, pipeline, citation } = input;
    if (!text.trim() || !pipeline.trim() || !citation.trim() ||
        !Number.isSafeInteger(expectedRevision) || expectedRevision < 0) {
      throw new Error("Invalid input");
    }
    // Reject ill-formed UTF-16 that TextEncoder would replace silently.
    if (new TextDecoder("utf-8", { ignoreBOM: true }).decode(new TextEncoder().encode(text)) !== text) {
      throw new Error("Invalid Unicode input");
    }
    const digest = await sha256(text);
    const key = JSON.stringify([sk, pipeline, digest]);
    // No awaits between the compare and the in-memory commit.
    const old = this.sources.get(id);
    const current = old?.revision ?? 0;
    if (current !== expectedRevision) throw new Error("Stale revision");
    const existing = this.artifacts.get(key);
    if (existing && existing.text !== text) throw new Error("Fingerprint collision");
    if (old?.artifactKey === key && old.citation === citation) {
      return { revision: current, reused: true, changed: false };
    }
    if (current === Number.MAX_SAFE_INTEGER) throw new Error("Revision exhausted");
    const artifact = existing ?? { text, references: new Set<string>() };
    this.artifacts.set(key, artifact);
    artifact.references.add(id);
    this.sources.set(id, { revision: current + 1, artifactKey: key, citation });
    if (old?.artifactKey && old.artifactKey !== key) this.release(old.artifactKey, id);
    return { revision: current + 1, reused: Boolean(existing), changed: true };
  }

  remove(scope: Scope, sourceId: string, expectedRevision: number): number {
    const id = sourceKey(scope, sourceId);
    const old = this.sources.get(id);
    const current = old?.revision ?? 0;
    if (current !== expectedRevision) throw new Error("Stale revision");
    if (!old?.artifactKey) return current;
    if (current === Number.MAX_SAFE_INTEGER) throw new Error("Revision exhausted");
    this.sources.set(id, { revision: current + 1, artifactKey: null, citation: "" });
    this.release(old.artifactKey, id);
    return current + 1;
  }

  private release(key: string, source: string) {
    const artifact = this.artifacts.get(key);
    if (!artifact || !artifact.references.delete(source)) throw new Error("Broken reference");
    if (!artifact.references.size) this.artifacts.delete(key);
  }

  resolve(scope: Scope, sourceId: string) {
    const source = this.sources.get(sourceKey(scope, sourceId));
    if (!source?.artifactKey) return undefined;
    const artifact = this.artifacts.get(source.artifactKey);
    if (!artifact) throw new Error("Broken artifact");
    return { text: artifact.text, citation: source.citation, revision: source.revision };
  }

  // Internal diagnostic only; do not expose global counts to customers.
  artifactCount(): number { return this.artifacts.size; }
}

// Non-destructive near-duplicate signal; never deletes or merges sources.
function shingles(text: string, size = 3): Set<string> {
  if (!Number.isSafeInteger(size) || size < 1) throw new Error("Invalid shingle size");
  const words = text.normalize("NFC").toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? [];
  if (words.length < size) return new Set();
  const result = new Set<string>();
  for (let i = 0; i <= words.length - size; i++) {
    result.add(JSON.stringify(words.slice(i, i + size)));
  }
  return result;
}
function jaccard(a: Set<string>, b: Set<string>): number | undefined {
  if (!a.size || !b.size) return undefined; // insufficient evidence
  const intersection = [...a].filter(x => b.has(x)).length;
  return intersection / (a.size + b.size - intersection);
}

async function main() {
  const reg = new Registry();
  const scope = { tenant: "shop-a", collection: "support" };
  const base = { scope, sourceId: "web-policy", citation: "https://example.org/returns",
    text: "Unopened items may be returned within 30 days of delivery.", pipeline: "parser1/chunk1/model1" };
  let passed = 0;
  function check(ok: boolean, name: string) {
    if (!ok) throw new Error(`FAIL: ${name}`);
    passed++;
  }
  async function rejects(fn: () => unknown | Promise<unknown>) {
    try { await fn(); return false; } catch { return true; }
  }
  check(await sha256("abc") === "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "known SHA-256 vector");
  const first = await reg.upsert(base, 0);
  check(first.revision === 1 && !first.reused && reg.artifactCount() === 1, "first source");
  const repeat = await reg.upsert(base, 1);
  check(!repeat.changed && repeat.revision === 1, "idempotent replay");
  const alias = { ...base, sourceId: "pdf-policy", citation: "returns.pdf#page=2" };
  check((await reg.upsert(alias, 0)).reused && reg.artifactCount() === 1, "identical artifact reused");
  check(reg.resolve(scope, "pdf-policy")?.citation === alias.citation, "separate citation");
  const other = { ...base, scope: { tenant: "shop-b", collection: "support" } };
  check(!(await reg.upsert(other, 0)).reused && reg.artifactCount() === 2, "cross-tenant reuse forbidden");
  const restricted = { ...base, scope: { ...scope, collection: "staff" } };
  check(!(await reg.upsert(restricted, 0)).reused && reg.artifactCount() === 3, "collection isolation");
  check(!reg.resolve({tenant:"missing",collection:"support"}, base.sourceId), "unknown scope cannot resolve");
  const newer = { ...base, text: base.text.replace("30", "14") };
  check(!(await reg.upsert(newer, 1)).reused && reg.artifactCount() === 4, "numeric change creates artifact");
  check(reg.resolve(scope, alias.sourceId)?.text.includes("30 days") === true, "other source retained");
  check(await rejects(() => reg.upsert(base, 1)), "stale revision rejected");
  check(reg.remove(scope, alias.sourceId, 1) === 2 && reg.artifactCount() === 3, "last reference collected");
  check(!reg.resolve(scope, alias.sourceId), "removed source unavailable");
  check(await rejects(() => reg.upsert(alias, 0)), "tombstone blocks stale create");
  check((await reg.upsert(alias, 2)).revision === 3, "explicit re-create uses new revision");
  const changedPipeline = { ...newer, pipeline: "parser1/chunk1/model2" };
  check(!(await reg.upsert(changedPipeline, 2)).reused, "model change invalidates reuse");
  check(reg.resolve(scope, base.sourceId)?.text.includes("14 days") === true, "latest version resolves");
  const citationChange = await reg.upsert({...changedPipeline,citation:"new-url"}, 3);
  check(citationChange.reused && citationChange.changed && citationChange.revision === 4, "metadata-only update reuses artifact");
  const contenders = await Promise.allSettled([
    reg.upsert({...changedPipeline,text:"Revision A"},4),
    reg.upsert({...changedPipeline,text:"Revision B"},4),
  ]);
  check(contenders.filter(x=>x.status==="fulfilled").length === 1, "one concurrent update succeeds");
  check(reg.getRevision(scope, base.sourceId) === 5, "revision advanced once");
  check(await rejects(() => reg.upsert({...base,text:"   "},5)), "blank input rejected");
  check(await rejects(() => reg.upsert({...base,text:"\ud800"},5)), "unpaired surrogate rejected");
  check(jaccard(shingles(base.text),shingles(base.text)) === 1, "identical shingles");
  const sim = jaccard(shingles(base.text),shingles(newer.text))!;
  check(sim > 0 && sim < 1, "changed policy flagged by non-identical similarity");
  check(jaccard(shingles("hi"),shingles("hi")) === undefined, "short text insufficient");
  const shared = new Registry();
  await shared.upsert(base,0); await shared.upsert(alias,0);
  shared.remove(scope,base.sourceId,1);
  check(shared.artifactCount()===1 && Boolean(shared.resolve(scope,alias.sourceId)), "deleting one alias preserves shared content");
  shared.remove(scope,alias.sourceId,1);
  check(shared.artifactCount()===0, "last alias deletion collects artifact");
  console.log(`${passed} fixture checks passed`);
  console.log(`Near-duplicate Jaccard score: ${sim.toFixed(3)} (review signal only)`);
}
void main();
```

The example has no API calls or paid dependencies. The shared registry demonstrates reuse and reference lifecycle, not actual embedding generation. `reused: true` means an identical in-memory artifact already exists in the authorized scope; production code must only reuse embeddings that are complete and compatible. Concurrent tests cover one JavaScript process only. They are not evidence of distributed transaction safety.

## 5. Near-duplicate detection must not erase facts

A similarity measure can identify potential duplicates even if a document has a new introduction or minor formatting changes. For word shingles, Jaccard similarity is the size of the intersection divided by the size of the union. MinHash and locality-sensitive hashing can help generate candidates at large scale; exact similarity or a review step can validate the candidates afterward.

But consider these two passages:

```text
A: Returns are allowed within 30 days for unopened items.
B: Returns are allowed within 14 days for unopened items.
```

They are linguistically close but operationally different. Near-duplicate clustering must preserve values, dates, conditions, units, negation, region, language and authority. Even two documents with identical text might represent distinct legal obligations if they belong to different merchants or jurisdictions. Use similarity to flag candidates for review, group retrieval results or identify repeated templates; never automatically delete source evidence solely because a score exceeds a threshold.

For repeated chunks caused by sliding windows, retain offsets and merge overlapping spans when they belong to the same active source version. Do not merge spans from different documents solely because their text looks similar. Spreadsheet chunks require special treatment: repeated headers are intentional and must survive context assembly. See [Guide 01: Excel and CSV header preservation](./excel-csv-rag.md) and [Guide 11: chunking strategies](./rag-chunking-strategies.md).

## 6. Persisting content references in PostgreSQL

A production schema should use composite scope keys and a uniqueness constraint over the scope, pipeline signature and digest. Source references must point to artifacts inside the same authorized scope. The following sketch omits RLS policies and full migration details; it is not a standalone deployment schema. Apply the authorization model in Guide 12 to every table and ensure the application cannot bypass it.

```sql
CREATE TABLE content_artifacts (
  tenant_id uuid NOT NULL,
  collection_id uuid NOT NULL,
  artifact_id uuid NOT NULL,
  pipeline_signature text NOT NULL,
  content_sha256 bytea NOT NULL CHECK (octet_length(content_sha256) = 32),
  status text NOT NULL CHECK (status IN ('pending', 'ready', 'failed')),
  PRIMARY KEY (tenant_id, collection_id, artifact_id),
  UNIQUE (tenant_id, collection_id, pipeline_signature, content_sha256)
);

CREATE TABLE source_heads (
  tenant_id uuid NOT NULL,
  collection_id uuid NOT NULL,
  source_id uuid NOT NULL,
  revision bigint NOT NULL CHECK (revision > 0),
  artifact_id uuid,
  citation text NOT NULL,
  PRIMARY KEY (tenant_id, collection_id, source_id),
  FOREIGN KEY (tenant_id, collection_id, artifact_id)
    REFERENCES content_artifacts (tenant_id, collection_id, artifact_id)
);
```

Here, a nullable artifact pointer represents a deleted source head. The database must additionally store text/chunks, embeddings, original-source metadata, version history and job state as appropriate. A nullable foreign key alone does not ensure that an artifact is ready; enforce readiness inside the publication transaction. A typical production workflow:

1. Insert or claim a scoped artifact using a unique constraint and an idempotent job key.
2. Extract, chunk and embed into staging storage. Use leases or fencing tokens to prevent stale workers from publishing incomplete results.
3. Mark the artifact ready only after every required chunk and vector is available.
4. In a short transaction, lock the ready artifact row, compare-and-swap the source head revision and publish source-specific citation mappings. For initial creates, use a unique source key and handle concurrent inserts explicitly.
5. Leave old artifacts available until no active reference, retained revision, in-flight job or reader lease requires them. Run garbage collection with the same locking protocol and let the foreign key reject unsafe deletion.

If embedding fails, do not replace a previously usable source with an empty index. If the source was explicitly revoked or deleted, immediately block retrieval through the source head even while physical cleanup is pending. Database foreign keys prevent dangling references, not unauthorized access. Test transactions, RLS, crash recovery and collection races with real PostgreSQL before deployment. The SQL sketch above was not executed in the reference fixture tests.

## 7. Suppress redundant evidence at retrieval time

Deduplicating storage does not automatically deduplicate the context window. Multiple active references can still point to the same chunk content; repeated overlapping chunks may also have different fingerprints. After retrieving authorized candidates, group exact equivalents by scoped artifact and chunk identity, keep the strongest appropriate passage, and retain a list of authorized citations. Use diversity-aware selection to avoid spending the full token budget on a single source, but preserve all conflicting claims needed for a reliable answer.

A source should be chosen based on explicit authority, revision, locale, product, and applicability, not just the number of duplicates. Five syndicated copies of an outdated policy do not outvote one current authoritative policy. If there is no reliable authority rule, flag the conflict or abstain. See [Guide 13: hybrid RAG search](./hybrid-rag-search.md) for combining candidate rankings and [Guide 05: hallucination prevention](./rag-hallucination-prevention.md) for validating evidence before generation.

## 8. How to measure deduplication quality

Define metrics at the artifact and retrieval levels, with denominators and time windows:

| Metric | Definition |
| --- | --- |
| Exact reuse rate | Eligible upserts that reuse a ready artifact / eligible upserts |
| Artifact reduction | 1 - distinct scoped artifacts / active source references (for one-artifact-per-source designs) |
| Embedding work avoided | Sum of tokens not re-embedded because compatible artifacts were reused |
| Duplicate evidence rate | Redundant evidence entries / retrieved entries, under a stated equivalence rule |
| False merge rate | Distinct required evidence items incorrectly merged / reviewed merge decisions |
| Citation validity | Citations resolving to active, authorized sources / returned citations |

Illustrative example: 100 active references point to 70 distinct compatible artifacts. With one artifact per reference before reuse, artifact count decreases by 30%. That does not mean embedding token costs decrease by exactly 30%: documents differ in length, and refreshes or provider charges may dominate. Report actual measured work instead of projecting a universal savings rate.

Include tests for identical text in separate tenants, near-identical policies with changed numbers, re-uploads after deletion, model changes, citation changes, concurrent writers, failed embedding jobs, and permission revocation. Track orphan artifacts and missing references with an internal reconciliation job. Verify that a deleted source disappears from retrieval immediately, even if other authorized references keep its shared content alive.

## 9. Production checklist

- Maintain independent source, content and embedding identities; include all input-affecting configuration in the pipeline signature.
- Keep exact deduplication within a trusted authorization boundary; never expose existence checks or internal hashes to unauthorized users.
- Use conservative normalization with preserved original citations and offsets.
- Keep near-duplicate decisions non-destructive unless reviewed with explicit authority rules.
- Publish only ready artifacts with revision checks; retain tombstones and coordinate garbage collection.
- Enforce permissions and active versions before retrieving or grouping evidence, and audit cache invalidation on revocation.
- Validate storage savings, retrieval diversity and false merges on labeled production-like workloads.

For related ingestion design, read [Knogents' guide to training AI chatbots on website data](https://knogents.com/blog/how-to-train-ai-chatbot-on-website-data). Teams evaluating a managed approach can explore the [Knogents RAG chatbot platform](https://knogents.com/rag-chatbot). The reference architecture in this article is educational and does not assert the platform uses this exact deduplication scheme.

**Takeaway:** deduplicate compatible computation and repeated evidence, not the identities, permissions and provenance of the documents that support an answer.
