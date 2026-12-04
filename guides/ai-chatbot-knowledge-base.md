# Building an AI Chatbot Knowledge Base Architecture: Sources, Versions and Access Control

*By Knogents Team · Guide 15 of the RAG Engineering Handbook*

An AI chatbot knowledge base is not just a folder of files or a vector index. It is a system for deciding which facts the assistant may use, who can access them, when they become effective, and how their origin can be verified. A retrieval system can return an extremely relevant paragraph and still answer incorrectly if that paragraph belongs to an expired policy or an internal document that a customer should never see.

This guide designs the control plane of a knowledge-grounded chatbot: source registration, staged revisions, publication, access control, and feedback. It includes a runnable TypeScript reference for the lifecycle rules. It is not a copy of Knogents' private implementation.

## 1. Define the knowledge base before selecting a vector database

Start with an inventory of the questions the chatbot is expected to answer. Assign each knowledge collection an owner and decide which documents are authoritative for that collection.

| Collection | Typical sources | Authority and access rule |
| --- | --- | --- |
| Public support | FAQ pages, manuals, troubleshooting articles | Published customer-facing content |
| Product knowledge | Catalogs, structured specifications, compatibility sheets | Product owner-approved version; market and locale restrictions |
| Internal operations | SOPs, escalation guides, staff playbooks | Authorized staff only |
| Commercial policies | Refund rules, warranty terms, service agreements | Approved policy for the applicable date and jurisdiction |
| Live operational data | Order status, stock, account balances | Authenticated tools; do not treat a static index as live truth |

A pricing spreadsheet and a shipping policy may answer the same question together. Keep their provenance and applicability separate. Never use relevance scores as a replacement for access checks or effective dates.

If you are organizing the documents themselves, see the [Knogents knowledge base creation guide](https://knogents.com/articles/how-to-create-a-knowledge-base). This article instead focuses on the application architecture that turns those documents into governed evidence.

## 2. Separate the control plane from the retrieval data plane

```mermaid
flowchart TD
    A[Authorized document owner] --> B[Source registry and metadata]
    B --> C[Staged revision]
    C --> D[Parse and validate]
    D --> E[Chunk and embed]
    E --> F[Check artifacts and approve]
    F --> G[Atomic active revision pointer]
    G --> H[Authorized retrieval]
    Q[Authenticated question] --> I[Resolve tenant bot and principal]
    I --> H
    H --> J[Rank and assemble cited evidence]
    J --> K[Answer or abstain]
    K --> L[Redacted feedback and review queue]
    L --> A
```

The control plane maintains ownership, access policies, version state, approval records and indexing jobs. The data plane parses content, creates searchable representations and retrieves evidence. An answer request should not have the ability to publish new knowledge, change permissions or promote an unreviewed customer message to an authoritative source.

Use durable, stable identifiers instead of filenames as keys. An uploaded `policy.pdf` and a crawled `/returns` page may have the same title but different identities and histories. Guide 14 explains [content and embedding identity](./rag-document-deduplication.md) in more detail.

## 3. Minimum data model for an auditable knowledge base

| Entity | Key fields | Purpose |
| --- | --- | --- |
| Source | tenant, bot/collection, source ID, type, owner, status, ACL, epoch | Authority, scope and lifecycle |
| Revision | source ID, revision ID, base epoch, parser and embedding signatures, status, timestamp | Immutable version and publication concurrency |
| Chunk | revision ID, chunk ID, text, citation locator, vector, token count | Searchable evidence tied to a specific revision |
| Index manifest | revision ID, expected artifact IDs, completed IDs, checksums | Prevent incomplete publication |
| Approval | revision ID, reviewer ID, decision, timestamp | Audit trail for publishing changes |
| Feedback | redacted query, answer trace ID, reason, reviewer state | Identify missing or misleading content |

The active revision pointer is the authoritative publication boundary. Retrieval must join chunks to active, authorized sources. A source that is revoked should disappear from new reads even if its vectors remain physically present for delayed cleanup. Database transactions, row-level security and a least-privileged application role are covered in [Guide 12: multi-tenant RAG architecture](./multi-tenant-rag-architecture.md).

For indexing, use source-specific parsers: [Excel and CSV](./excel-csv-rag.md), [PDF documents](./pdf-rag-chatbot.md), and [website pages](./website-rag-chatbot.md). Preserve their different citation locators, such as worksheet and row, page number, or canonical URL and heading. Store an explicit parser version so that changing extraction behavior triggers an appropriate re-index.

## 4. Implement the publication state machine in TypeScript

The following independent example models a source registry and its atomic publication rules within one JavaScript process. It deliberately does not simulate a vector database or claim that checking a nonempty array proves embeddings are complete. The trusted ingestion worker would construct the staged manifest after checking its actual artifacts. The example validates manifest identity, approval, revision freshness, scope, audience and revocation.

Use Node.js 18+ and TypeScript 5.x. Save this first TypeScript block as `knowledge-base.ts`, then append the second TypeScript block (the fixture suite) to the same file. Compile and run:

```bash
tsc --strict --target ES2022 --module commonjs knowledge-base.ts
node knowledge-base.js
```

```typescript
export {};

type Scope = { tenantId: string; botId: string };
type Audience = "public" | "staff";
type Reader = Scope & { isStaff: boolean };
type Source = Scope & {
  id: string; owner: string; audience: Audience;
  epoch: number; state: "active" | "revoked";
  activeRevision?: string;
};
type Chunk = { id: string; text: string; locator: string };
type Revision = {
  id: string; baseEpoch: number; pipeline: string;
  expectedIds: string[]; chunks: Chunk[];
  approvedBy?: string;
};
type Evidence = Chunk & { sourceId: string; revisionId: string };

const clone = <T>(value: T): T => structuredClone(value);
function nonempty(value: string): boolean { return value.trim().length > 0; }
function scopeKey(scope: Scope, sourceId: string): string {
  if (![scope.tenantId, scope.botId, sourceId].every(nonempty)) {
    throw new Error("Invalid scope or source ID");
  }
  return JSON.stringify([scope.tenantId, scope.botId, sourceId]);
}
function complete(rev: Revision): boolean {
  const expected = new Set(rev.expectedIds);
  const actual = new Set(rev.chunks.map(c => c.id));
  return nonempty(rev.pipeline) && expected.size > 0 &&
    expected.size === rev.expectedIds.length &&
    actual.size === rev.chunks.length && actual.size === expected.size &&
    rev.chunks.every(c => expected.has(c.id) &&
      [c.id, c.text, c.locator].every(nonempty));
}

class KnowledgeBase {
  private sources = new Map<string, Source>();
  private revisions = new Map<string, Map<string, Revision>>();

  // Administrative methods are internal, trusted-service interfaces.
  // The caller must authorize each management action before calling them.
  create(scope: Scope, id: string, owner: string, audience: Audience) {
    const key = scopeKey(scope, id);
    if (this.sources.has(key) || !nonempty(owner)) throw new Error("Invalid create");
    this.sources.set(key, { tenantId: scope.tenantId, botId: scope.botId,
      id, owner, audience, epoch: 0, state: "active" });
    this.revisions.set(key, new Map());
  }

  private get(scope: Scope, id: string): Source {
    const source = this.sources.get(scopeKey(scope, id));
    if (!source) throw new Error("Unknown source");
    return source;
  }

  head(scope: Scope, id: string): Source { return clone(this.get(scope, id)); }

  stage(scope: Scope, id: string, rev: Omit<Revision, "approvedBy">) {
    const source = this.get(scope, id);
    const versions = this.revisions.get(scopeKey(scope, id))!;
    if (source.state !== "active" || rev.baseEpoch !== source.epoch ||
        !nonempty(rev.id) || versions.has(rev.id) || !complete(rev)) {
      throw new Error("Cannot stage revision");
    }
    // Reconstruct known fields; do not accept caller-supplied approval metadata.
    versions.set(rev.id, clone({ id: rev.id, baseEpoch: rev.baseEpoch,
      pipeline: rev.pipeline, expectedIds: rev.expectedIds, chunks: rev.chunks }));
  }

  approve(scope: Scope, id: string, revisionId: string, reviewer: string) {
    const source = this.get(scope, id);
    const rev = this.revisions.get(scopeKey(scope, id))!.get(revisionId);
    if (!rev || source.state !== "active" || rev.baseEpoch !== source.epoch ||
        !nonempty(reviewer) || reviewer === source.owner || !complete(rev)) {
      throw new Error("Cannot approve revision");
    }
    rev.approvedBy = reviewer;
  }

  publish(scope: Scope, id: string, revisionId: string) {
    const source = this.get(scope, id);
    const rev = this.revisions.get(scopeKey(scope, id))!.get(revisionId);
    if (!rev || source.state !== "active" || !rev.approvedBy ||
        rev.baseEpoch !== source.epoch || !complete(rev)) {
      throw new Error("Cannot publish revision");
    }
    source.activeRevision = revisionId;
    source.epoch += 1;
  }

  setAudience(scope: Scope, id: string, audience: Audience) {
    const source = this.get(scope, id);
    if (source.state !== "active") throw new Error("Source revoked");
    if (source.audience === audience) return;
    // Narrow access immediately. Widening access requires a new reviewed
    // revision rather than accidentally exposing previously internal text.
    if (source.audience === "staff" && audience === "public") {
      source.activeRevision = undefined;
    }
    source.audience = audience;
    source.epoch += 1;
  }

  revoke(scope: Scope, id: string) {
    const source = this.get(scope, id);
    if (source.state === "revoked") return;
    source.state = "revoked";
    source.activeRevision = undefined;
    source.epoch += 1;
  }

  // Reader identity and isStaff must be resolved from a verified session,
  // never accepted from a public request body or model-generated tool call.
  evidence(reader: Reader): Evidence[] {
    const out: Evidence[] = [];
    for (const [key, source] of this.sources) {
      if (source.tenantId !== reader.tenantId || source.botId !== reader.botId ||
          source.state !== "active" || !source.activeRevision ||
          (source.audience === "staff" && reader.isStaff !== true)) continue;
      const rev = this.revisions.get(key)!.get(source.activeRevision)!;
      for (const c of rev.chunks) {
        out.push({ id: c.id, text: c.text, locator: c.locator,
          sourceId: source.id, revisionId: rev.id });
      }
    }
    return out;
  }
}
```

The example checks two independent conditions before activating a revision: a trusted reviewer has approved it and its base epoch still matches the active source. A competing publication or a permission update increments the epoch, making older staged work invalid. The source owner cannot approve their own revision under this illustrative two-person rule. Real approval roles and identities must be checked against authorization records, not merely compared as strings.

### Reproducible fixture tests

```typescript
let passed = 0;
function check(ok: boolean, label: string) {
  if (!ok) throw new Error(label);
  passed++;
}
function rejects(run: () => unknown, label: string) {
  let threw = false;
  try { run(); } catch { threw = true; }
  check(threw, label);
}
const kb = new KnowledgeBase();
const a = { tenantId: "shop-a", botId: "support" };
const b = { tenantId: "shop-b", botId: "support" };
const otherBot = { tenantId: "shop-a", botId: "sales" };
const customer = { ...a, isStaff: false };
const staff = { ...a, isStaff: true };
function fixture(id: string, baseEpoch: number, text: string) {
  return { id, baseEpoch, pipeline: "parser1/chunker1/embed1",
    expectedIds: ["c1"], chunks: [{ id: "c1", text, locator: "page 1" }] };
}
kb.create(a, "returns", "alice", "public");
check(kb.evidence(customer).length === 0, "Unpublished source hidden");
rejects(() => kb.create(a, "returns", "alice", "public"), "Duplicate source");
rejects(() => kb.stage(a, "returns", { ...fixture("bad", 0, "x"),
  expectedIds: ["c1", "c2"] }), "Missing artifact");
rejects(() => kb.stage(a, "returns", { ...fixture("dup", 0, "x"),
  expectedIds: ["c1", "c1"] }), "Duplicate expected IDs");
const v1 = fixture("v1", 0, "Returns within 30 days");
kb.stage(a, "returns", v1);
v1.chunks[0].text = "Tampered";
rejects(() => kb.publish(a, "returns", "v1"), "Approval required");
rejects(() => kb.approve(a, "returns", "v1", "alice"), "Self approval");
kb.approve(a, "returns", "v1", "bob");
kb.publish(a, "returns", "v1");
check(kb.evidence(customer)[0].text.includes("30 days"), "Approved immutable input");
check(kb.evidence(customer)[0].revisionId === "v1", "Versioned citation");
const leaked = kb.evidence(customer); leaked[0].text = "Tampered";
check(kb.evidence(customer)[0].text.includes("30 days"), "Defensive output copy");
check(kb.evidence({ ...b, isStaff: true }).length === 0, "Tenant isolation");
check(kb.evidence({ ...otherBot, isStaff: true }).length === 0, "Bot isolation");
kb.stage(a, "returns", fixture("v2", 1, "Returns within 14 days"));
kb.stage(a, "returns", fixture("v3", 1, "Returns within 90 days"));
kb.approve(a, "returns", "v2", "bob");
kb.approve(a, "returns", "v3", "bob");
check(kb.evidence(customer)[0].revisionId === "v1", "Staged content hidden");
kb.publish(a, "returns", "v2");
check(kb.evidence(customer)[0].text.includes("14 days"), "Active revision replaced");
rejects(() => kb.publish(a, "returns", "v3"), "Stale worker blocked");
kb.setAudience(a, "returns", "staff");
check(kb.evidence(customer).length === 0, "Access narrowed immediately");
check(kb.evidence(staff).length === 1, "Staff still authorized");
kb.setAudience(a, "returns", "public");
check(kb.evidence(customer).length === 0, "Widening requires reviewed revision");
kb.stage(a, "returns", fixture("v4", 4, "Public 14-day policy"));
kb.approve(a, "returns", "v4", "bob");
kb.publish(a, "returns", "v4");
check(kb.evidence(customer).length === 1, "Reviewed public revision");
kb.revoke(a, "returns");
check(kb.evidence(staff).length === 0, "Revocation blocks reads");
rejects(() => kb.stage(a, "returns", fixture("v5", 6, "x")), "Revoked source blocked");
rejects(() => kb.create(a, "returns", "alice", "public"), "Tombstone retained");
kb.create(b, "returns", "carol", "staff");
kb.stage(b, "returns", fixture("v1", 0, "Other tenant private policy"));
kb.approve(b, "returns", "v1", "dave");
kb.publish(b, "returns", "v1");
check(kb.evidence({ ...b, isStaff: false }).length === 0, "Private audience");
check(kb.evidence({ ...b, isStaff: true }).length === 1, "Same ID separate tenant");
check(kb.evidence(staff).length === 0, "No cross-tenant fallback");
console.log(`${passed} fixture checks passed`);
```

Expected output: `24 fixture checks passed`.

## 5. Translate the state machine into a real application

The in-memory example is intentionally synchronous and single-process. A Next.js API route should derive a trusted scope from the session, authorize source management actions separately, and submit long-running parsing or embedding work to a job queue. Each job should carry a scoped source ID, proposed revision and base epoch. Never take a tenant ID from an untrusted model call as sufficient proof of authorization.

A worker verifies the source's file type, download policy and limits, extracts content and writes its chunks to staging storage. Create an artifact manifest from the planned work, confirm every required vector has the correct dimension and model signature, and verify checksums and citation locators. Keep document contents untrusted. A reviewer approves the exact immutable revision rather than a mutable file path.

Publish in a short transaction. Conceptually, update the source head only where its tenant, bot, source ID, current epoch and active state match the approved revision. If the update changes zero rows, do not retry by overwriting the new epoch; reconcile or stage again. A separate job can remove obsolete artifacts after readers and retention policies allow it. See [Guide 09 on website synchronization](./website-data-auto-sync.md) for incremental refresh and failure handling.

Do not simply call `evidence()` on a large production corpus. Apply authorization, source status, active revision, locale, effective dates and product applicability inside the retrieval query. Then perform [hybrid retrieval](./hybrid-rag-search.md) within that permitted set. Keep audit logs of the evidence actually sent to the model. Revalidate access before delivering a response where revocation during generation matters, and coordinate caches, streams and downloads with your revocation policy. A previously delivered answer cannot be retroactively erased from a user's memory.

## 6. Design citations and conflict handling

Consider a customer in region A asking whether a return is allowed after 20 days. The index contains a region A policy (14 days), a region B policy (30 days), an old region A PDF (30 days), and an internal exception procedure. A correct system first filters the appropriate region, active revision and audience. It then ranks the remaining relevant passages. It should not average the two deadlines or infer that an internal exception applies to everybody.

Citations need source ID, revision ID, locator and a user-accessible URL or document viewer. Do not render an internal storage path or a link that bypasses authorization. If conflicting applicable sources remain, prefer the authoritative approved source under explicit business rules or abstain and escalate. See [Guide 05 on RAG hallucination prevention](./rag-hallucination-prevention.md) for evidence and answer guardrails.

## 7. Build a feedback loop without letting users rewrite the knowledge base

When an assistant cannot answer a question, capture the reason: missing content, retrieval miss, conflicting evidence, access denial or generation error. Store only the data required for review and redact unnecessary personal information. Group repeated unanswered questions by topic; keep original user text out of the published corpus until a human or approved ingestion process creates an authoritative answer.

A suggested correction becomes a draft, not a new system instruction. The content owner reviews its factual accuracy, the appropriate audience and expiry date. Then it follows the normal staging and publication workflow. Keep an audit record of who approved what and why. A thumbs-up rating or a frequently repeated customer claim is not a reliable source of truth.

The [Knogents knowledge base chatbot](https://knogents.com/knowledge-base-chatbot) is a relevant managed option for teams working with several document formats and reviewing unanswered questions. This reference architecture does not assert that Knogents implements the exact sample state machine.

## 8. Operational metrics and release checklist

| Signal | Suggested definition | Failure to investigate |
| --- | --- | --- |
| Source freshness lag | Time from known upstream change to searchable approved revision | Slow or failed indexing |
| Publication completeness | Approved published revisions with all artifacts / published revisions | Broken manifests or partial writes |
| Stale evidence rate | Returned evidence from inapplicable revisions / evaluated evidence | Active-pointer or cache issue |
| Citation resolvability | Accessible, correct-version citations / returned citations | Broken source mapping |
| Knowledge gap rate | Answerable-intent questions missing required approved evidence / reviewed questions in scope | Missing documentation |
| Unauthorized disclosure | Confirmed cross-scope or audience violations | Security incident; block rollout |

Track freshness lag by source type, not just as a global average. Measure high-percentile delay for policy changes and investigate stuck jobs. Distinguish an empty but successfully reviewed collection from a collection whose indexing failed. Before release, run database integration tests for concurrent publication, ACL changes, worker retries, cache invalidation, source removal, and tenant isolation. The fixtures here test only the local lifecycle rules; they do not prove production security or retrieval quality.

For measuring actual search relevance and answer correctness, use [Guide 16: RAG retrieval and answer evaluation](./rag-retrieval-evaluation.md). Teams choosing a managed alternative can explore the [Knogents RAG chatbot platform](https://knogents.com/rag-chatbot).

**Takeaway:** A reliable AI chatbot knowledge base is a governed lifecycle of authorized, versioned evidence. Vector search is a component of that system, not the source of its authority.
