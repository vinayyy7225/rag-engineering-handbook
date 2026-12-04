# Building a Multi-Tenant RAG Architecture with TypeScript, PostgreSQL and pgvector

*By Knogents Team · Guide 12 of the RAG Engineering Handbook*

A multi-tenant Retrieval-Augmented Generation (RAG) system must return relevant knowledge without crossing customer boundaries. A chatbot answering with another organization's refund policy is not merely a retrieval-quality problem. It is an authorization failure, even when both policies are public-looking or semantically identical.

This guide builds a reference design for shared-table PostgreSQL storage, pgvector similarity search, row-level security (RLS), transaction-scoped request context and adversarial isolation tests. The examples are independently written for public education; they do not describe or expose Knogents' private implementation.

## 1. Define the isolation boundary before designing the index

Consider two merchants using the same AI chatbot platform. Merchant A allows returns for 30 days; Merchant B allows returns for 14 days. Both embed nearly identical sentences. A global vector search followed by an application-side filter may discard the relevant result or expose unauthorized text to a reranker, cache, logging system or language model.

The correct boundary is established before any evidence leaves the trusted retrieval layer. For this example, the authorization scope is a tenant and a bot belonging to that tenant. A bot may only access its own documents. Individual document permissions, user roles, shared collections and public/private audiences require additional policies; they are not implied by a tenant identifier.

```mermaid
flowchart TD
    A[Authenticated request] --> B[Server-side membership and bot authorization]
    B -->|Denied| X[Reject request]
    B -->|Allowed| C[Open scoped database transaction]
    C --> D[Set transaction-local tenant and bot context]
    D --> E[PostgreSQL RLS and scoped pgvector query]
    E --> F[Authorized evidence only]
    F --> G[Scoped reranking and context assembly]
    G --> H[LLM answer with citations]
    H --> I[Scoped logs and cache]
    J[Ingestion worker] --> K[Reauthorize job and source]
    K --> L[Versioned scoped writes]
    L --> E
```

A managed chatbot can reduce the infrastructure burden; see the [Knogents RAG chatbot platform](https://knogents.com/rag-chatbot) for the product overview. For teams implementing their own stack, the security boundary has to be enforced throughout ingestion, retrieval, generation and deletion.

## 2. Choose a tenancy model

| Model | Advantages | Costs and risks |
| --- | --- | --- |
| Shared tables with tenant keys and RLS | Simple fleet management; efficient for many small tenants | Policy correctness and resource contention need constant attention |
| Schema per tenant | Easier logical organization and some maintenance separation | Migration fan-out; schemas alone do not enforce authorization |
| Database per tenant | Stronger operational isolation and independent restoration | Connection management, migration overhead and cost |
| Hybrid | Dedicated storage for selected high-risk or large tenants | More complex provisioning and routing |

Shared tables are a reasonable starting point for many SaaS products, but regulatory obligations, customer contracts, encryption key isolation and workload characteristics may justify dedicated databases. No database topology removes the need to authenticate users and constrain access to caches, files and model context.

## 3. PostgreSQL schema: scope every relationship

Use PostgreSQL with pgvector installed. The following example is for a fresh disposable database. It uses three-dimensional vectors so the fixture can be inspected manually; production embeddings must match the selected model's exact dimension and version.

Run the setup as a migration administrator, not as the application. Configure a dedicated application login that inherits `rag_reader` without inheriting migration roles, table ownership, superuser privileges or `BYPASSRLS`. A real ingestion worker needs separate narrowly scoped write grants and policies. This example intentionally grants the online retriever only read permissions.

Save as `schema.sql`:

```sql
CREATE EXTENSION IF NOT EXISTS vector;
CREATE ROLE rag_reader NOLOGIN NOSUPERUSER NOBYPASSRLS;

CREATE TABLE rag_bot (
  tenant_id uuid NOT NULL,
  bot_id uuid NOT NULL,
  PRIMARY KEY (tenant_id, bot_id)
);

CREATE TABLE rag_document (
  tenant_id uuid NOT NULL,
  bot_id uuid NOT NULL,
  document_id uuid NOT NULL,
  active_version integer NOT NULL CHECK (active_version > 0),
  PRIMARY KEY (tenant_id, bot_id, document_id),
  FOREIGN KEY (tenant_id, bot_id) REFERENCES rag_bot ON DELETE CASCADE
);

CREATE TABLE rag_chunk (
  tenant_id uuid NOT NULL,
  bot_id uuid NOT NULL,
  document_id uuid NOT NULL,
  version integer NOT NULL CHECK (version > 0),
  chunk_id uuid NOT NULL,
  content text NOT NULL CHECK (length(content) > 0),
  embedding vector(3) NOT NULL,
  PRIMARY KEY (tenant_id, bot_id, document_id, version, chunk_id),
  FOREIGN KEY (tenant_id, bot_id, document_id)
    REFERENCES rag_document ON DELETE CASCADE
);

CREATE INDEX rag_chunk_cosine_idx ON rag_chunk
  USING hnsw (embedding vector_cosine_ops);

ALTER TABLE rag_bot ENABLE ROW LEVEL SECURITY;
ALTER TABLE rag_bot FORCE ROW LEVEL SECURITY;
ALTER TABLE rag_document ENABLE ROW LEVEL SECURITY;
ALTER TABLE rag_document FORCE ROW LEVEL SECURITY;
ALTER TABLE rag_chunk ENABLE ROW LEVEL SECURITY;
ALTER TABLE rag_chunk FORCE ROW LEVEL SECURITY;

CREATE POLICY bot_read_scope ON rag_bot FOR SELECT TO rag_reader
  USING (
    tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::uuid
    AND bot_id = NULLIF(current_setting('app.bot_id', true), '')::uuid
  );
CREATE POLICY document_read_scope ON rag_document FOR SELECT TO rag_reader
  USING (
    tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::uuid
    AND bot_id = NULLIF(current_setting('app.bot_id', true), '')::uuid
  );
CREATE POLICY chunk_read_scope ON rag_chunk FOR SELECT TO rag_reader
  USING (
    tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::uuid
    AND bot_id = NULLIF(current_setting('app.bot_id', true), '')::uuid
    AND EXISTS (
      SELECT 1 FROM rag_document d
      WHERE d.tenant_id = rag_chunk.tenant_id
        AND d.bot_id = rag_chunk.bot_id
        AND d.document_id = rag_chunk.document_id
        AND d.active_version = rag_chunk.version
    )
  );

REVOKE ALL ON rag_bot, rag_document, rag_chunk FROM PUBLIC;
GRANT SELECT ON rag_bot, rag_document, rag_chunk TO rag_reader;
```

The composite foreign keys make it impossible to attach a chunk to a document using a different tenant or bot. The active-version check also prevents ordinary read queries from exposing superseded chunk content. The `NULLIF` guards against an empty custom setting after a transaction resets; an unset scope produces no matching rows. Malformed non-empty UUID settings raise a database error rather than returning all rows.

Important: RLS policies filter ordinary queries, but superusers and roles with `BYPASSRLS` bypass them, and owners normally bypass them unless forced. RLS does not replace SQL privilege management. See the official [PostgreSQL row security documentation](https://www.postgresql.org/docs/current/ddl-rowsecurity.html). Review all policies together, since additional permissive policies can broaden access.

Custom session settings are not signed claims. Any client with arbitrary SQL execution under the shared reader role could set another tenant's context. This design trusts the application server to authorize requests and issue only parameterized, controlled queries. Do not expose this database login, SQL consoles or arbitrary SQL tools to tenants. If the threat model includes untrusted database clients, use a stronger database identity design with independently authenticated roles or an appropriately secured gateway. RLS here is defense in depth against omitted application filters, not a defense against a compromised application credential.

## 4. TypeScript retrieval with transaction-scoped authorization

Never derive authority from a tenant ID supplied by a browser or a model-generated tool call. The authorization callback below must validate an already authenticated actor and current membership, bot access and audience permissions on the server. The actor is an internal identity established by trusted middleware, not a raw body parameter. A denied or mismatched scope never reaches the retrieval query.

A connection pool must reserve one connection for the entire transaction. Running `BEGIN` on one pooled connection and `SELECT` on another is incorrect. Using transaction-local settings avoids leaving normal request context active for the next pool borrower. A failed rollback or commit must discard the affected connection.

Save as `tenant-retrieval.ts`. This library uses an injectable SQL adapter so its control flow can be tested without a database.

```typescript
export interface Scope { tenantId: string; botId: string }
export interface Actor { userId: string }
export interface Evidence {
  tenant_id: string; bot_id: string; document_id: string;
  version: number; chunk_id: string; content: string; distance: number;
}
export interface Connection {
  query<T = unknown>(sql: string, values?: unknown[]): Promise<{rows: T[]}>;
  release(discard?: boolean): void;
}
export interface Pool { connect(): Promise<Connection> }
export type Authorize = (actor: Actor, requested: Scope) => Promise<Scope | null>;
const uuid = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
function canonicalScope(s: Scope): Scope {
  if (!uuid.test(s.tenantId) || !uuid.test(s.botId)) throw new Error('Invalid scope');
  return {tenantId: s.tenantId.toLowerCase(), botId: s.botId.toLowerCase()};
}
function vectorLiteral(v: number[]): string {
  if (v.length !== 3 || v.some(n => !Number.isFinite(n) || !Number.isFinite(Math.fround(n))) ||
      !v.some(n => Math.fround(n) !== 0)) throw new Error('Invalid cosine vector');
  return `[${v.map(n => Math.fround(n)).join(',')}]`;
}
export const SEARCH_SQL = `
  SELECT c.tenant_id, c.bot_id, c.document_id, c.version,
         c.chunk_id, c.content, c.embedding <=> $3::vector AS distance
  FROM rag_chunk c
  JOIN rag_document d ON d.tenant_id = c.tenant_id
    AND d.bot_id = c.bot_id AND d.document_id = c.document_id
    AND d.active_version = c.version
  WHERE c.tenant_id = $1::uuid AND c.bot_id = $2::uuid
  ORDER BY c.embedding <=> $3::vector
  LIMIT $4::integer`;

export async function retrieve(
  pool: Pool, authorize: Authorize, actor: Actor, requested: Scope,
  embedding: number[], limit = 5
): Promise<Evidence[]> {
  const scope = canonicalScope(requested);
  if (!actor.userId) throw new Error('Unauthenticated');
  if (!Number.isSafeInteger(limit) || limit < 1 || limit > 50) throw new Error('Invalid limit');
  const vector = vectorLiteral(embedding);
  const granted = await authorize(actor, {...scope});
  if (!granted) throw new Error('Forbidden');
  const allowed = canonicalScope(granted);
  if (allowed.tenantId !== scope.tenantId || allowed.botId !== scope.botId) {
    throw new Error('Authorization scope mismatch');
  }
  const client = await pool.connect();
  let inTransaction = false;
  let discard = false;
  try {
    // Discard if BEGIN itself has an uncertain outcome.
    discard = true;
    await client.query('BEGIN READ ONLY');
    inTransaction = true;
    discard = false;
    await client.query(
      "SELECT set_config('app.tenant_id', $1, true), set_config('app.bot_id', $2, true)",
      [scope.tenantId, scope.botId]
    );
    await client.query("SET LOCAL statement_timeout = '3000ms'");
    const {rows} = await client.query<Evidence>(SEARCH_SQL,
      [scope.tenantId, scope.botId, vector, limit]);
    // Defense in depth; the DB must enforce scope even without this check.
    if (rows.some(r => r.tenant_id !== scope.tenantId || r.bot_id !== scope.botId)) {
      throw new Error('Unexpected evidence scope');
    }
    discard = true;
    await client.query('COMMIT');
    inTransaction = false;
    discard = false;
    return rows;
  } catch (error) {
    if (inTransaction) {
      try { await client.query('ROLLBACK'); } catch { discard = true; }
    }
    throw error;
  } finally {
    client.release(discard);
  }
}
```

### Reproduce the TypeScript tests

Save as `tenant-retrieval.test.ts`. These mocks test authorization, parameter binding, transaction ordering, failure paths and defensive response validation. They do not simulate or prove real RLS enforcement.

```typescript
import {retrieve, Pool, Connection, Scope, Evidence, Authorize, SEARCH_SQL} from './tenant-retrieval';
const A: Scope = {tenantId:'aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa', botId:'11111111-1111-1111-1111-111111111111'};
const B: Scope = {...A, tenantId:'bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb'};
const actor = {userId:'verified-user'};
const permit: Authorize = async (_, s) => s;
const item: Evidence = {tenant_id:A.tenantId, bot_id:A.botId, document_id:'doc', version:1, chunk_id:'chunk', content:'Authorized policy', distance:0.1};
class Mock implements Pool, Connection {
  calls: {sql:string; values?:unknown[]}[] = [];
  connections = 0; releases: boolean[] = [];
  rows: Evidence[] = [item]; fail = new Set<string>();
  async connect() {this.connections++; return this;}
  async query<T = unknown>(sql:string, values?:unknown[]): Promise<{rows:T[]}> {
    this.calls.push({sql, values});
    if (this.fail.has(sql)) throw new Error('fixture DB error');
    return {rows: (sql === SEARCH_SQL ? this.rows : []) as T[]};
  }
  release(discard = false) {this.releases.push(discard);}
}
let passed = 0;
function check(ok:boolean, name:string) {if (!ok) throw new Error(name); passed++;}
async function rejects(fn:()=>Promise<unknown>) {try {await fn(); return false;} catch {return true;}}
async function main() {
  const m = new Mock();
  const result = await retrieve(m, permit, actor, A, [1,0,0], 3);
  check(result[0] === item, 'authorized evidence');
  check(m.connections === 1 && m.releases.length === 1 && !m.releases[0], 'one connection');
  check(m.calls[0].sql === 'BEGIN READ ONLY' && m.calls.at(-1)?.sql === 'COMMIT', 'transaction ordering');
  check(m.calls[1].sql.includes('true') && m.calls[1].values?.[0] === A.tenantId && m.calls[1].values?.[1] === A.botId, 'local scope');
  check(JSON.stringify(m.calls.find(c => c.sql === SEARCH_SQL)?.values) === JSON.stringify([A.tenantId,A.botId,'[1,0,0]',3]), 'parameterized search');
  const denied = new Mock();
  check(await rejects(()=>retrieve(denied,async()=>null,actor,A,[1,0,0])) && denied.connections===0, 'denied before DB');
  check(await rejects(()=>retrieve(denied,async()=>B,actor,A,[1,0,0])) && denied.connections===0, 'tenant mismatch');
  check(await rejects(()=>retrieve(denied,async()=>({...A,botId:'22222222-2222-2222-2222-222222222222'}),actor,A,[1,0,0])) && denied.connections===0, 'bot mismatch');
  check(await rejects(()=>retrieve(denied,permit,{userId:''},A,[1,0,0])), 'missing actor');
  check(await rejects(()=>retrieve(denied,permit,actor,{...A,tenantId:'bad'},[1,0,0])), 'malformed scope');
  check(await rejects(()=>retrieve(denied,permit,actor,A,[1,0],3)), 'vector dimension');
  check(await rejects(()=>retrieve(denied,permit,actor,A,[NaN,0,0])), 'nonfinite vector');
  check(await rejects(()=>retrieve(denied,permit,actor,A,[0,0,0])), 'zero vector');
  check(await rejects(()=>retrieve(denied,permit,actor,A,[1e100,0,0])), 'float overflow');
  check(await rejects(()=>retrieve(denied,permit,actor,A,[1,0,0],51)), 'bounded limit');
  const leak = new Mock(); leak.rows=[{...item,tenant_id:B.tenantId}];
  check(await rejects(()=>retrieve(leak,permit,actor,A,[1,0,0])) && leak.calls.at(-1)?.sql==='ROLLBACK', 'unexpected tenant rejected');
  const botLeak = new Mock(); botLeak.rows=[{...item,bot_id:'other'}];
  check(await rejects(()=>retrieve(botLeak,permit,actor,A,[1,0,0])), 'unexpected bot rejected');
  const failure = new Mock(); failure.fail.add(SEARCH_SQL);
  check(await rejects(()=>retrieve(failure,permit,actor,A,[1,0,0])) && failure.calls.at(-1)?.sql==='ROLLBACK' && !failure.releases[0], 'query failure cleanup');
  const rollback = new Mock(); rollback.fail.add(SEARCH_SQL); rollback.fail.add('ROLLBACK');
  check(await rejects(()=>retrieve(rollback,permit,actor,A,[1,0,0])) && rollback.releases[0], 'failed rollback discards connection');
  const begin = new Mock(); begin.fail.add('BEGIN READ ONLY');
  check(await rejects(()=>retrieve(begin,permit,actor,A,[1,0,0])) && begin.releases[0], 'uncertain begin discards connection');
  const commit = new Mock(); commit.fail.add('COMMIT');
  check(await rejects(()=>retrieve(commit,permit,actor,A,[1,0,0])) && commit.releases[0], 'uncertain commit discards connection');
  const empty = new Mock(); empty.rows=[];
  check((await retrieve(empty,permit,actor,A,[1,0,0])).length===0, 'empty scope evidence');
  console.log(`${passed} fixture checks passed`);
}
main().catch(e=>{throw e;});
```

```bash
npx tsc --strict --target ES2022 --module commonjs --outDir dist tenant-retrieval.ts tenant-retrieval.test.ts
node dist/tenant-retrieval.test.js
```

In a Node.js application, adapt a `pg` pool client to the `Connection` interface, forwarding query parameters and mapping `release(true)` to client destruction. Do not replace this transaction with separate stateless HTTP SQL calls unless the provider explicitly supports an equivalent single-transaction execution with bound parameters. Validate the provider's pooling semantics. Keep membership validation and retrieval within a consistent authorization model; a revocation between authorization and retrieval is a possible race. For immediate revocation guarantees, enforce current membership inside the same database policy or authorization transaction and define how already-running requests are canceled.

## 5. Integration test RLS against a real database

Run the following only in an isolated test database with the schema above. A superuser or test administrator with the necessary privileges seeds the fixtures, then switches to the non-bypass reader role. Never give the production application those administrative privileges. This SQL suite is provided for reproduction; it was not executed as part of the local TypeScript fixture run.

Save as `isolation.test.sql` and run with `psql -v ON_ERROR_STOP=1 -f schema.sql -f isolation.test.sql` in a fresh disposable database as a superuser. The seed transaction commits synthetic fixture data in the disposable database; subsequent read-only test transactions roll back their scoped settings. Drop the disposable database after testing. It deliberately runs a query without an explicit tenant predicate to test RLS independently of the application filter.

```sql
BEGIN;
INSERT INTO rag_bot VALUES
 ('aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa','11111111-1111-1111-1111-111111111111'),
 ('aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa','22222222-2222-2222-2222-222222222222'),
 ('bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb','11111111-1111-1111-1111-111111111111');
INSERT INTO rag_document VALUES
 ('aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa','11111111-1111-1111-1111-111111111111','dddddddd-dddd-dddd-dddd-dddddddddddd',2),
 ('aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa','22222222-2222-2222-2222-222222222222','dddddddd-dddd-dddd-dddd-dddddddddddd',1),
 ('bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb','11111111-1111-1111-1111-111111111111','dddddddd-dddd-dddd-dddd-dddddddddddd',1);
INSERT INTO rag_chunk VALUES
 ('aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa','11111111-1111-1111-1111-111111111111','dddddddd-dddd-dddd-dddd-dddddddddddd',1,'cccccccc-cccc-cccc-cccc-cccccccccccc','A stale policy','[1,0,0]'),
 ('aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa','11111111-1111-1111-1111-111111111111','dddddddd-dddd-dddd-dddd-dddddddddddd',2,'cccccccc-cccc-cccc-cccc-cccccccccccc','A current policy','[0.9,0.1,0]'),
 ('aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa','22222222-2222-2222-2222-222222222222','dddddddd-dddd-dddd-dddd-dddddddddddd',1,'cccccccc-cccc-cccc-cccc-cccccccccccc','Other bot policy','[1,0,0]'),
 ('bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb','11111111-1111-1111-1111-111111111111','dddddddd-dddd-dddd-dddd-dddddddddddd',1,'cccccccc-cccc-cccc-cccc-cccccccccccc','B private policy','[1,0,0]');
COMMIT;
BEGIN;
SET LOCAL ROLE rag_reader;
DO $$ BEGIN
  IF (SELECT count(*) FROM rag_chunk) <> 0 THEN RAISE EXCEPTION 'Missing scope exposed data'; END IF;
END $$;
SELECT set_config('app.tenant_id','aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa',true),
       set_config('app.bot_id','11111111-1111-1111-1111-111111111111',true);
DO $$ BEGIN
  IF (SELECT count(*) FROM rag_chunk) <> 1 THEN RAISE EXCEPTION 'RLS count mismatch'; END IF;
  IF (SELECT content FROM rag_chunk ORDER BY embedding <=> '[1,0,0]'::vector LIMIT 1)
      IS DISTINCT FROM 'A current policy' THEN RAISE EXCEPTION 'Unauthorized or stale result'; END IF;
  IF EXISTS (SELECT 1 FROM rag_chunk WHERE tenant_id = 'bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb')
      THEN RAISE EXCEPTION 'Cross-tenant read'; END IF;
  IF EXISTS (SELECT 1 FROM rag_chunk WHERE bot_id = '22222222-2222-2222-2222-222222222222')
      THEN RAISE EXCEPTION 'Cross-bot read'; END IF;
  IF EXISTS (SELECT 1 FROM rag_chunk WHERE version = 1) THEN RAISE EXCEPTION 'Stale read'; END IF;
  BEGIN
    DELETE FROM rag_chunk;
    RAISE EXCEPTION 'Unexpected delete privilege';
  EXCEPTION WHEN insufficient_privilege THEN NULL;
  END;
END $$;
SELECT set_config('app.tenant_id','bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb',true);
DO $$ BEGIN
  IF (SELECT content FROM rag_chunk) IS DISTINCT FROM 'B private policy'
      THEN RAISE EXCEPTION 'Second scope did not isolate'; END IF;
END $$;
ROLLBACK;
-- Fresh transaction on the same physical connection: no leftover scope.
BEGIN;
SET LOCAL ROLE rag_reader;
DO $$ BEGIN
  IF NULLIF(current_setting('app.tenant_id', true), '') IS NOT NULL
     OR NULLIF(current_setting('app.bot_id', true), '') IS NOT NULL
     OR EXISTS (SELECT 1 FROM rag_chunk)
     THEN RAISE EXCEPTION 'Transaction scope leaked'; END IF;
END $$;
ROLLBACK;
```

The final check tests both the cleared settings and visible rows after rollback on the same physical connection, while the committed fixture data remains present. Extend it to repeat after successful commit, SQL errors and timeouts, then run concurrent requests under the real application login. Exercise read and write policies separately. The test also does not prove that HNSW is used; inspect actual plans with `EXPLAIN (ANALYZE, BUFFERS)`.

## 6. pgvector performance under tenant filters

The cosine distance operator `<=>` sorts smaller distances first. Match the index operator class (`vector_cosine_ops`) to the query operator. Validate embedding dimensions and avoid zero vectors for cosine retrieval. Choose one embedding model per compatible index or maintain separate model-version namespaces during migration.

Approximate nearest-neighbor indexes can return fewer candidates than requested when restrictive filters eliminate many entries. A global HNSW index shared by thousands of tenants may perform poorly for a small tenant. Evaluate exact scoped search first: a B-tree supporting the tenant/bot prefix and an exact sort may be faster for a small corpus. For large workloads, compare partitioning, dedicated indexes for large tenants and iterative scans supported by pgvector 0.8.0 or newer. For example, where supported and justified by testing:

```sql
SET LOCAL hnsw.iterative_scan = strict_order;
```

Set it inside the same retrieval transaction. It improves candidate exploration, not authorization. Never remove tenant filters or weaken RLS to recover more neighbors. See the [pgvector documentation](https://github.com/pgvector/pgvector) for index configuration and filtering behavior. Measure recall against an exact authorized search and compare p50/p95 latency, candidate count and index maintenance overhead. A shared index may also expose timing or workload side channels; RLS is not a complete physical isolation guarantee.

## 7. Isolation extends beyond the vector database

| Component | Required boundary |
| --- | --- |
| Upload storage | Authorized object identifiers; private buckets; scoped signed URLs |
| Ingestion jobs | Server-authorized tenant/bot ownership; recheck queued jobs before execution |
| Document versions | Atomic replacement; readers see only the active version |
| Embedding cache | Tenant scope and model/version; no unapproved cross-tenant deduplication |
| Retrieval and answer cache | Tenant, bot, effective ACL version, corpus version and query identity |
| Reranking and LLM context | Only authorized retrieved evidence; no global fallback |
| Conversation memory | Tenant, bot and authenticated conversation ownership |
| Citations and downloads | Resolve source IDs through the same authorization boundary |
| Logs and traces | Minimize raw content; restrict support access; enforce retention |
| Backups and exports | Scoped restoration/export procedures; encryption and access controls |

A cache key like `hash(question)` is unsafe in a multi-tenant system. Two users may ask the same question while having different entitlements. A cache key that includes tenant and bot is better, but still insufficient when access differs by user or role. Include a stable effective authorization scope and its version, and invalidate entries when permissions or active documents change. Cache hits must not bypass current authorization. Public chatbot access also needs its own explicit published-knowledge scope, rather than borrowing an administrator's private corpus.

Deletion requires more than setting a document inactive: stop serving it immediately, invalidate derived caches, remove persisted chunks and embeddings according to retention policy, and account for backups and vendor storage. For a versioned ingestion pattern, see [automatic website synchronization](./website-data-auto-sync.md). For context packing, see [RAG chunking strategies](./rag-chunking-strategies.md); every parent expansion must preserve the original authorization boundary.

## 8. Security and operational acceptance criteria

Before deployment, test with two tenants, two bots in one tenant, colliding document IDs, identical vectors and intentionally closer unauthorized vectors. Use both normal application requests and database integration tests with a real low-privilege login.

| Scenario | Required result |
| --- | --- |
| Unauthenticated request or revoked membership | Denied before evidence retrieval |
| Tenant or bot ID changed in request | Denied unless the authenticated actor has access |
| Missing explicit SQL scope filter | RLS still restricts rows |
| Missing transaction context | No data returned |
| Stale document version is nearest | Stale text never enters results |
| Forged cross-tenant document relationship | Composite foreign key rejects the write |
| Connection reused for another tenant | No previous context or data leaks |
| Cached answer after permission change | Reauthorization or invalidation blocks stale access |
| Source citation URL points outside scope | Download and source resolution denied |
| Unauthorized background job | No ingestion, update or deletion occurs |

For query quality, measure scoped recall@k, empty-result rate, latency and context size per workload class. For security, treat any unauthorized evidence exposure as a release blocker; aggregate accuracy scores cannot compensate for it. Add a regression test for each isolation incident and keep tests independent of production customer data.

The [Knogents guide to retrieval-augmented generation](https://knogents.com/articles/what-is-retrieval-augmented-generation) introduces the retrieval architecture, while the [RAG grounding comparison](https://knogents.com/articles/rag-grounding-benefits) discusses alternative ways of supplying knowledge to a model. This article focuses specifically on access boundaries in a shared PostgreSQL design, not on comparing models or chunking algorithms.

## 9. Frequently asked questions

**Can pgvector support multiple tenants in a single database?** Yes. PostgreSQL relational keys, roles and RLS can scope vector queries in shared tables. The application must still authenticate callers and protect the rest of the retrieval pipeline.

**Is filtering by tenant ID in application code enough?** No. It is useful as an explicit query predicate but should not be the only enforcement mechanism. Database-level restrictions and tests reduce the risk of accidental omissions.

**Does RLS guarantee no cross-tenant leak anywhere?** No. It constrains ordinary database operations under applicable roles and policies. It cannot secure unrelated caches, object storage, privileged database users or compromised application credentials.

**Should I create an HNSW index per tenant?** Not automatically. For small tenants an exact scoped search may be sufficient; for large tenants or strict isolation requirements consider partitioning or dedicated storage after measuring the workload.

## Conclusion

A multi-tenant RAG architecture is secure only when tenant and bot authority is carried from authentication to the final cited answer. Use least-privilege roles, scoped relationships, transaction-local context, RLS, version-aware retrieval and comprehensive isolation tests. Validate the actual database behavior before relying on this reference design in production.

Related guides: [Website RAG ingestion](./website-rag-chatbot.md) · [Customer support chatbot architecture](./ai-customer-support-chatbot.md) · [RAG hallucination prevention](./rag-hallucination-prevention.md).
