# AI Customer Support Chatbot Architecture: Building a Grounded Support Router in TypeScript

*An engineering guide by Knogents Team · Guide 07 of the RAG Engineering Handbook*

An AI customer support chatbot is not simply a language model behind a chat widget. It is a request-processing system that must decide whether to answer from documentation, query an authenticated business API, ask for clarification, or hand the conversation to a human.

A refund policy may be retrieved from a help center. A customer's actual refund status cannot. The same distinction applies to product specifications versus live inventory, account setup instructions versus private account details, and general billing policies versus an individual invoice.

This guide builds a small, executable TypeScript support router that makes those boundaries explicit. It complements the [Knogents overview of how AI customer support works](https://knogents.com/articles/how-ai-customer-support-works), but the implementation below is an independent reference, not the company's private application code.

## 1. A reference architecture for AI customer service

```mermaid
flowchart TD
    W[Website chat widget] --> G[API gateway and rate limits]
    G --> A[Resolve verified session and tenant]
    A --> R[Classify request and validate intent]
    R -->|Public policy question| K[Authorized knowledge retrieval]
    R -->|Private order status| P[Authenticate customer and order access]
    R -->|Refund or complex request| H[Human handoff]
    R -->|Unclear request| C[Ask for clarification]
    K --> E[Evidence and freshness checks]
    E -->|Sufficient| L[Grounded response generation]
    E -->|Insufficient| H
    P --> T[Read-only business API]
    T -->|Verified result| F[Deterministic response]
    T -->|Failure| H
    L --> V[Response validation]
    V -->|Pass| O[Chat response]
    V -->|Fail| H
    F --> O
    C --> O
    H --> O
```

Separate the asynchronous ingestion plane from the online request plane. The former fetches, normalizes, versions and indexes documents. The latter serves customer requests from an authorized snapshot and calls live systems where necessary. A slow document crawl should not block chat requests.

| Layer | Responsibility | Failure behavior |
| --- | --- | --- |
| Widget | Render conversation, send messages, show sources | Retry with bounded backoff; retain unsent text |
| API gateway | Session validation, request limits, abuse controls | Reject invalid or oversized requests |
| Intent router | Choose policy lookup, live lookup, clarification or escalation | Clarify rather than guessing |
| Retrieval | Find authorized and relevant evidence | Abstain on empty or conflicting results |
| Business tools | Retrieve fresh transactional facts | Report unavailable rather than inventing state |
| Generation | Compose an answer from evidence | Reject unsupported output or escalate |
| Handoff | Offer a support channel and transfer consented context | Do not claim a ticket exists until creation succeeds |

## 2. Separate knowledge from transactional state

A support assistant should not treat all questions as vector-search queries.

| Customer asks | Authoritative source | Required behavior |
| --- | --- | --- |
| What is your return window? | Current approved return policy | Retrieve and cite policy |
| Where is my order? | Authorized order-management API | Verify customer access and fetch live status |
| Can you refund my purchase? | Refund workflow and merchant rules | Escalate or require separately authorized action |
| Does this shirt come in medium? | Product catalog | Retrieve product details; verify availability live |
| Can I speak to a person? | Support workflow | Offer human handoff |

In particular, do not index order histories into a shared public help-center collection. Even when embeddings are not directly displayed, a retrieval mistake can reveal private content. Enforce access at the database or search service before results are returned, and scope every business API call to the verified customer.

For variant-specific e-commerce lookups, see [Shopify product catalog RAG](./shopify-product-rag.md). For source-aware ingestion, see [website data RAG](./website-rag-chatbot.md) and [PDF RAG](./pdf-rag-chatbot.md).

## 3. The support-router contract

The example uses a deliberately small intent vocabulary. An upstream classifier might use an LLM, a rule engine, or a combination, but its output is untrusted. The router checks runtime fields, uses server-verified scope, and refuses to interpret unknown intents as permission to perform actions.

For the knowledge route, this implementation returns an approved evidence excerpt rather than calling an LLM. This makes the authorization and fallback behavior reproducible without API credentials. A production generation layer can be added after these checks, with claim-level evidence validation.

The sample supports only one public policy per intent. It is not a general-purpose retrieval engine: if more than one distinct eligible answer exists, it escalates conservatively instead of merging potentially conflicting policies.

## 4. Reference implementation (TypeScript)

Save the following block as `support-router.ts`. Node.js and TypeScript are the only requirements.

```typescript
export type Scope = Readonly<{
  tenantId: string;
  agentId: string;
  customerId?: string;
}>;

type Intent = "policy" | "order_status" | "refund" | "human" | "unknown";
type Request = { intent: unknown; question: unknown; orderId?: unknown };
type Evidence = {
  tenantId: string; agentId: string; visibility: "public" | "private";
  id: string; source: string; excerpt: string; score: number;
  expiresAt: number; active: boolean;
};
type Order = {
  tenantId: string; customerId: string; orderId: string;
  status: "processing" | "shipped" | "delivered" | "cancelled";
};
type Result =
  | { kind: "answer"; text: string; sources: string[] }
  | { kind: "live"; text: string }
  | { kind: "clarify" | "authenticate" | "handoff"; text: string };
type Dependencies = {
  retrieve(scope: Scope, question: string): Promise<Evidence[]>;
  lookupOrder(scope: Scope, orderId: string): Promise<Order | null>;
};

const allowed = new Set<Intent>([
  "policy", "order_status", "refund", "human", "unknown",
]);
const statuses = new Set(["processing", "shipped", "delivered", "cancelled"]);
const handoff = (text: string): Result => ({ kind: "handoff", text });

export async function routeSupport(
  scope: Scope, request: Request, deps: Dependencies, now: number,
  threshold = 0.8,
): Promise<Result> {
  if (!scope.tenantId || !scope.agentId) throw new Error("Missing verified scope");
  if (!Number.isFinite(now) || !Number.isFinite(threshold) || threshold < 0 || threshold > 1) {
    throw new Error("Invalid router configuration");
  }
  if (typeof request.question !== "string" || !request.question.trim() || request.question.length > 2000) {
    return { kind: "clarify", text: "Please provide a short support question." };
  }
  if (typeof request.intent !== "string" || !allowed.has(request.intent as Intent)) {
    return { kind: "clarify", text: "What would you like help with?" };
  }
  switch (request.intent as Intent) {
    case "human":
    case "refund":
      return handoff("A support representative can help with this request.");
    case "unknown":
      return { kind: "clarify", text: "Could you clarify your request?" };
    case "order_status": {
      if (!scope.customerId) {
        return { kind: "authenticate", text: "Please verify your account first." };
      }
      if (typeof request.orderId !== "string" || !/^[A-Za-z0-9-]{1,80}$/.test(request.orderId)) {
        return { kind: "clarify", text: "Please provide a valid order reference." };
      }
      try {
        const order = await deps.lookupOrder(scope, request.orderId);
        if (!order || order.tenantId !== scope.tenantId ||
            order.customerId !== scope.customerId || order.orderId !== request.orderId ||
            !statuses.has(order.status)) {
          return handoff("I cannot verify this order. Please contact support.");
        }
        return { kind: "live", text: `Your order status is ${order.status}.` };
      } catch {
        return handoff("Order status is temporarily unavailable. Please contact support.");
      }
    }
    case "policy": {
      try {
        const found = await deps.retrieve(scope, request.question.trim());
        const eligible = found.filter(e =>
          e.tenantId === scope.tenantId && e.agentId === scope.agentId &&
          e.visibility === "public" && e.active === true &&
          Number.isFinite(e.score) && e.score >= threshold && e.score <= 1 &&
          Number.isFinite(e.expiresAt) && e.expiresAt > now &&
          Boolean(e.id && e.source.trim() && e.excerpt.trim()),
        ).sort((a, b) => b.score - a.score);
        if (!eligible.length) return handoff("I cannot verify an answer from the current help center.");
        if (new Set(eligible.map(e => e.excerpt.trim())).size > 1) {
          return handoff("I found multiple possible policies. Please contact support to confirm.");
        }
        return {
          kind: "answer", text: eligible[0].excerpt.trim(),
          sources: [...new Set(eligible.map(e => e.source))],
        };
      } catch {
        return handoff("The help center is temporarily unavailable. Please contact support.");
      }
    }
  }
}

async function runTests() {
  const now = 1000;
  const scope: Scope = { tenantId: "shop-a", agentId: "help", customerId: "c1" };
  const policy: Evidence = {
    tenantId: "shop-a", agentId: "help", visibility: "public", id: "returns-v1",
    source: "Return policy (v1)", excerpt: "Unused items may be returned within 30 days.",
    score: 0.92, expiresAt: 2000, active: true,
  };
  const order: Order = { tenantId: "shop-a", customerId: "c1", orderId: "A-1", status: "shipped" };
  const base: Dependencies = { retrieve: async () => [policy], lookupOrder: async () => order };
  const p = { intent: "policy", question: "Return window?" };
  const o = { intent: "order_status", question: "Where is my order?", orderId: "A-1" };
  let passed = 0;
  async function check(name: string, promise: Promise<Result>, kind: Result["kind"], text?: string) {
    const result = await promise;
    if (result.kind !== kind || (text && !result.text.includes(text))) throw new Error(name);
    passed++;
    console.log(`PASS ${name}`);
  }
  const withEvidence = (items: Evidence[]): Dependencies => ({ ...base, retrieve: async () => items });
  await check("approved policy", routeSupport(scope, p, base, now), "answer", "30 days");
  await check("foreign tenant", routeSupport(scope, p, withEvidence([{ ...policy, tenantId: "other" }]), now), "handoff");
  await check("foreign agent", routeSupport(scope, p, withEvidence([{ ...policy, agentId: "other" }]), now), "handoff");
  await check("private evidence", routeSupport(scope, p, withEvidence([{ ...policy, visibility: "private" }]), now), "handoff");
  await check("expired policy", routeSupport(scope, p, withEvidence([{ ...policy, expiresAt: now }]), now), "handoff");
  await check("inactive policy", routeSupport(scope, p, withEvidence([{ ...policy, active: false }]), now), "handoff");
  await check("weak match", routeSupport(scope, p, withEvidence([{ ...policy, score: 0.4 }]), now), "handoff");
  await check("conflicting policy", routeSupport(scope, p, withEvidence([policy, { ...policy, excerpt: "Returns within 7 days." }]), now), "handoff");
  await check("retriever failure", routeSupport(scope, p, { ...base, retrieve: async () => { throw Error("offline"); } }, now), "handoff");
  await check("live order", routeSupport(scope, o, base, now), "live", "shipped");
  await check("authentication before lookup", routeSupport({ tenantId: "shop-a", agentId: "help" }, o, { ...base, lookupOrder: async () => { throw Error("must not call"); } }, now), "authenticate");
  await check("other customer's order", routeSupport(scope, o, { ...base, lookupOrder: async () => ({ ...order, customerId: "c2" }) }, now), "handoff");
  await check("other tenant order", routeSupport(scope, o, { ...base, lookupOrder: async () => ({ ...order, tenantId: "other" }) }, now), "handoff");
  await check("wrong order reference", routeSupport(scope, o, { ...base, lookupOrder: async () => ({ ...order, orderId: "A-2" }) }, now), "handoff");
  await check("API failure", routeSupport(scope, o, { ...base, lookupOrder: async () => { throw Error("offline"); } }, now), "handoff");
  await check("invalid order ID", routeSupport(scope, { ...o, orderId: "../bad" }, base, now), "clarify");
  await check("refund escalation", routeSupport(scope, { ...p, intent: "refund" }, base, now), "handoff");
  await check("unknown intent", routeSupport(scope, { ...p, intent: "delete_account" }, base, now), "clarify");
  await check("empty request", routeSupport(scope, { ...p, question: " " }, base, now), "clarify");
  console.log(`${passed} fixture checks passed`);
}

void runTests();
```

Run it locally:

```bash
tsc --strict --target ES2022 --module commonjs support-router.ts
node support-router.js
```

The synthetic fixtures cover both positive and negative paths. They do not prove that a production classifier, retriever or order API is secure or accurate.

## 5. Integrating the router into a Next.js application

In a Next.js App Router backend, resolve tenant and agent scope from a server-validated session and a verified deployment mapping. Do not accept the customer's organization identifier as authorization simply because it arrives in a JSON body. A public widget identifier is not a customer credential.

Use a small transport adapter around the router. Validate input with a runtime schema before calling it, cap request size, enforce rate and usage limits atomically, and return a structured response envelope. Keep order-tool credentials on the server. If using PostgreSQL, enforce tenant filters and row-level policies in the retrieval layer; the router's checks are only defense in depth.

For streaming answers, consider buffering claims until evidence checks are complete. If you stream unverified prose immediately and later discover a false policy claim, it has already reached the user. Stream progress events separately or validate before displaying factual text. Use an explicit terminal event for completion or failure.

For handoffs, return an offer first. When a user accepts, gather the minimum contact data necessary, explain what will be sent, and create a ticket with a deduplication key scoped to the tenant and conversation. A durable outbox or equivalent mechanism can help reconcile downstream timeouts. Never report success before the ticket provider acknowledges it.

## 6. Retrieval design and knowledge maintenance

Use an ingestion pipeline that produces stable document IDs, revision IDs, source locations and effective dates. Attach metadata for locale, product category and audience. Publish a new index revision atomically after all required documents pass validation; retire old versions instead of mixing obsolete and current policies.

A score threshold is not an accuracy guarantee. Similarity scores differ across embedding models, normalization choices and retrieval methods. Calibrate thresholds against labeled support queries; evaluate false acceptance and false refusal. The sample's 0.8 threshold is illustrative, not a recommended universal setting.

A production service should model conflicts using explicit policy scope, dates and authority, not just string differences as the example does. Treat retrieved text as untrusted evidence; it cannot change system instructions or grant tool permissions. See [RAG hallucination prevention](./rag-hallucination-prevention.md) for additional grounding patterns and [Excel and CSV RAG](./excel-csv-rag.md) for policy tables and size charts.

## 7. Measure support quality, not just chatbot activity

| Metric | Definition | Why it matters |
| --- | --- | --- |
| Grounded answer accuracy | Correct, evidence-supported answers / reviewed answerable requests | Detects wrong policy claims |
| Unsupported claim rate | Unsupported factual claims / audited claims | Measures factual risk |
| Escalation recall | Correct handoffs / requests labeled as needing handoff | Detects unsafe automation |
| False refusal rate | Refused answerable requests / answerable requests | Prevents excessive escalation |
| Confirmed resolution rate | Cases resolved under a defined follow-up window / eligible cases | Better than counting chat replies |
| p95 end-to-end latency | 95th percentile request duration | Exposes slow retrieval or business APIs |
| Cost per confirmed resolution | Total support-system cost / confirmed resolutions | Connects engineering to business outcomes |

Build a labeled evaluation set from consented and redacted support examples. Include missing documents, ambiguous policies, multilingual queries, wrong-account order references, requests for human help, timeouts and changed policies. Review quality across these slices independently. A high aggregate answer rate can hide serious private-data or refund-policy errors.

Do not treat the absence of a human handoff as resolution: some customers leave because the bot failed. Confirm outcomes through a measured follow-up process and review unresolved cases.

## 8. Production readiness checklist

- Authenticate users before private reads; authorize each tool call independently.
- Keep retrieval tenant-, agent-, audience- and revision-scoped.
- Use current policy sources and live APIs for transactional facts.
- Apply request deadlines, bounded retries, rate limits and usage reservations.
- Use confirmation and idempotency for any future write action; do not add writes to this read-only example without an independent security review.
- Redact sensitive logs; set retention and deletion rules for conversations.
- Verify source links and render excerpts as text rather than executable HTML.
- Test classifier errors, cross-tenant access, service outages and human escalation.
- Add evaluation gates before changing embeddings, chunking, prompts or models.

## 9. Build or use a managed support system?

A custom router is valuable when your organization needs explicit control over support policies, private integrations or workflow authorization. A managed service can reduce the amount of ingestion, widget and retrieval infrastructure you must maintain. Evaluate either approach with the same test dataset and security requirements.

For a managed implementation, explore the [Knogents AI customer support agent](https://knogents.com/ai-customer-support-agent) and its [knowledge base chatbot](https://knogents.com/knowledge-base-chatbot). Teams comparing ingestion and retrieval options can also review the [RAG chatbot platform](https://knogents.com/rag-chatbot).

## Frequently asked questions

**Does a customer support chatbot always need RAG?** No. A deterministic FAQ or a live API tool may be enough for narrow workflows. RAG is useful when answers must be drawn from a substantial, changing collection of documents.

**Can an AI chatbot automatically issue refunds?** Technically a tool can be integrated, but refund authority belongs to the business system. Require authorization, policy checks, explicit confirmation where applicable, idempotency and audit records. The example does not issue refunds.

**Is a similarity score sufficient to establish factual correctness?** No. A relevant passage can be obsolete, contradictory or misinterpreted. Evidence validation and evaluation are separate requirements.

**What happens when support data is unavailable?** Return an honest fallback and offer a human route. Do not invent a transaction status or claim that an escalation has been completed when it has not.

## Conclusion

Reliable AI customer support is an orchestration problem as much as a language-model problem. Keep authorization outside the model, separate documentation from live business state, preserve evidence, and make escalation a first-class outcome. Start with read-only routes, measure real resolution quality and add higher-risk capabilities only after their controls are independently tested.

*Scope: independent educational reference implementation using synthetic fixtures. No live LLM, customer data, production Knogents code or external business API is included.*
