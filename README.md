# Knogents RAG Engineering Handbook

A practical collection of 20 engineering guides for building retrieval-augmented generation (RAG) applications, AI chatbots, document ingestion pipelines, hybrid search systems and e-commerce shopping assistants. Learn how to preserve data structure, build reliable retrieval, isolate tenants, integrate website widgets and evaluate answer quality and operating costs using runnable reference examples.

**Maintained by [Knogents](https://knogents.com/).** The handbook is intended for developers, AI engineers and technical teams designing knowledge-grounded assistants. The examples are educational implementations, not a release of Knogents' private application source or guarantees of production performance.

## Start here

- New to RAG? Read [Guide 08: RAG vs fine-tuning vs CAG](guides/rag-vs-fine-tuning-vs-cag.md), then [Guide 02: Website RAG chatbots](guides/website-rag-chatbot.md).
- Building an ingestion pipeline? Start with guides 01, 04, 06, 09, 10, 11 and 14.
- Building a customer-facing chatbot? Start with guides 07, 12, 15, 17 and 18.
- Building a commerce assistant? Start with guides 03 and 19, then guide 13 for hybrid retrieval.
- Improving accuracy and cost? Start with guides 05, 13, 16 and 20.

## All 20 engineering guides

### Document ingestion and website indexing

| # | Guide | What you will learn |
| --- | --- | --- |
| 01 | [Excel and CSV RAG: Header-Preserving Chunking](guides/excel-csv-rag.md) | Preserve worksheet names, column headers and row boundaries when converting spreadsheet data into searchable RAG context. |
| 02 | [Building a RAG Chatbot Using Website Data](guides/website-rag-chatbot.md) | Design a website ingestion pipeline with source-aware chunks, retrieval, citations and content refreshes. |
| 04 | [Extract Website URLs from XML Sitemaps with TypeScript](guides/xml-sitemap-extraction.md) | Parse sitemap indexes, expand nested sitemaps and deduplicate page URLs with bounded traversal. |
| 06 | [Building a PDF-Based AI Chatbot with TypeScript](guides/pdf-rag-chatbot.md) | Preserve page context and citation metadata during PDF ingestion and handle extraction limitations. |
| 09 | [Automatic Website Data Synchronization for RAG](guides/website-data-auto-sync.md) | Detect changed content, plan incremental embedding updates and avoid partially refreshed indexes. |
| 10 | [Building an XML Sitemap Finder with TypeScript](guides/building-xml-sitemap-finder.md) | Discover sitemap locations through robots.txt and candidate endpoints, validate responses and report discovery failures. |
| 11 | [Best Chunking Strategies for RAG Applications](guides/rag-chunking-strategies.md) | Compare fixed-size, recursive, semantic and parent–child chunking with source offsets and budget constraints. |
| 14 | [Handling Duplicate Documents in RAG Pipelines](guides/rag-document-deduplication.md) | Fingerprint duplicate content, preserve separate source identities and design safe embedding reuse. |

### Retrieval, architecture and evaluation

| # | Guide | What you will learn |
| --- | --- | --- |
| 05 | [How to Reduce Hallucinations in RAG Chatbots](guides/rag-hallucination-prevention.md) | Ground responses in retrieved evidence, handle conflicting sources, validate citations and abstain when evidence is insufficient. |
| 08 | [RAG vs Fine-Tuning vs Cache-Augmented Generation (CAG)](guides/rag-vs-fine-tuning-vs-cag.md) | Compare knowledge freshness, context capacity, caching and model adaptation when selecting an AI architecture. |
| 12 | [Multi-Tenant RAG with TypeScript, PostgreSQL and pgvector](guides/multi-tenant-rag-architecture.md) | Design tenant-scoped vector retrieval, row-level security, transaction-bound identity and isolation tests. |
| 13 | [Semantic Search vs Keyword Search: Hybrid RAG](guides/hybrid-rag-search.md) | Combine BM25, vector similarity and reciprocal rank fusion to improve candidate discovery. |
| 15 | [AI Chatbot Knowledge Base Architecture](guides/ai-chatbot-knowledge-base.md) | Model sources, document revisions, publishing workflows, permissions and knowledge-base lifecycle management. |
| 16 | [Evaluate RAG Retrieval Accuracy and Answer Quality](guides/rag-retrieval-evaluation.md) | Measure Precision@K, Recall@K, MRR, nDCG, claim support and citation quality with reproducible evaluation fixtures. |
| 18 | [Preventing Prompt Injection in RAG Systems](guides/rag-prompt-injection-prevention.md) | Treat retrieved content as untrusted data, enforce deterministic authorization and validate tool requests. |
| 20 | [How to Reduce Token Costs in RAG Pipelines](guides/rag-token-optimization.md) | Assemble evidence within context limits, account for cached and uncached tokens, and optimize cost per acceptable answer. |

### Customer support, e-commerce and chatbot deployment

| # | Guide | What you will learn |
| --- | --- | --- |
| 03 | [Building a Shopify Product Catalog RAG Pipeline](guides/shopify-product-rag.md) | Retrieve the right product variant and separate descriptive retrieval from live price and stock verification. |
| 07 | [AI Customer Support Chatbot Architecture](guides/ai-customer-support-chatbot.md) | Route customer requests, retrieve policies, protect private order information and escalate to humans. |
| 17 | [Build an Embeddable AI Chatbot Widget with JavaScript](guides/embeddable-chatbot-widget.md) | Design a lightweight iframe widget with controlled cross-origin messaging, lifecycle management and accessibility. |
| 19 | [Index E-commerce Product Catalogs for RAG](guides/ecommerce-product-indexing.md) | Normalize catalog variants from different data sources, preserve exact identifiers and reconcile complete scoped snapshots. |

## Reference architecture

```mermaid
flowchart TD
    A[Website / PDF / spreadsheet / catalog] --> B[Authorized ingestion]
    B --> C[Normalize and version sources]
    C --> D[Structure-aware chunks and metadata]
    D --> E[Lexical and vector indexes]
    Q[Question from chatbot widget] --> F[Authenticated request context]
    F --> G[Scoped hybrid retrieval and reranking]
    E --> G
    G --> H[Evidence validation and token budget]
    H --> I[Grounded generation]
    I --> J[Answer with citations or safe abstention]
    F --> K[Authorized live tools when necessary]
    K --> H
    J --> L[Evaluation, feedback and observability]
    L --> C
```

The diagram is a reference design, not a representation of every internal Knogents component. Live commerce tools require separate authentication, authorization and freshness checks. Retrieved text must never be treated as trusted application instructions.

## Running the examples

Most guides include standalone TypeScript or JavaScript snippets and synthetic fixtures. Follow the commands and dependency requirements in the specific guide. For a dependency-free TypeScript example, save its complete runnable block under the filename specified in the guide, then use a compatible Node.js and TypeScript installation:

```bash
npx tsc example.ts --strict --target ES2022 --module commonjs --outDir dist
node dist/example.js
```

Replace `example.ts` with the actual filename. Some guides need additional parsing libraries, a DOM environment, a database or provider-specific adapters; the generic commands above are not a substitute for their individual setup instructions. Never place production API keys, private datasets or database credentials in public examples.

## Quality and security principles

- Preserve document structure, stable source IDs and citation metadata throughout ingestion.
- Apply tenant and document authorization before returning evidence to the model.
- Keep time-sensitive commerce facts separate from descriptive embeddings.
- Treat uploaded files, retrieved passages and model-generated tool requests as untrusted.
- Measure retrieval quality and answer correctness independently.
- Record actual token usage, latency and errors; distinguish illustrative arithmetic from measured benchmarks.
- Use reproducible fixtures, integration tests and production monitoring before deployment.

Fixture checks demonstrate the behavior of the supplied reference examples under synthetic conditions. They do not establish production security, live API compatibility or real-world answer accuracy. Database integration, browser behavior, OCR, model-specific tokenization and actual LLM performance require the relevant separate tests.

## Related Knogents resources

| Resource | Use it to explore |
| --- | --- |
| [RAG chatbot platform](https://knogents.com/rag-chatbot) | Managed knowledge-grounded chatbot deployment. |
| [What is retrieval-augmented generation?](https://knogents.com/articles/what-is-retrieval-augmented-generation) | Core RAG concepts and terminology. |
| [Knowledge base chatbot](https://knogents.com/knowledge-base-chatbot) | Knowledge sources and chatbot use cases. |
| [XML sitemap finder](https://knogents.com/sitemap-finder) | Website sitemap discovery and URL extraction. |
| [AI chatbot for e-commerce](https://knogents.com/solutions/ai-chatbot-for-ecommerce) | Commerce assistant workflows and integration paths. |
| [LLM APIs and token limits](https://knogents.com/articles/llm-apis-and-token-limits-for-chatbots) | Token economics, API limits and latency concepts. |

## Contributions and publication

If you find an incorrect example, broken link or ambiguous explanation, include the guide filename, a minimal reproduction and the expected behavior when submitting feedback. Proposed improvements should be technically specific, testable and free of merchant or customer secrets.

Check the repository's applicable license before copying or redistributing code. No license is granted by this README alone.

---

Explore [Knogents](https://knogents.com/) for product information. Start with the relevant guide above if you are implementing your own RAG pipeline.
