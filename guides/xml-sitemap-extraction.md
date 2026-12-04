# How to Extract Website URLs Using XML Sitemaps with TypeScript

**Knogents Team Guides · 04/20**

A sitemap URL extractor looks simple until the first XML response turns out to be an index containing dozens of other sitemap files. A naive implementation that collects every `<loc>` element can return links to XML files instead of web pages, accidentally include image URLs, or fetch the same sitemap repeatedly.

This guide builds a bounded, namespace-aware XML sitemap extractor in TypeScript. It preserves source metadata, expands sitemap indexes, deduplicates URLs, and explicitly reports incomplete scans. The runnable example uses a replaceable XML loader and local fixtures; no credentials, external API, or private Knogents source code are required.

For a browser-based alternative to writing an extractor, see the [free XML sitemap finder and URL extractor by Knogents](https://knogents.com/sitemap-finder).

## 1. Understand the two types of XML sitemap

A regular sitemap uses a `urlset` root. Each `url` entry points to a page:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url>
    <loc>https://example.com/docs</loc>
    <lastmod>2026-11-01</lastmod>
  </url>
  <url>
    <loc>https://example.com/pricing</loc>
  </url>
</urlset>
```

A sitemap index uses a `sitemapindex` root. Its `sitemap` entries identify other sitemap files, not destination pages:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <sitemap><loc>https://example.com/products.xml</loc></sitemap>
  <sitemap><loc>https://example.com/blog.xml</loc></sitemap>
</sitemapindex>
```

| Element | Meaning | Extractor action |
|---|---|---|
| `urlset/url/loc` | Destination page | Add to page inventory |
| `sitemapindex/sitemap/loc` | Child sitemap | Queue for expansion |
| `urlset/url/lastmod` | Optional page modification hint | Preserve as metadata |
| `image:image/image:loc` | Image extension URL | Ignore in a page-only inventory |

The [Sitemaps protocol](https://www.sitemaps.org/protocol.html) specifies up to 50,000 entries and 50 MB uncompressed per sitemap or index. The reference implementation below deliberately uses lower application budgets. Nested indexes are handled defensively for real-world inputs, not presented as valid nesting for Google submission.

## 2. Locate sitemap candidates

Start with an explicitly approved website. Common endpoints include `/sitemap.xml`, `/sitemap_index.xml`, and `/wp-sitemap.xml`. The site's `robots.txt` may advertise custom sitemap locations:

```text
User-agent: *
Disallow: /account/
Sitemap: https://example.com/sitemap.xml
```

The `Sitemap:` line is a discovery hint. It does not authorize crawling every URL listed in the file. Page crawling must independently respect applicable robots rules, access permissions, and the site's terms. Never assume that a public sitemap grants access to private content.

If a candidate is missing or returns HTML instead of XML, record that outcome and try another approved candidate. This guide includes a pure `sitemapHints()` helper but leaves HTTP discovery orchestration to the integration layer. It does not automatically probe a live domain.

## 3. Architecture: separate discovery from page crawling

```mermaid
flowchart TD
    A[Approved sitemap URL] --> B[Bounded XML loader]
    B --> C[Namespace-aware XML parser]
    C --> D{Root type}
    D -->|sitemapindex| E[Validate child URLs and queue unseen files]
    E --> B
    D -->|urlset| F[Validate and deduplicate page URLs]
    F --> G[Page inventory and source metadata]
    B -->|Failure| H[Record issue]
    E -->|Budget exceeded| H
    G --> I[SEO audit or approved RAG crawl queue]
    H --> J[Report incomplete scan]
```

A sitemap extractor does not need to download every destination page. It produces a URL inventory. A separate crawler can then validate status codes, canonical tags, content type, robots directives, or extract useful text for a knowledge base.

## 4. TypeScript reference implementation

Use an XML parser rather than a regular expression to match `<loc>` globally. A real parser understands namespaces, escaped XML entities, and nested elements. Here, `@xmldom/xmldom` handles parsing; the extraction logic only accepts direct children in the Sitemap protocol namespace.

### Setup

Requires Node.js 22 or a compatible modern Node.js release and npm. In a new, disposable example directory:

```bash
npm init -y
npm install @xmldom/xmldom
npm install -D typescript
```

The example was tested with Node.js 22.16.0, TypeScript 5.8.3 and `@xmldom/xmldom` 0.9.8. These are the observed test versions, not recommendations to pin an old dependency. Review current security advisories and use an appropriate maintained release before deployment.

Save the next block as `sitemap.ts`.

```typescript
import { DOMParser, type Element } from '@xmldom/xmldom';

const NS = 'http://www.sitemaps.org/schemas/sitemap/0.9';
const bytes = (s: string) => new TextEncoder().encode(s).length;

type Loader = (url: string) => Promise<string>;
type Page = { url: string; sourceSitemap: string; lastmod?: string };
type Issue = { url: string; reason: string };
type Options = { maxFiles?: number; maxDepth?: number; maxUrls?: number; maxBytes?: number };

function approvedUrl(raw: string, origin: string): string {
  const u = new URL(raw.trim()); // absolute URLs only
  if (u.protocol !== 'https:' || u.origin !== origin ||
      u.username || u.password || u.hash) {
    throw new Error('URL outside approved HTTPS origin or contains credentials/fragment');
  }
  return u.href;
}

function children(node: Element, name: string): Element[] {
  const result: Element[] = [];
  for (let n = node.firstChild; n; n = n.nextSibling) {
    if (n.nodeType !== 1) continue;
    const e = n as Element;
    if (e.localName === name && e.namespaceURI === NS) result.push(e);
  }
  return result;
}

function field(node: Element, name: string, required = false): string | undefined {
  const matches = children(node, name);
  if (matches.length > 1 || (required && matches.length !== 1)) {
    throw new Error(`Expected one ${name} element`);
  }
  const e = matches[0];
  if (!e) return undefined;
  for (let n = e.firstChild; n; n = n.nextSibling) {
    if (n.nodeType === 1) throw new Error(`Unexpected nested markup in ${name}`);
  }
  const value = e.textContent?.trim();
  if (required && !value) throw new Error(`Empty ${name}`);
  return value || undefined;
}

export function parseSitemap(xml: string, maxBytes = 2_000_000) {
  if (bytes(xml) > maxBytes) throw new Error('XML byte budget exceeded');
  // Conservative policy: no DTDs or custom entities, even in comments.
  if (/<!\s*(DOCTYPE|ENTITY)\b/i.test(xml)) throw new Error('DTD/entity declarations forbidden');
  const doc = new DOMParser({ onError: (_level, message) => { throw new Error(message); } })
    .parseFromString(xml, 'application/xml');
  const root = doc.documentElement;
  if (!root || root.namespaceURI !== NS ||
      !['urlset', 'sitemapindex'].includes(root.localName ?? '')) {
    throw new Error('Not a supported sitemap root or namespace');
  }
  const index = root.localName === 'sitemapindex';
  const entries = children(root, index ? 'sitemap' : 'url');
  if (entries.length > 50_000) throw new Error('Too many sitemap entries');
  return { index, entries: entries.map(e => ({
    loc: field(e, 'loc', true)!, lastmod: field(e, 'lastmod')
  })) };
}

export async function extractSitemapUrls(seed: string, load: Loader, options: Options = {}) {
  const { maxFiles = 30, maxDepth = 3, maxUrls = 5000, maxBytes = 2_000_000 } = options;
  for (const n of [maxFiles, maxUrls, maxBytes]) {
    if (!Number.isSafeInteger(n) || n < 1) throw new Error('Invalid positive budget');
  }
  if (!Number.isSafeInteger(maxDepth) || maxDepth < 0) throw new Error('Invalid depth');
  const origin = new URL(seed).origin;
  const start = approvedUrl(seed, origin);
  const queue = [{ url: start, depth: 0 }];
  const seen = new Set([start]);
  const pages = new Map<string, Page>();
  const issues: Issue[] = [];
  let attempted = 0;
  let truncated = false;
  for (let i = 0; i < queue.length; i++) {
    const item = queue[i];
    attempted++;
    try {
      const { index, entries } = parseSitemap(await load(item.url), maxBytes);
      for (const entry of entries) {
        let url: string;
        try { url = approvedUrl(entry.loc, origin); }
        catch { issues.push({ url: item.url, reason: 'Rejected loc: ' + entry.loc }); continue; }
        if (index) {
          if (seen.has(url)) continue;
          if (item.depth >= maxDepth || queue.length >= maxFiles) {
            truncated = true;
            continue;
          }
          seen.add(url);
          queue.push({ url, depth: item.depth + 1 });
        } else if (!pages.has(url)) {
          if (pages.size >= maxUrls) { truncated = true; continue; }
          pages.set(url, { url, sourceSitemap: item.url, lastmod: entry.lastmod });
        }
      }
    } catch (e) {
      issues.push({ url: item.url, reason: e instanceof Error ? e.message : String(e) });
    }
  }
  return { pages: [...pages.values()], issues, attempted, truncated,
    complete: !truncated && issues.length === 0 };
}

// Read advertised sitemap locations, not page-level crawl permission.
export function sitemapHints(robots: string, approvedOrigin: string): string[] {
  const result = new Set<string>();
  for (const line of robots.split(/\r?\n/)) {
    const match = /^\s*sitemap\s*:\s*(.*?)\s*$/i.exec(line.replace(/#.*$/, ''));
    if (!match) continue;
    try { result.add(approvedUrl(match[1], approvedOrigin)); } catch { /* outside scope */ }
  }
  return [...result];
}
```

### Why these design decisions matter

- **Namespace-aware direct children:** XML image and video extensions cannot accidentally become page URLs just because they contain a `loc` element.
- **Separate sets:** A sitemap file is visited once; page URLs are deduplicated separately. This avoids infinite traversal when indexes reference each other.
- **Same-origin HTTPS policy:** Both sitemap files and destination URLs must match the approved origin. This is deliberately stricter than some real deployments, such as verified cross-site sitemap hosting. Configure such cases explicitly rather than permitting arbitrary hosts.
- **Bounded traversal:** Maximum files, depth, unique URLs, and per-file XML bytes limit the work. Default limits are example application choices, not search-engine rules.
- **Traceability:** Each page carries its first observed source sitemap and optional `lastmod`. Later duplicates do not overwrite these fields.
- **Partial-result reporting:** A failed child does not discard successful sibling results. `complete` indicates whether the traversal encountered recorded errors or exceeded configured limits; it does not certify protocol validity, page health, or indexability.

A URL is normalized with the standard `URL` parser. Query parameters and trailing slashes are not deliberately removed, because those can identify distinct resources. Fragments and credentials are rejected. The example is an extractor, not a complete XML Schema validator: malformed entries fail their document, unrelated elements are ignored, `lastmod` is not date-validated, and sitemap directory scoping is not enforced here.

## 5. Run the example and regression tests

The following executable fixture suite covers parsing, traversal, failures, and resource limits. Save it as `sitemap.test.cjs` alongside `sitemap.ts`.

```javascript
const assert = require('node:assert/strict');
const { extractSitemapUrls, parseSitemap, sitemapHints } = require('./sitemap.js');
const origin = 'https://example.com';
const ns = 'http://www.sitemaps.org/schemas/sitemap/0.9';
const seed = origin + '/sitemap.xml';
const a = origin + '/a.xml', b = origin + '/b.xml', c = origin + '/c.xml';
const index = (...urls) => `<sitemapindex xmlns="${ns}">${urls.map(u => `<sitemap><loc>${u}</loc></sitemap>`).join('')}</sitemapindex>`;
const set = (...urls) => `<urlset xmlns="${ns}">${urls.map(u => `<url><loc>${u}</loc></url>`).join('')}</urlset>`;
const files = new Map([
  [seed, index(a, b, a)],
  [a, set(origin+'/docs', origin+'/products?color=red&amp;size=m')],
  [b, index(c, seed)],
  [c, set(origin+'/docs', origin+'/pricing')],
]);
const calls = [];
const load = async u => { calls.push(u); if (!files.has(u)) throw Error('Fixture missing'); return files.get(u); };
let count = 0;
async function check(name, fn) { await fn(); count++; console.log('PASS', name); }
(async () => {
  const result = await extractSitemapUrls(seed, load);
  await check('nested indexes, duplicate pages, stable order', () => assert.deepEqual(result.pages.map(p => p.url), [origin+'/docs', origin+'/products?color=red&size=m', origin+'/pricing']));
  await check('cycle and duplicate files fetched once', () => assert.deepEqual(calls, [seed,a,b,c]));
  await check('complete result and source attribution', () => { assert.equal(result.complete,true); assert.equal(result.pages[0].sourceSitemap,a); });
  await check('file budget', async () => { const r = await extractSitemapUrls(seed,load,{maxFiles:2}); assert.equal(r.attempted,2); assert.equal(r.truncated,true); assert.equal(r.complete,false); });
  await check('depth budget', async () => { const r = await extractSitemapUrls(seed,load,{maxDepth:1}); assert.equal(r.attempted,3); assert.equal(r.truncated,true); });
  await check('URL budget', async () => { const r = await extractSitemapUrls(seed,load,{maxUrls:1}); assert.equal(r.pages.length,1); assert.equal(r.truncated,true); });
  await check('byte budget', () => assert.throws(() => parseSitemap(set(origin+'/x'),5), /byte budget/));
  await check('malformed XML rejected', () => assert.throws(() => parseSitemap(`<urlset xmlns="${ns}"><url></urlset>`)));
  await check('HTML rejected', () => assert.throws(() => parseSitemap('<html><body>Not found</body></html>')));
  await check('DTD rejected', () => assert.throws(() => parseSitemap(`<!DOCTYPE urlset [<!ENTITY x "abc">]>${set(origin+'/x')}`), /forbidden/));
  await check('image loc ignored; lastmod retained', () => { const p = parseSitemap(`<urlset xmlns="${ns}" xmlns:image="http://www.google.com/schemas/sitemap-image/1.1"><url><loc>${origin}/x</loc><image:image><image:loc>${origin}/image.png</image:loc></image:image><lastmod>2026-11-01</lastmod></url></urlset>`); assert.deepEqual(p.entries,[{loc:origin+'/x',lastmod:'2026-11-01'}]); });
  await check('prefixed sitemap namespace', () => assert.equal(parseSitemap(`<s:urlset xmlns:s="${ns}"><s:url><s:loc>${origin}/x</s:loc></s:url></s:urlset>`).entries[0].loc,origin+'/x'));
  await check('missing namespace rejected', () => assert.throws(() => parseSitemap('<urlset/>')));
  await check('missing or duplicate loc rejected', () => { assert.throws(() => parseSitemap(`<urlset xmlns="${ns}"><url/></urlset>`)); assert.throws(() => parseSitemap(`<urlset xmlns="${ns}"><url><loc>${origin}/a</loc><loc>${origin}/b</loc></url></urlset>`)); });
  await check('cross-origin, relative, HTTP, fragment, credentials rejected', async () => { const r = await extractSitemapUrls(seed, async () => set('https://other.example/x','/x','http://example.com/x',origin+'/x#frag','https://user@example.com/x',origin+'/ok')); assert.equal(r.issues.length,5); assert.equal(r.pages.length,1); assert.equal(r.complete,false); });
  await check('failed child reports partial result', async () => { const r = await extractSitemapUrls(seed,async u => u===seed?index(a,b):u===a?set(origin+'/ok'):Promise.reject(Error('503'))); assert.equal(r.pages.length,1); assert.equal(r.issues.length,1); assert.equal(r.complete,false); });
  await check('robots hints deduplicated and origin scoped', () => assert.deepEqual(sitemapHints(`User-agent: *\nDisallow: /private\nSitemap: ${seed}\n sitemap: ${seed} # note\nSitemap: https://other.example/sitemap.xml`,origin),[seed]));
  await check('invalid options rejected', async () => assert.rejects(extractSitemapUrls(seed,load,{maxFiles:0})));
  console.log(`${count} fixture checks passed`);
})().catch(e => { console.error(e); process.exitCode=1; });
```

Compile and execute:

```bash
npx tsc --strict --target ES2022 --module commonjs --moduleResolution node sitemap.ts
node sitemap.test.cjs
```

The fixture graph starts at `sitemap.xml`, expands `a.xml` and `b.xml`, and discovers `c.xml`. A cyclic reference returns to the starting index, and two child files contain the same documentation URL. The extractor still visits each sitemap only once and returns three unique destination URLs.

Expected `pages` output (shown as JSON; optional undefined fields are omitted):

```json
[
  {
    "url": "https://example.com/docs",
    "sourceSitemap": "https://example.com/a.xml"
  },
  {
    "url": "https://example.com/products?color=red&size=m",
    "sourceSitemap": "https://example.com/a.xml"
  },
  {
    "url": "https://example.com/pricing",
    "sourceSitemap": "https://example.com/c.xml"
  }
]
```

The XML entity `&amp;` correctly becomes `&` in the extracted product URL. This is one reason string matching alone is insufficient for robust sitemap processing.

### Observed local test results

| Fixture category | Result |
|---|---|
| Nested indexes, unique URLs, source metadata | Passed |
| Cycle prevention and duplicate sitemap handling | Passed |
| File, depth, URL and byte limits | Passed |
| Malformed XML, HTML, DTD rejection | Passed |
| Standard and prefixed namespaces; image exclusion | Passed |
| Missing or duplicate loc elements | Passed |
| Cross-origin and invalid URL rejection | Passed |
| Child failure and partial results | Passed |
| robots.txt discovery hints and invalid configuration | Passed |

**18/18 fixture checks passed; strict TypeScript compilation passed.** These are offline test results, not a benchmark or an audit of Knogents' production infrastructure.

## 6. Connect to a live sitemap safely

The `Loader` interface isolates XML parsing and traversal from network access. In a local prototype, a developer could use an HTTP client to retrieve an already approved URL. In a public SaaS tool that accepts arbitrary user input, however, simply calling `fetch(url)` is not a sufficient implementation.

Before connecting this example to a live crawler, implement and test a network adapter with these controls:

| Concern | Production integration requirement |
|---|---|
| Server-side request forgery (SSRF) | Approve target origins; validate DNS and destination addresses against prohibited network ranges; bind the validated destination to the connection or use controlled egress |
| Redirects | Disable automatic redirects or apply the same destination policy to every hop; cap redirect count |
| Response size | Bound streamed response bytes before buffering; separately cap decompressed output |
| Compression | Handle gzip sitemap files and HTTP content encoding without double decompression or unbounded expansion |
| Timeouts | Set connection, response and whole-job deadlines |
| Rate limits | Limit per-host concurrency and request rate; honor applicable retry guidance |
| XML safety | Keep the parser maintained; disallow DTDs; enforce resource limits and isolate parsing when appropriate |
| Access and crawl policy | Apply robots rules for page fetching, authorization requirements and site terms |

The same-origin test in the reference implementation is a useful layer, but it is not an SSRF defense on its own. The seed URL must be approved independently; this function only scopes subsequent URLs relative to that seed. The XML byte limit is checked after loading the string and therefore does not replace network-level streaming limits. No live HTTP loader, gzip implementation, DNS validation, redirect logic or automatic robots enforcement is included in this offline example.

## 7. Export the inventory for technical SEO

Once you have the page list, you can use it for a site migration checklist, canonical audit, internal-link inventory, or content review. The following optional export snippet demonstrates CSV escaping:

```typescript
function exportUrls(pages: { url: string }[]): string {
  const quote = (s: string) => '"' + s.replace(/"/g, '""') + '"';
  return ['url', ...pages.map(p => quote(p.url))].join('\r\n');
}
```

This optional snippet assumes the validated HTTPS URLs produced by the extractor; it is not a generic spreadsheet-safe exporter for untrusted metadata. If adding arbitrary text columns, account for spreadsheet formula injection. A sitemap can contain redirected, noncanonical, blocked, or nonexistent URLs. Conversely, Google can discover URLs not listed in a sitemap. Compare this inventory against an authorized crawl and Google Search Console rather than treating it as a list of indexed pages.

Examples of useful audit questions:

- Which sitemap entries return redirects or errors?
- Which pages have a different canonical URL?
- Are newly published articles missing from the sitemap?
- Are retired products still being advertised to crawlers?
- Is the same destination duplicated across several sitemap files?

For Google-specific guidance, see [Build and submit a sitemap](https://developers.google.com/search/docs/crawling-indexing/sitemaps/build-sitemap). Sitemap inclusion is a discovery signal, not a guarantee of crawling, indexing, or ranking.

## 8. Use sitemap extraction in a website RAG pipeline

For Retrieval-Augmented Generation (RAG), the URL inventory becomes the input to a controlled knowledge ingestion pipeline:

1. Select relevant public documentation, support articles, product pages, and policies.
2. Fetch only approved and permitted URLs.
3. Extract meaningful content rather than embedding raw navigation and boilerplate.
4. Preserve canonical URLs, section headings and content hashes with each chunk.
5. Re-index changed content and invalidate stale chunks after a successful reconciliation.
6. Retrieve supporting passages and include source references in answers.

Avoid automatically deleting existing documents when a sitemap scan is partial. If a child XML file temporarily returns an error, treating its absent URLs as deleted could remove an entire product category from a chatbot's knowledge base. Keep the previous successful inventory until a complete, policy-compliant scan supports reconciliation; investigate ambiguous removals separately.

The optional `lastmod` field is a hint, not proof that the underlying content changed. Use content hashing or validated HTTP caching information to decide which documents need reprocessing.

For the next stage, see [how to train an AI chatbot on website data and sitemaps](https://knogents.com/blog/how-to-train-ai-chatbot-on-website-data). This guide focuses on URL discovery and traversal rather than duplicating that content extraction tutorial. Teams that prefer managed ingestion can explore the [Knogents RAG chatbot platform](https://knogents.com/rag-chatbot).

## 9. Frequently asked questions

### Can I extract all website URLs from a sitemap?

You can extract the URLs advertised in the accessible sitemap files within your configured scan scope. That may not represent every published URL, private page, or orphaned resource on a website.

### What if the sitemap is an index?

Queue the child sitemap URLs, parse each file according to its root element, and collect only destination-page entries. Track visited sitemap URLs to prevent loops and duplicate work.

### Does the code support WordPress or Shopify sitemaps?

It is CMS-independent for XML documents that match the supported Sitemap protocol structures. Real CMS deployments can use compressed files, external hosts or redirects that require additional integration handling. Live CMS deployments were not tested here.

### Can I use regular expressions instead of an XML parser?

Regular expressions can help with simple discovery hints, such as identifying `Sitemap:` lines in robots.txt. For XML document structure, a namespace-aware parser is more reliable because it resolves entities and distinguishes similarly named elements in different namespaces.

### Will submitting a sitemap improve Google rankings?

A sitemap can support URL discovery, but it does not guarantee indexation or higher rankings. Content quality, relevance, accessibility and other search signals matter independently.

## Conclusion

A reliable sitemap extractor is not just a collection of URL strings. It is a bounded traversal system with structural parsing, explicit URL policies, provenance and failure reporting.

Whether you are building an SEO audit tool or a website knowledge base, distinguish sitemap files from destination pages, retain useful metadata, and never treat an incomplete inventory as a complete picture of the site.

---

*Written for the Knogents Team Guides collection. This standalone reference implementation is independently authored and tested against local fixtures; it is not the private Knogents production crawler. The three Knogents destination pages were checked for accessibility and relevance at publication preparation time.*
