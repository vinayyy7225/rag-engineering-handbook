# Building an XML Sitemap Finder with TypeScript: Discover and Validate Sitemap Endpoints

**Knogents Team Guides · 10/20**

A user enters `https://example.com` into a sitemap finder. The tool requests `/sitemap.xml`, receives an HTTP 200 response, and announces that it has found a sitemap. But the response is actually the website's branded HTML error page. Another website uses a custom path that only appears in `robots.txt`. A third website publishes an index pointing to several product and documentation sitemaps.

Finding a sitemap is a distinct engineering problem from extracting the URLs inside one. A reliable finder must discover candidate endpoints, reject irrelevant responses, classify valid XML roots and report uncertainty when a scan cannot finish.

This guide focuses on discovery and diagnostics. It deliberately reuses the XML parser from [Guide 04: How to Extract Website URLs Using XML Sitemaps](./xml-sitemap-extraction.md), which covers recursive index expansion and page extraction. For an interactive alternative, try the [Knogents XML sitemap finder and checker](https://knogents.com/sitemap-finder).

## 1. What a sitemap finder should return

A discovery result is an inventory of sitemap endpoints, not an inventory of all pages on a website. Distinguish the following:

| Output field | Meaning |
|---|---|
| Endpoint | The candidate XML sitemap URL that was successfully parsed |
| Discovery source | Explicit user input, robots declaration or common endpoint |
| Kind | A page URL set or an index of other sitemaps |
| Entry count | Direct entries in this file, not total unique website pages |
| Issues | Failed requests, rejected locations and invalid documents |
| Truncated | Whether the request budget prevented remaining probes |

These distinctions matter for SEO reporting and AI ingestion. Finding an index containing 10 child sitemap entries does not establish that the site contains only 10 pages. Likewise, discovering an endpoint is not proof of indexability, crawl permission, canonical correctness, or search engine indexing.

## 2. Discover candidates in a predictable order

A practical finder first respects a user-supplied sitemap URL when explicitly designated as such, then reads the approved origin's `/robots.txt` declarations, and finally probes a small list of common paths. The reference fetches robots.txt once before probing candidates, even when an explicit endpoint was supplied. It preserves candidate priority while deduplicating URLs.

| Candidate | Typical use |
|---|---|
| `/robots.txt` | Advertised `Sitemap:` locations |
| `/sitemap.xml` | Common sitemap or sitemap-index endpoint |
| `/sitemap_index.xml` | Common SEO plugin convention |
| `/wp-sitemap.xml` | WordPress core convention |
| `/sitemap.xml.gz` | Possible compressed sitemap endpoint |

These are discovery heuristics, not guaranteed paths. A site may have a custom sitemap, no sitemap at all, or an authorized external sitemap host. The example deliberately supports only the approved HTTPS origin; legitimate cross-origin cases need a separately verified allowlist and ownership policy.

Google's [sitemap submission documentation](https://developers.google.com/search/docs/crawling-indexing/sitemaps/build-sitemap) describes declaring sitemap locations in robots.txt. The [Sitemaps protocol](https://www.sitemaps.org/protocol.html) defines the XML format. A `Sitemap:` line is not a directive granting permission to crawl every listed resource; a crawler must separately enforce access and robots policy.

## 3. Discovery architecture

```mermaid
flowchart TD
    A[Approved HTTPS URL] --> B[Normalize origin]
    B --> C[Read robots.txt]
    C --> D[Collect explicit and declared candidates]
    D --> E[Add common paths and deduplicate]
    E --> F[Bounded probe queue]
    F --> G{Response and XML root valid?}
    G -->|Yes| H[Record endpoint and type]
    G -->|No| I[Record issue or expected miss]
    H --> J[Discovery report]
    I --> J
    J --> K[Optional Guide 04 extraction]
    K --> L[Unique page URLs for SEO or RAG]
```

A network fetcher should be a replaceable dependency, not embedded in the discovery algorithm. That allows us to simulate custom sitemap paths, timeouts and invalid XML without making uncontrolled requests to external websites.

## 4. TypeScript reference implementation

This example uses Node.js 22, TypeScript and the actual namespace-aware `parseSitemap` function in [Guide 04](./xml-sitemap-extraction.md). Copy the first TypeScript block from that guide into `sitemap.ts`, and save the following block as `finder.ts` in the same example directory. Install `@xmldom/xmldom` and TypeScript when reproducing the example. Review current dependency advisories before deploying.

The loader receives an approved URL and returns a numeric status plus a decoded body. Its contract requires network authorization, redirect validation, deadlines, and byte limits at the transport layer. The discovery routine enforces an additional decoded-body budget but does not implement transport controls itself.

```typescript
import { parseSitemap } from './sitemap';
export type Response = { status: number; body: string };
// Adapter must enforce network policy, timeout, decompression and byte limits.
export type Load = (url: string) => Promise<Response>;
const defaults = ['/sitemap.xml', '/sitemap_index.xml', '/wp-sitemap.xml', '/sitemap.xml.gz'];
type Result = { url: string; kind: 'urlset' | 'index'; via: string; entries: number };
type Issue = { url: string; reason: string };
function approved(raw: string, origin: string): string {
  const u = new URL(raw);
  if (u.protocol !== 'https:' || u.origin !== origin || u.username || u.password || u.hash) {
    throw Error('Outside approved HTTPS origin');
  }
  return u.href;
}
export async function findSitemaps(input: string, load: Load, options: {
  maxProbes?: number; maxBytes?: number; explicitSitemap?: boolean;
} = {}) {
  const root = new URL(input);
  const origin = root.origin;
  approved(root.href, origin);
  const { maxProbes = 12, maxBytes = 2_000_000, explicitSitemap = false } = options;
  for (const n of [maxProbes, maxBytes]) if (!Number.isSafeInteger(n) || n < 1) throw Error('Invalid budget');
  const found: Result[] = [], issues: Issue[] = [];
  const candidates = new Map<string, string>();
  const robotsUrl = origin + '/robots.txt';
  let requests = 0, truncated = false;
  function add(raw: string, via: string) {
    try { const url = approved(raw, origin); if (!candidates.has(url)) candidates.set(url, via); }
    catch { issues.push({ url: raw, reason: 'Rejected location' }); }
  }
  if (explicitSitemap) add(root.href, 'explicit');
  async function request(url: string) {
    requests++;
    const r = await load(url);
    if (new TextEncoder().encode(r.body).length > maxBytes) throw Error('Response byte budget exceeded');
    return r;
  }
  try {
    const r = await request(robotsUrl);
    if (r.status === 200) {
      for (const line of r.body.split(/\r?\n/)) {
        const m = /^\s*sitemap\s*:\s*(.*?)\s*$/i.exec(line.replace(/#.*$/, ''));
        if (m?.[1]) add(m[1], 'robots.txt');
      }
    } else if (r.status !== 404 && r.status !== 410) issues.push({url:robotsUrl,reason:`HTTP ${r.status}`});
  } catch (e) { issues.push({url:robotsUrl,reason:String(e)}); }
  for (const path of defaults) add(origin + path, 'common path');
  for (const [url, via] of candidates) {
    if (requests >= maxProbes) { truncated = true; break; }
    try {
      const r = await request(url);
      if (r.status !== 200) {
        if (via !== 'common path' || ![404,410].includes(r.status)) issues.push({url,reason:`HTTP ${r.status}`});
        continue;
      }
      const parsed = parseSitemap(r.body, maxBytes);
      found.push({url, via, kind:parsed.index ? 'index' : 'urlset', entries:parsed.entries.length});
    } catch (e) { issues.push({url,reason:String(e)}); }
  }
  return { found, issues, requests, truncated,
    status: found.length ? 'found' : (truncated || issues.length ? 'inconclusive' : 'not-found-in-tested-paths') };
}
```

### Design choices

- Absolute HTTPS URLs are accepted only within the original approved origin; credentials and fragments are rejected. This is an application security restriction, not a universal sitemap standard. It is not sufficient SSRF protection.
- The request budget includes the robots.txt fetch. Default limits are deliberately smaller than broad web crawling quotas. A production implementation should also bound overall duration, candidate count, response metadata and aggregate downloaded bytes.
- A 404 or 410 at a guessed common path is an expected miss. The same status at an advertised or explicit location is useful diagnostic information. HTML returned with status 200 is not accepted as an XML sitemap.
- XML parsing and root classification reuse Guide 04. A successfully parsed document is a candidate sitemap, not a full schema validation or validation of all listed URL locations. Guide 04 enforces additional URL and traversal rules during extraction.
- `found` can coexist with issues or truncation. A scan that finds one valid sitemap and fails to inspect another still has useful partial results. Never report it as exhaustive.
- A `.gz` suffix does not prove that a response body is compressed. The adapter must supply safely decoded text regardless of how the server transports it; the example does not decompress data itself.

## 5. Test discovery without a live network

Save the following block as `finder.test.cjs`. It uses the real parser from Guide 04 with synthetic HTTP responses. The fixture loader is intentionally not a production HTTP client.

```javascript
const assert = require('node:assert/strict');
const { findSitemaps } = require('./finder.js');
const o='https://example.com', ns='http://www.sitemaps.org/schemas/sitemap/0.9';
const set=`<urlset xmlns="${ns}"><url><loc>${o}/docs</loc></url></urlset>`;
const index=`<sitemapindex xmlns="${ns}"><sitemap><loc>${o}/child.xml</loc></sitemap></sitemapindex>`;
const ok=body=>({status:200,body});
const fixture=(entries,calls=[])=>async u=>{calls.push(u); const x=entries[u]; if(x instanceof Error)throw x; return x??{status:404,body:''};};
let n=0;
async function check(name,f){await f();n++;console.log('PASS',name);}
(async()=>{
 await check('custom robots declaration',async()=>{const r=await findSitemaps(o,fixture({[o+'/robots.txt']:ok(`User-agent: *\nSitemap: ${o}/custom.xml`),[o+'/custom.xml']:ok(set)}));assert.equal(r.found[0].via,'robots.txt');assert.equal(r.found[0].kind,'urlset');});
 await check('fallback and index classification',async()=>{const r=await findSitemaps(o,fixture({[o+'/sitemap.xml']:ok(index)}));assert.equal(r.found[0].kind,'index');assert.equal(r.found[0].entries,1);});
 await check('dedup and priority',async()=>{const calls=[];await findSitemaps(o,fixture({[o+'/robots.txt']:ok(`SITEMAP: ${o}/sitemap.xml\nSitemap: ${o}/sitemap.xml`)},calls));assert.equal(calls.filter(x=>x===o+'/sitemap.xml').length,1);});
 await check('explicit endpoint first',async()=>{const calls=[];const r=await findSitemaps(o+'/custom',fixture({[o+'/custom']:ok(set)},calls),{explicitSitemap:true});assert.equal(calls[1],o+'/custom');assert.equal(r.found[0].via,'explicit');});
 await check('HTML soft 404 is not XML',async()=>{const r=await findSitemaps(o,fixture({[o+'/sitemap.xml']:ok('<html><body>Not found</body></html>')}));assert.equal(r.found.length,0);assert.equal(r.status,'inconclusive');});
 await check('off-origin declaration not fetched',async()=>{const calls=[];const r=await findSitemaps(o,fixture({[o+'/robots.txt']:ok('Sitemap: https://other.example/sitemap.xml')},calls));assert.equal(r.issues.length,1);assert.ok(calls.every(x=>x.startsWith(o+'/')));});
 await check('missing common paths are not failure',async()=>{const r=await findSitemaps(o,fixture({}));assert.equal(r.status,'not-found-in-tested-paths');});
 await check('robots failure still probes defaults',async()=>{const r=await findSitemaps(o,fixture({[o+'/robots.txt']:Error('timeout'),[o+'/wp-sitemap.xml']:ok(set)}));assert.equal(r.status,'found');assert.equal(r.issues.length,1);});
 await check('request budget includes robots',async()=>{const r=await findSitemaps(o,fixture({}),{maxProbes:2});assert.equal(r.requests,2);assert.equal(r.truncated,true);});
 await check('byte budget',async()=>{const r=await findSitemaps(o,fixture({[o+'/sitemap.xml']:ok(set)}),{maxBytes:20});assert.equal(r.found.length,0);assert.match(r.issues[0].reason,/byte budget/);});
 await check('reject non-HTTPS input',async()=>{await assert.rejects(findSitemaps('http://example.com',fixture({})));});
 await check('reject credentials',async()=>{await assert.rejects(findSitemaps('https://u:p@example.com',fixture({})));});
 await check('invalid XML not accepted',async()=>{const r=await findSitemaps(o,fixture({[o+'/sitemap.xml']:ok(`<urlset xmlns="${ns}"><url></urlset>`)}));assert.equal(r.found.length,0);});
 await check('declared missing sitemap reported',async()=>{const r=await findSitemaps(o,fixture({[o+'/robots.txt']:ok(`Sitemap: ${o}/missing.xml`)}));assert.equal(r.issues.length,1);});
 await check('gzip adapter returns decoded XML',async()=>{const r=await findSitemaps(o,fixture({[o+'/sitemap.xml.gz']:ok(set)}));assert.equal(r.found[0].url,o+'/sitemap.xml.gz');});
 console.log(`${n} checks passed`);
})().catch(e=>{console.error(e);process.exitCode=1;});
```

Run the example in the directory containing `sitemap.ts`, `finder.ts` and `finder.test.cjs`:

```bash
npm init -y
npm install @xmldom/xmldom
npm install -D typescript
npx tsc --strict --target ES2022 --module commonjs sitemap.ts finder.ts
node finder.test.cjs
```

Observed results: all 15 fixture checks passed with Node.js 22.16.0 and TypeScript 5.8.3, using the installed `@xmldom/xmldom` dependency. The fixtures verify discovery ordering, parser integration, request budgets, rejected locations and error classification. They do not verify actual HTTP responses from remote sites.

## 6. Example discovery report and UX

Suppose an approved website returns a valid sitemap index at `/sitemap.xml` with three child entries, and another declared sitemap at `/docs-map.xml` with 25 page entries. A useful report would look like this (illustrative):

| Endpoint | Discovered via | Kind | Direct entries |
|---|---|---|---:|
| `https://example.com/docs-map.xml` | robots.txt | urlset | 25 |
| `https://example.com/sitemap.xml` | Common path | index | 3 |

Do not label this as 28 website pages. Expand both endpoints and deduplicate their page locations to compute the real observed inventory. Show warnings for rejected candidates and inaccessible indexes; make incomplete scans visible. Avoid echoing untrusted URLs, XML or error text into HTML without escaping.

A public-facing tool can expose three result states:

| Status | Suggested UI copy |
|---|---|
| `found` | Sitemap endpoint found. Review scan warnings, if any. |
| `inconclusive` | No valid sitemap confirmed; some checks could not be completed. |
| `not-found-in-tested-paths` | No sitemap found at the tested locations. A custom location may exist. |

Normalize bare domains to HTTPS at the UI boundary only after validating input. Make explicit sitemap mode a separate option instead of guessing whether arbitrary paths represent a file or a content page. The reference deliberately requires an absolute HTTPS input. A production interface should also clarify whether a provided page URL means scan its origin or inspect that exact path.

## 7. Connecting discovery to URL extraction and AI ingestion

Use each discovered endpoint as a seed for the Guide 04 extractor, with a shared global request and URL budget. Deduplicate across seeds. Keep discovery evidence and extraction evidence distinct so users can see which XML file contributed each page. Per-seed limits alone do not constrain the total work when many endpoints are found.

For technical SEO reporting, add separate page checks for redirects, canonical hints, robots exclusions, noindex and HTTP status. XML discovery does not prove that Google has indexed the pages. A sitemap submission is a hint rather than a guarantee; see [Google's sitemap overview](https://developers.google.com/search/docs/crawling-indexing/sitemaps/overview).

For a RAG system, choose a relevance-based allowlist from the discovered pages: support articles, documentation and policies are often useful; account pages, login forms and duplicate archives generally are not. Permission and content sensitivity take precedence over any heuristic. Then apply [website RAG ingestion](./website-rag-chatbot.md) and [incremental website synchronization](./website-data-auto-sync.md) so the resulting knowledge base stays maintainable.

## 8. Network safety for a public sitemap checker

A sitemap finder that accepts arbitrary input is an outbound network client. Without proper controls, it can be abused as a request proxy. A same-origin string comparison does not guarantee that the destination is safe.

A production deployment needs all of the following, implemented and independently tested at the network boundary:

- Validate the initial destination and every redirect. Enforce allowed schemes and ports; disable automatic redirects unless each hop is vetted.
- Resolve and reject private, loopback, link-local and other non-public destinations, including IPv6 and IPv4-mapped forms. Enforce the checked address at connection time and use egress controls to mitigate DNS rebinding. Do not expose internal network access to a public tool.
- Apply per-request and whole-job timeouts, connection limits and compressed/uncompressed byte limits. Abort streaming reads when budgets are exceeded rather than allocating arbitrarily large strings first.
- Use a maintained XML parser with DTD and external entity handling disabled or rejected. The Guide 04 parser rejects DTD/entity declarations and bounds decoded input; review parser advisories and add adversarial fixtures.
- Apply caller quotas and per-origin crawl controls. Respect site permissions, relevant robots policy and server retry instructions. Do not send user cookies or credentials to arbitrary domains.
- Sanitize logs and errors to avoid exposing internal network details. Avoid storing raw untrusted content unnecessarily.

The provided loader interface is a test seam, not a hardened networking implementation. Do not connect it directly to unrestricted `fetch()` on a public server.

## 9. Evaluate discovery independently of extraction

Prepare a known test corpus with site-owner-approved origins and expected sitemap endpoints. Include common paths, nonstandard declared paths, an index, a malformed response, missing sitemaps and intentionally incomplete scans.

| Metric | Definition |
|---|---|
| Endpoint precision | Correct discovered endpoints / all reported endpoints |
| Endpoint recall | Correct discovered endpoints / known expected endpoints |
| False-positive rate | Non-sitemap responses incorrectly accepted |
| Partial-scan rate | Scans with unresolved issues or exhausted budget |
| Request cost | Total HTTP requests per origin, including robots and redirects in production |
| Discovery latency | End-to-end scan duration under the same resource limits |

A fixture suite establishes behavior for the tested inputs. It does not establish internet-wide recall. Compare results against the known corpus before advertising coverage or speed improvements.

## 10. Frequently asked questions

**Can a sitemap finder locate every sitemap on a domain?** No. Unadvertised custom paths may not be discoverable without additional owner-provided information. A bounded tool should avoid claiming exhaustive results.

**Why does a sitemap URL open as HTML?** Some websites return branded error pages, login forms, or fallback routes with a successful HTTP status. Validate XML structure instead of trusting the status or filename.

**Can I discover sitemap indexes without downloading the entire site?** Yes. Discovery only probes the candidate sitemap files and robots.txt. Downloading child sitemaps and website pages is a separate, budgeted operation.

**Is sitemap discovery the same as an SEO audit?** No. Discovery can identify inputs for an audit, but actual page status, canonicalization, access controls and search engine indexing require separate evidence.

**Can sitemap discovery help train an AI chatbot?** It can provide candidate public source URLs. Content extraction, authorization, relevance filtering, chunking and freshness controls still determine the quality of the resulting knowledge base. See the [Knogents website chatbot training guide](https://knogents.com/blog/how-to-train-ai-chatbot-on-website-data).

## Conclusion

A useful sitemap finder is not just a request to `/sitemap.xml`. It is a bounded discovery process with candidate prioritization, XML validation, explicit failure reporting and safe transport boundaries. Keep endpoint discovery separate from index expansion and page crawling.

The [Knogents sitemap finder](https://knogents.com/sitemap-finder) provides a browser-based workflow for sitemap discovery and URL inventories. Teams that want to connect the discovered content to an AI knowledge base can also explore the [Knogents RAG chatbot platform](https://knogents.com/rag-chatbot). The implementation in this guide is independent educational code, not a reproduction of the Knogents production tool.

**Scope of verification:** Strict TypeScript compilation and offline fixture tests passed. Live networking, redirect handling, DNS validation, gzip decompression, whole-site crawling and SEO indexability checks are not implemented or tested here. The actual XML parser from Guide 04 is required to reproduce this example.
