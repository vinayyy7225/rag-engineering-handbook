# How to Build an Embeddable AI Chatbot Widget with JavaScript

*By Knogents Team · Reference implementation · Browser integration and RAG deployment*

An embeddable AI chatbot is more than a floating button. It is a small distributed application that runs on websites you do not control, accepts untrusted visitor input, and connects to a backend that may retrieve business information or invoke tools. The hard parts are isolation, installation, state management, and reliability—not drawing the chat bubble.

This guide builds a framework-independent JavaScript loader for a dedicated cross-origin iframe. It covers lazy mounting, a narrow message protocol, cleanup, accessibility, failure handling and the boundary between public bot configuration and private authorization. The sample is an independent demonstration, not the production Knogents embed script.

If you only need to install a managed chatbot, the [Knogents HTML website chatbot integration](https://knogents.com/integrations/html-website-chatbot) explains the supported installation options. The rest of this guide is for engineers implementing their own loader.

## 1. Decide how much of the host page to trust

A script included with a `script` element executes with the privileges of the host document. Loading it from a different domain does not isolate it. Conversely, an iframe on a separate origin gives the UI its own document, CSS, and browser security context. The initial loader still needs to be trusted by the host.

| Approach | Benefit | Main trade-off |
| --- | --- | --- |
| Direct DOM injection | Flexible host integration | CSS collisions and full host script privileges |
| Shadow DOM | Style encapsulation | Not an authorization or JavaScript security boundary |
| Cross-origin iframe | Separate origin and independent deployment | CSP, sizing and communication need explicit design |
| Direct iframe without loader | Small integration surface | Less control over floating launcher and lifecycle |

For an externally distributed widget, a small host loader and a dedicated UI origin are a useful default. Use a separate origin that does not host administrative sessions or sensitive applications. Never place secret API keys in the script URL, a public data attribute, or the iframe query string.

## 2. Architecture and trust boundaries

```mermaid
flowchart LR
    H[Merchant website] --> L[Small trusted loader]
    L --> F[Dedicated cross-origin iframe]
    F --> A[Widget backend]
    A --> P[Server-side bot and session policy]
    P --> R[Authorized RAG retrieval]
    R --> M[Language model]
    M --> V[Response validation]
    V --> F
    F -. Ready or close only .-> L
```

The loader controls visibility; the frame owns conversation state. The backend authenticates or scopes the visitor, determines the permitted bot and retrieves evidence. Model credentials and private data remain on the server. The message channel carries only UI events, not customer messages, access tokens or tool commands.

A public bot ID is a routing identifier. For a public chatbot, expose only a deliberately published knowledge subset. For an authenticated support assistant, exchange a short-lived credential issued for the visitor, bot and permitted capabilities through a reviewed authentication flow. Do not rely on the iframe URL, CORS, origin allowlists or a claimed tenant in JSON as proof of authorization. Origin checks help constrain browser integrations but do not authenticate arbitrary HTTP clients.

For retrieval isolation, see [Multi-tenant RAG architecture](./multi-tenant-rag-architecture.md). For the customer support routing layer, see [AI customer support chatbot architecture](./ai-customer-support-chatbot.md).

## 3. Define a deliberately small iframe protocol

This example accepts two messages from the iframe: `ready` and `close`. The host accepts them only when the sender's origin and window match the mounted iframe and the payload has the expected shape. A ready message means the embedded application has initialized its UI; an iframe load event alone is not proof of readiness.

| Event | Sender | Effect |
| --- | --- | --- |
| ready | Embedded UI | Clear initialization timeout |
| close | Embedded UI | Hide panel and return focus to launcher |
| Other or malformed | Any | Ignore |

The iframe is sandboxed with scripts and its own origin enabled so the parent can validate the sender origin. This combination is only appropriate when the frame is genuinely isolated from the host; do not use it for a same-origin frame. Control frame redirects and never serve a host-origin page inside this sandbox. Grant additional permissions only if your actual feature requires them.

## 4. Reference JavaScript loader

Save the following as `widget.mjs`. It uses standard browser APIs and accepts injected host/document objects to make lifecycle logic testable without a browser. The script must run after the host document body exists.

```javascript
const CHANNEL = 'knogents-demo-widget:v1';

export function widgetConfig(frameUrl, botId, parentOrigin) {
  const url = new URL(frameUrl);
  if (url.protocol !== 'https:' || url.username || url.password ||
      url.origin === parentOrigin || url.hash || url.search) {
    throw new Error('Use a dedicated HTTPS widget URL without query or fragment');
  }
  if (typeof botId !== 'string' || !/^[A-Za-z0-9_-]{1,80}$/.test(botId)) {
    throw new Error('Invalid public bot ID');
  }
  url.searchParams.set('bot', botId);
  return { url: url.href, origin: url.origin };
}

export function frameMessage(event, frameWindow, origin) {
  if (!frameWindow || event.source !== frameWindow || event.origin !== origin) return null;
  const data = event.data;
  if (!data || typeof data !== 'object' || Array.isArray(data) ||
      Object.keys(data).length !== 2 || data.channel !== CHANNEL) return null;
  return data.type === 'ready' || data.type === 'close' ? data.type : null;
}

export function mountWidget({ frameUrl, botId, host = window, doc = document }) {
  const config = widgetConfig(frameUrl, botId, host.location.origin);
  const id = 'demo-chat-widget';
  if (doc.getElementById(id)) throw new Error('Widget already mounted');
  const root = doc.createElement('div');
  root.id = id;
  const launcher = doc.createElement('button');
  launcher.type = 'button';
  launcher.textContent = 'Open AI chat';
  launcher.setAttribute('aria-expanded', 'false');
  launcher.setAttribute('aria-controls', `${id}-panel`);
  const panel = doc.createElement('section');
  panel.id = `${id}-panel`;
  panel.setAttribute('aria-label', 'AI support chat');
  panel.hidden = true;
  const close = doc.createElement('button');
  close.type = 'button';
  close.textContent = 'Close chat';
  const status = doc.createElement('p');
  status.setAttribute('role', 'status');
  panel.append(close, status);
  root.append(launcher, panel);
  let frame = null;
  let timer = null;
  let disposed = false;

  function clearTimer() {
    if (timer !== null) host.clearTimeout(timer);
    timer = null;
  }
  function hide() {
    if (panel.hidden) return;
    panel.hidden = true;
    launcher.setAttribute('aria-expanded', 'false');
    launcher.focus();
  }
  function open() {
    if (disposed) return;
    panel.hidden = false;
    launcher.setAttribute('aria-expanded', 'true');
    close.focus();
    if (frame) return;
    status.textContent = 'Loading chat…';
    frame = doc.createElement('iframe');
    frame.title = 'AI chatbot';
    frame.setAttribute('sandbox', 'allow-scripts allow-same-origin');
    frame.referrerPolicy = 'no-referrer';
    const current = frame;
    // Start the timeout before inserting the frame. Do not treat load as readiness.
    timer = host.setTimeout(() => {
      if (frame !== current) return;
      current.remove();
      frame = null;
      timer = null;
      status.textContent = 'Chat unavailable. Close and reopen to retry.';
    }, 10000);
    frame.src = config.url;
    panel.append(frame);
  }
  function onMessage(event) {
    const type = frameMessage(event, frame?.contentWindow, config.origin);
    if (type === 'ready') {
      clearTimer();
      status.textContent = '';
    } else if (type === 'close') hide();
  }
  function onKey(event) {
    if (event.key === 'Escape' && !panel.hidden && root.contains(doc.activeElement)) hide();
  }
  function toggle() { if (panel.hidden) open(); else hide(); }
  launcher.addEventListener('click', toggle);
  close.addEventListener('click', hide);
  host.addEventListener('message', onMessage);
  root.addEventListener('keydown', onKey);
  doc.body.append(root);
  return {
    open,
    close: hide,
    destroy() {
      if (disposed) return;
      disposed = true;
      clearTimer();
      launcher.removeEventListener('click', toggle);
      close.removeEventListener('click', hide);
      host.removeEventListener('message', onMessage);
      root.removeEventListener('keydown', onKey);
      root.remove();
      frame = null;
    }
  };
}
```

The frame URL is deployment configuration, not an arbitrary visitor-supplied URL. A production loader should pin the expected UI origin in its configuration and avoid following arbitrary frame redirects. There is intentionally no general-purpose messaging bridge or command execution mechanism.

## 5. Add the launcher to a website

Host the loader, stylesheet and initialization module on trusted static infrastructure. The following files illustrate a self-hosted integration. The domains and bot ID are placeholders, not Knogents endpoints. Serve the host page over HTTPS on an origin other than the iframe origin.

```html
<link rel="stylesheet" href="/widget.css">
<script type="module" src="/start-widget.mjs"></script>
```

```javascript
// start-widget.mjs
import { mountWidget } from './widget.mjs';
const widget = mountWidget({
  frameUrl: 'https://chat.example.net/widget',
  botId: 'demo_bot'
});
// For SPA teardown, call widget.destroy() from your route/component cleanup.
```

```css
#demo-chat-widget {
  position: fixed;
  inset-inline-end: max(1rem, env(safe-area-inset-right));
  bottom: max(1rem, env(safe-area-inset-bottom));
  z-index: 1000;
  display: flex;
  flex-direction: column-reverse;
  align-items: flex-end;
  gap: .5rem;
  font: 16px system-ui, sans-serif;
}
#demo-chat-widget-panel {
  width: min(25rem, calc(100vw - 2rem));
  background: white;
  color: #17202a;
  border: 1px solid #aeb6bf;
  border-radius: .75rem;
  padding: .5rem;
  box-sizing: border-box;
  box-shadow: 0 8px 30px #0002;
}
#demo-chat-widget-panel[hidden] { display: none; }
#demo-chat-widget iframe {
  display: block;
  width: 100%;
  height: min(30rem, 60vh);
  border: 0;
}
#demo-chat-widget button { min-height: 44px; cursor: pointer; }
```

The stylesheet is a starting point, not a guarantee against all merchant CSS. Avoid globally scoped selectors such as `button { ... }`. The widget is non-modal: it should not trap focus or block the entire page. A modal fullscreen variant needs its own focus management, background inertness, and escape handling.

### Embedded application readiness

The frame server should derive `allowedParentOrigin` from the bot's registered installation configuration, not from arbitrary query parameters or untrusted referrer data. Once the embedded application has actually mounted, it can notify the host. A dedicated close button or Escape handler in the frame can send the close event. Keyboard events inside an iframe do not bubble into the parent document.

```javascript
// On the iframe's dedicated origin, after application initialization.
// allowedParentOrigin must be supplied by validated server configuration.
function attachFrameControls(allowedParentOrigin, closeButton) {
  const notify = type => window.parent.postMessage(
    { channel: 'knogents-demo-widget:v1', type },
    allowedParentOrigin
  );
  const close = () => notify('close');
  const onKey = event => { if (event.key === 'Escape') close(); };
  closeButton.addEventListener('click', close);
  document.addEventListener('keydown', onKey);
  notify('ready');
  return () => {
    closeButton.removeEventListener('click', close);
    document.removeEventListener('keydown', onKey);
  };
}
```

Do not replace the exact target origin with a wildcard. See the [MDN postMessage documentation](https://developer.mozilla.org/en-US/docs/Web/API/Window/postMessage) for the underlying browser rules.

## 6. Protect the backend and frame separately

A merchant's CSP can permit the widget frame through `frame-src`, while the widget server's own response can restrict which merchant origins are allowed to embed it with `frame-ancestors`. These directives have different purposes. The latter must be delivered as an HTTP response header. Avoid loosening an existing CSP or adding `unsafe-inline` simply to make a widget load.

Illustrative host header (merge with the actual site's policy):

```http
Content-Security-Policy: default-src 'self'; script-src 'self'; style-src 'self'; frame-src https://chat.example.net
```

Illustrative iframe response header:

```http
Content-Security-Policy: default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors https://shop.example.com; object-src 'none'; base-uri 'none'
```

Serve the frame API on its own origin where practical. The backend should apply quotas, per-bot abuse controls, request size limits and source-level permissions independently of browser policy. Public bot IDs can be copied, so treat public chat as an abuse-prone endpoint. For private sessions, design for browsers that partition or block third-party cookies; do not assume embedded storage works like a first-party login.

Render responses as text or a reviewed, sanitized Markdown subset. Disable raw HTML by default. A model response should never become a script, iframe URL or arbitrary navigation target. Links should be derived from authorized source metadata and validated before display. See [Prompt injection defenses](./rag-prompt-injection-prevention.md) for the server-side model and tool boundary.

## 7. Reproducible local tests

Save the next block as `widget.test.mjs` next to the loader. Run `node --test widget.test.mjs` using Node.js 22 or a compatible recent version. No dependency installation or API key is needed.

```javascript
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { widgetConfig, frameMessage, mountWidget } from './widget.mjs';
const origin = 'https://chat.example.net';
const parent = 'https://shop.example.com';
const url = `${origin}/widget`;
const source = {};
const msg = (type = 'ready', patch = {}) => ({ origin, source, data: {channel:'knogents-demo-widget:v1', type}, ...patch });
test('public ID encoded in fixed URL', () => assert.equal(widgetConfig(url,'bot_1',parent).url,`${url}?bot=bot_1`));
for (const [name,bad] of Object.entries({ http:'http://chat.example.net/widget', sameOrigin:`${parent}/widget`, credentials:'https://u:p@chat.example.net/widget', query:`${url}?x=1`, fragment:`${url}#x`, javascript:'javascript:alert(1)' })) {
  test(`reject ${name}`, () => assert.throws(() => widgetConfig(bad,'bot',parent)));
}
test('reject invalid public ID', () => assert.throws(() => widgetConfig(url,'../x',parent)));
test('accept ready', () => assert.equal(frameMessage(msg(),source,origin),'ready'));
test('accept close', () => assert.equal(frameMessage(msg('close'),source,origin),'close'));
for (const [name,event] of Object.entries({ wrongOrigin:msg('ready',{origin:parent}), wrongWindow:msg('ready',{source:{}}), wrongType:msg('navigate'), nullData:msg('ready',{data:null}), extraField:msg('ready',{data:{channel:'knogents-demo-widget:v1',type:'ready',url:'https://example.org'}}), array:msg('ready',{data:[]}) })) {
  test(`reject ${name}`, () => assert.equal(frameMessage(event,source,origin),null));
}
test('no mounted frame means no message accepted', () => assert.equal(frameMessage(msg('ready',{source:null}),null,origin),null));
// Small deterministic DOM fixture. It does not emulate browser security.
class Element {
  constructor(tag,doc) { this.tag=tag; this.doc=doc; this.children=[]; this.attrs={}; this.listeners=new Map(); this.hidden=false; this.textContent=''; if(tag==='iframe') this.contentWindow={}; }
  append(...items) { for(const item of items){item.parent=this;this.children.push(item);} }
  remove(){if(this.parent)this.parent.children=this.parent.children.filter(x=>x!==this);}
  setAttribute(k,v){this.attrs[k]=v;}
  addEventListener(k,v){this.listeners.set(k,v);}
  removeEventListener(k){this.listeners.delete(k);}
  focus(){this.doc.activeElement=this;}
  contains(el){return el===this||this.children.some(x=>x.contains(el));}
}
function fixture(){
  const doc={activeElement:null,createElement(tag){return new Element(tag,this);},getElementById(id){const find=e=>e.id===id?e:e.children.map(find).find(Boolean);return find(this.body);}};
  doc.body=doc.createElement('body');
  const listeners=new Map(), timers=new Map(); let n=0;
  const host={location:{origin:parent},addEventListener:(k,v)=>listeners.set(k,v),removeEventListener:k=>listeners.delete(k),setTimeout(fn){timers.set(++n,fn);return n;},clearTimeout:k=>timers.delete(k)};
  const mount=()=>mountWidget({frameUrl:url,botId:'bot',host,doc});
  const api=mount(), root=doc.body.children[0], [launcher,panel]=root.children;
  return {doc,host,api,mount,root,launcher,panel,listeners,timers};
}
test('lazy mount, focus and repeat open',()=>{const f=fixture();assert.equal(f.panel.children.length,2);f.api.open();assert.equal(f.panel.children.length,3);assert.equal(f.doc.activeElement,f.panel.children[0]);f.api.open();assert.equal(f.panel.children.length,3);});
test('valid ready cancels timeout; wrong window does not',()=>{const f=fixture();f.api.open();f.listeners.get('message')(msg());assert.equal(f.timers.size,1);f.listeners.get('message')(msg('ready',{source:f.panel.children[2].contentWindow}));assert.equal(f.timers.size,0);assert.equal(f.panel.children[1].textContent,'');});
test('valid close restores focus',()=>{const f=fixture();f.api.open();f.listeners.get('message')(msg('close',{source:f.panel.children[2].contentWindow}));assert.equal(f.panel.hidden,true);assert.equal(f.doc.activeElement,f.launcher);});
test('timeout removes frame and next open retries',()=>{const f=fixture();f.api.open();const [key,fn]=[...f.timers][0];f.timers.delete(key);fn();assert.equal(f.panel.children.length,2);f.api.close();f.api.open();assert.equal(f.panel.children.length,3);});
test('duplicate mount rejected',()=>{const f=fixture();assert.throws(f.mount);});
test('destroy cleans listeners, timer and root',()=>{const f=fixture();f.api.open();f.api.destroy();f.api.destroy();f.api.open();assert.equal(f.doc.body.children.length,0);assert.equal(f.listeners.size,0);assert.equal(f.timers.size,0);});
```

Expected result: 23 tests pass. These tests cover pure URL/message validation and lifecycle behavior through a deterministic fake DOM. They are not a substitute for testing browser-enforced CSP, sandboxing, cross-origin navigation, accessibility or network behavior.

## 8. Browser acceptance and operational monitoring

Before releasing a real embed script, test at least two separate HTTPS origins and a merchant with restrictive CSP. Include Chrome, Firefox and Safari on desktop and mobile. Run with blocked third-party cookies, narrow viewports, a failed frame request and repeated SPA route changes.

| Scenario | Acceptance criterion |
| --- | --- |
| Merchant blocks frame | Loading status times out; page remains usable |
| Frame opens successfully | Ready clears status; focus starts at close control |
| Cross-origin unrelated frame sends event | Parent ignores event |
| Visitor closes via keyboard | Launcher receives focus |
| Multiple route transitions | No duplicate widget or dangling listeners |
| Narrow mobile screen | Widget does not cover critical purchase controls |
| Private bot requested by anonymous visitor | Backend denies private data retrieval |
| Browser privacy restrictions | Authentication fails safely or uses supported alternative |

Measure loader transfer size, long tasks, time to usable chat, timeout rate, API latency and layout shifts on the actual merchant page. Lazy mounting avoids the initial iframe request, but does not prove zero impact on Core Web Vitals. Compare against a baseline without the widget and record device/network conditions. Never include visitor chat text, tokens or complete customer records in generic analytics.

Use versioned assets and an explicit rollback strategy. The script runs on third-party websites, so compatibility is part of the release contract. Stable URLs can redirect to a pinned release or be managed through a controlled rollout, depending on the integration model. Subresource integrity is useful when immutable script versions and the required cross-origin configuration are available.

## 9. FAQs

**Can an iframe make a chatbot fully secure?** No. It constrains browser interaction, not retrieval permissions or model behavior. The server still needs authentication, authorization, and abuse controls.

**Should every website use a floating widget?** No. An inline support page may be preferable on checkout-heavy or accessibility-sensitive sites. Test placement on real pages before choosing a default.

**Does hiding the panel destroy the conversation?** Not in this sample. It preserves the frame during close and removes it during destroy. Decide whether that matches your privacy policy and session lifecycle.

**Can the sample connect directly to an LLM?** The browser must not hold provider credentials. Implement a backend adapter with scoped retrieval and response validation instead.

## 10. Further reading

For deployment and placement decisions, see [Knogents website chatbot best practices](https://knogents.com/articles/website-chatbot-best-practices). For a managed alternative to building the whole pipeline, explore the [Knogents RAG chatbot platform](https://knogents.com/rag-chatbot).

Related engineering guides:

- [Building a RAG chatbot using website data](./website-rag-chatbot.md)
- [Building an AI chatbot knowledge base](./ai-chatbot-knowledge-base.md)
- [Evaluating retrieval and answer quality](./rag-retrieval-evaluation.md)

The central engineering principle is to keep the integration surface small and the trust boundaries explicit. The widget should be easy to install, easy to remove, and incapable of granting itself more backend privileges merely because it is embedded on a website.

**Verification:** The loader and tests were executed under Node.js 22 using synthetic DOM fixtures. Browser integration, the iframe-side sample, HTTP headers, accessibility and live Knogents integrations have not been exercised. No private production code is included.
