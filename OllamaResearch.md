# Ollama Python library for `web_search` and the Capabilities docs (cloud APIs, not localhost)

## Executive Summary

For a **cloud-only** integration, Ollama documents two distinct patterns: **direct cloud API access** by pointing the Python client at `https://ollama.com`, and **cloud models through a local Ollama install** using `*-cloud` model names on the default localhost API.[^1][^2] Because you said you will use **cloud APIs, not localhost**, the relevant setup is `Client(host="https://ollama.com", headers={"Authorization": "Bearer ..."})` plus an API key from `ollama.com/settings/keys`.[^1][^2]

Ollama’s **web search capability** is exposed as hosted endpoints (`POST https://ollama.com/api/web_search` and `POST https://ollama.com/api/web_fetch`) and surfaced in the Python library as `web_search(...)` and `web_fetch(...)`.[^3][^4] In the Python client source, those methods are hardcoded to call the hosted `ollama.com` endpoints rather than the client’s configured base URL, so they are already aligned with a cloud-first workflow.[^4]

The main practical nuance is that the **REST docs say `max_results` defaults to 5 (max 10)**, while the **Python client method signature defaults to 3**, so production code should pass `max_results` explicitly.[^3][^4] Another useful nuance is that the Python client auto-loads `OLLAMA_API_KEY` into the `Authorization: Bearer ...` header if you do not supply one explicitly.[^5]

## Recommended cloud-only setup

### 1. Authentication

Create an API key in Ollama settings, then export `OLLAMA_API_KEY`; both the cloud-model docs and the web-search docs require an API key for direct access to hosted APIs.[^1][^3]

### 2. Use the cloud API base URL for model calls

Ollama’s API introduction says the default local base URL is `http://localhost:11434/api`, while the cloud-hosted equivalent is `https://ollama.com/api`.[^2] The direct-cloud Python example in the cloud docs uses:

```python
import os
from ollama import Client

client = Client(
    host="https://ollama.com",
    headers={"Authorization": "Bearer " + os.environ["OLLAMA_API_KEY"]},
)
```

and then calls `client.chat("gpt-oss:120b", ...)` against the remote host.[^1]

### 3. Use hosted search/fetch helpers for retrieval

The Capabilities → Web Search docs define:

- `POST https://ollama.com/api/web_search` with `query` and optional `max_results`
- `POST https://ollama.com/api/web_fetch` with `url`[^3]

The Python library exposes those as `client.web_search(...)` / `client.web_fetch(...)` (and module-level helpers with the same names).[^4]

## What to use for cloud APIs vs localhost

| Need | Recommended Python call | Why |
|---|---|---|
| Remote model inference | `Client(host="https://ollama.com", headers=...)` + `client.chat(...)` | The cloud docs show direct API access by treating `ollama.com` as the remote Ollama host.[^1] |
| Hosted web retrieval | `client.web_search(...)` / `client.web_fetch(...)` | The methods post directly to `https://ollama.com/api/web_search` and `https://ollama.com/api/web_fetch` in the client source.[^4] |
| Local Ollama with cloud offload | `Client()` + `model="...-cloud"` | This is a different mode: local Ollama remains the host and offloads selected models to Ollama Cloud.[^1] |

The model naming differs between the two cloud paths: **local Ollama offload** uses names like `gpt-oss:120b-cloud`, while **direct cloud API** examples use names like `gpt-oss:120b` with `host="https://ollama.com"`.[^1]

## Python usage patterns that fit a cloud-only deployment

### Minimal search example

This is the simplest cloud-first search usage pattern consistent with the docs and client implementation:[^1][^3][^4][^5]

```python
import os
from ollama import Client

client = Client(
    host="https://ollama.com",
    headers={"Authorization": f"Bearer {os.environ['OLLAMA_API_KEY']}"},
)

results = client.web_search(
    query="latest Ollama cloud models",
    max_results=5,  # pass explicitly; docs and SDK defaults differ
)

for item in results.results:
    print(item.title, item.url)
```

Why this works:

1. `Client(..., headers=...)` is the documented direct-cloud pattern for remote inference.[^1]
2. `web_search` is a documented Python helper over the hosted web-search endpoint.[^3]
3. The client automatically adds the bearer token from `OLLAMA_API_KEY` if you omit the header, but explicit headers keep the configuration obvious in cloud deployments.[^5]

### Search + fetch + chat in one cloud client

If you want the model and the retrieval tools to live in one Python object, this is the most coherent pattern:

```python
import os
from ollama import Client

client = Client(
    host="https://ollama.com",
    headers={"Authorization": f"Bearer {os.environ['OLLAMA_API_KEY']}"},
)

search = client.web_search("Ollama cloud models", max_results=5)
page = client.web_fetch("https://docs.ollama.com/cloud")

response = client.chat(
    model="gpt-oss:120b",
    messages=[
        {
            "role": "user",
            "content": "Summarize Ollama cloud-model usage and cite the fetched material.",
        }
    ],
)
```

This is sound because the same `Client` instance can call remote chat via its configured `host`, while its `web_search` / `web_fetch` methods still target Ollama’s hosted retrieval endpoints directly.[^1][^4]

## Important implementation details from the Python client

### 1. `OLLAMA_API_KEY` is auto-wired into headers

`BaseClient.__init__` lowercases headers, adds JSON defaults, reads `OLLAMA_API_KEY`, and injects `authorization: Bearer ...` when no explicit auth header is present.[^5] That means:

- `Client()` is enough for `web_search` / `web_fetch` **if** `OLLAMA_API_KEY` is already set.[^5][^6]
- An explicit `headers={"Authorization": "Bearer ..."}` overrides the environment-derived token.[^7]

### 2. `web_search` / `web_fetch` are hosted-only in the client implementation

The sync client methods call:

- `https://ollama.com/api/web_search`
- `https://ollama.com/api/web_fetch`[^4]

rather than `"/api/web_search"` or `"/api/web_fetch"` relative to `base_url`. In practice, that means these helpers are not tied to localhost and do not depend on `host="https://ollama.com"` the way `chat(...)` does.[^4]

### 3. Sync and async behavior differ slightly

The **sync** client checks for a bearer token before making `web_search` / `web_fetch` requests and raises `ValueError` if it is missing.[^4] The test suite verifies this behavior and also verifies that either `OLLAMA_API_KEY` or an explicit bearer header is accepted.[^7]

The **async** client also posts to the hosted search/fetch endpoints, but the displayed implementation does not perform the same preflight bearer-header check before issuing the request.[^4] The server still requires authentication according to the hosted API docs.[^3]

### 4. Tools passed to `chat(...)` can be plain Python callables

The client’s internal `_copy_tools(...)` helper converts any callable tool with `convert_function_to_tool(...)`, which is why the docs can pass `tools=[web_search, web_fetch]` directly in the search-agent example.[^8][^3]

For a cloud-only agent, the natural adaptation is to use:

```python
tools=[client.web_search, client.web_fetch]
```

with `client.chat(...)` against `https://ollama.com`, rather than mixing a localhost-bound top-level `chat(...)` with hosted retrieval helpers.[^1][^4][^8]

## What the Capabilities → Web Search page actually gives you

The Capabilities page is broader than a bare API reference. It documents four useful layers for Python users:

1. **Hosted retrieval APIs**: `web_search` and `web_fetch` request/response shapes.[^3]
2. **Python helpers**: `ollama.web_search(...)` and `ollama.web_fetch(...)` examples.[^3]
3. **Agent composition**: a loop that lets the model call `web_search` / `web_fetch` as tools and then feeds tool output back into the conversation.[^3]
4. **Operational guidance**: web-search results can be large, Ollama recommends roughly `~32000` tokens of context for search agents, and says cloud models run at full context length.[^3]

That last point matters if you plan to do multi-step or “research” style prompting: the docs explicitly position web search as a way to let models like `gpt-oss` conduct long-running research tasks, and they recommend larger context budgets for those workflows.[^3]

## Dedicated capabilities endpoints vs OpenAI-compatible endpoints

If your application is built around Ollama’s **OpenAI-compatible** endpoints, note that the OpenAI-compatibility page lists `/v1/chat/completions`, `/v1/responses`, `/v1/completions`, `/v1/models`, `/v1/embeddings`, and `/v1/images/generations`, but it does **not** list `web_search` or `web_fetch`.[^9] In other words, Ollama’s hosted search/fetch capability is documented as a **native Ollama capability**, not an OpenAI-compatible feature surface.[^3][^9]

For a cloud-only Python app, that usually means:

- use `client.chat(...)` or `client.generate(...)` against `https://ollama.com` for inference;[^1][^2]
- use `client.web_search(...)` / `client.web_fetch(...)` for retrieval;[^3][^4]
- do not expect `web_search` to appear as an OpenAI-compatible `/v1/...` primitive.[^9]

## Practical recommendations

1. **Use a custom `Client` for cloud deployments.** It keeps the remote host, auth, chat calls, and retrieval helpers in one place.[^1][^4][^5]
2. **Pass `max_results` explicitly.** The docs say REST defaults to 5, but the Python method defaults to 3.[^3][^4]
3. **Prefer bound client methods as tools** (`client.web_search`, `client.web_fetch`) when building a cloud-only agent, so your tool wiring and your remote model host are configured together.[^1][^4][^8]
4. **Budget for context.** The capabilities docs explicitly warn that web-search payloads can be large and recommend larger context windows; cloud models are the documented way to get full context length.[^3]

## Confidence Assessment

**High confidence**

- The distinction between **local Ollama + `*-cloud` models** and **direct cloud API at `https://ollama.com/api`** is explicit in the official cloud docs.[^1]
- The hosted `web_search` / `web_fetch` endpoint shapes, auth requirements, and Python examples are explicit in the Capabilities docs.[^3]
- The Python client’s auth handling, hosted endpoint URLs, and callable-tool conversion are explicit in the library source and tests.[^4][^5][^7][^8]

**Medium-confidence inference**

- The recommended cloud-only agent pattern (`client.chat(..., tools=[client.web_search, client.web_fetch])`) is not shown verbatim in one official snippet, but it follows directly from three verified facts: direct cloud chat uses `Client(host="https://ollama.com", ...)`, `web_search` / `web_fetch` are callable client methods, and callable tools are converted automatically for chat.[^1][^4][^8]

## Footnotes

[^1]: Ollama Cloud docs, “Cloud Models” and “Cloud API access,” `https://docs.ollama.com/cloud`.
[^2]: Ollama API Introduction, “Base URL,” `https://docs.ollama.com/api/introduction`.
[^3]: Ollama Capabilities docs, “Web search,” “Web fetch API,” “Building a search agent,” and “Context length and agents,” `https://docs.ollama.com/capabilities/web-search`.
[^4]: `ollama/_client.py:674-716, 794-828` in [ollama/ollama-python](https://github.com/ollama/ollama-python/blob/dbccf192ac6baf85d1566b711cadca2cacb34c0c/ollama/_client.py).
[^5]: `ollama/_client.py:79-118` in [ollama/ollama-python](https://github.com/ollama/ollama-python/blob/dbccf192ac6baf85d1566b711cadca2cacb34c0c/ollama/_client.py).
[^6]: `ollama/_client.py:674-711` in [ollama/ollama-python](https://github.com/ollama/ollama-python/blob/dbccf192ac6baf85d1566b711cadca2cacb34c0c/ollama/_client.py).
[^7]: `tests/test_client.py:1381-1458` in [ollama/ollama-python](https://github.com/ollama/ollama-python/blob/dbccf192ac6baf85d1566b711cadca2cacb34c0c/tests/test_client.py).
[^8]: `ollama/_client.py:1328-1330` and `ollama/_utils.py` in [ollama/ollama-python](https://github.com/ollama/ollama-python/blob/dbccf192ac6baf85d1566b711cadca2cacb34c0c/ollama/_client.py) and [ollama/ollama-python](https://github.com/ollama/ollama-python/blob/main/ollama/_utils.py).
[^9]: Ollama OpenAI compatibility docs, “Endpoints,” `https://docs.ollama.com/api/openai-compatibility`.
