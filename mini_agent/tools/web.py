"""Web tools backed by Ollama's hosted search and fetch endpoints."""

from __future__ import annotations

import ipaddress
import re
import socket
from html import unescape
from urllib.parse import urljoin, urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field

from .base import Tool, ToolContext, ToolError

_USER_AGENT = (
    "Mozilla/5.0 (compatible; mini-agent/0.1; +https://ollama.com) "
    "AppleWebKit/537.36 (KHTML, like Gecko)"
)

_MAX_REDIRECTS = 5
_MAX_BODY_BYTES = 5_000_000

_SCRIPT_BLOCKS = re.compile(r"<(script|style|noscript|template)[^>]*>.*?</\1>", re.I | re.S)
_COMMENTS = re.compile(r"<!--.*?-->", re.S)
_BREAK_TAGS = re.compile(
    r"</?(br|p|div|section|article|header|footer|li|ul|ol|tr|table|h[1-6]|pre|blockquote)[^>]*>",
    re.I,
)
_TAGS = re.compile(r"<[^>]+>")
_MULTI_NEWLINE = re.compile(r"\n{3,}")


def html_to_text(html: str) -> str:
    text = _SCRIPT_BLOCKS.sub(" ", html)
    text = _COMMENTS.sub(" ", text)
    text = _BREAK_TAGS.sub("\n", text)
    text = _TAGS.sub(" ", text)
    text = unescape(text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    text = "\n".join(line for line in lines if line)
    return _MULTI_NEWLINE.sub("\n\n", text).strip()


class WebSearchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, description="Search query.")
    max_results: int = Field(
        default=0, ge=0, le=10, description="Number of results. 0 uses the default (5)."
    )


class ReadUrlInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    url: str = Field(min_length=1, description="Page to fetch. Must be http or https.")
    max_chars: int = Field(
        default=0, ge=0, description="Maximum characters to return. 0 uses the default (50000)."
    )


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n\n[… truncated at {limit} of {len(text)} characters]"


def web_search(args: WebSearchInput, ctx: ToolContext) -> str:
    count = args.max_results or ctx.cfg.web_search_results
    count = min(max(count, 1), 10)
    try:
        response = ctx.client.web_search(args.query, max_results=count)
    except Exception as error:
        raise ToolError(f"[web_search failed] {type(error).__name__}: {error}") from error

    results = list(getattr(response, "results", None) or [])
    if not results:
        return "No results."

    blocks: list[str] = []
    for number, item in enumerate(results, 1):
        title = " ".join(str(getattr(item, "title", "") or "").split())
        url = str(getattr(item, "url", "") or "").strip()
        content = " ".join(str(getattr(item, "content", "") or "").split())
        if len(content) > 1200:
            content = content[:1200] + " […]"
        blocks.append(f"{number}. {title or url}\n   {url}\n   {content}".rstrip())
    return _clip("\n\n".join(blocks), 16_000)


def _url_problem(url: str, *, allow_private: bool) -> str:
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"}:
        return "only http and https are allowed"
    if not parts.hostname:
        return "the URL has no host"
    if parts.username or parts.password:
        return "credentials in the URL are not allowed"
    if allow_private:
        return ""
    try:
        port = parts.port or (443 if parts.scheme == "https" else 80)
    except ValueError:
        return "invalid port"
    try:
        infos = socket.getaddrinfo(parts.hostname, port, type=socket.SOCK_STREAM)
    except OSError as error:
        return f"cannot resolve the host ({error})"
    addresses = {info[4][0] for info in infos}
    if not addresses:
        return "the host has no addresses"
    for address in addresses:
        try:
            ip = ipaddress.ip_address(address.split("%")[0])
        except ValueError:
            return f"unusable address {address}"
        if not ip.is_global:
            return f"{ip} is not a public address"
    return ""


def _direct_fetch(
    url: str,
    cfg,
    transport: httpx.BaseTransport | None = None,
) -> tuple[str, str]:
    current = url
    with httpx.Client(
        follow_redirects=False,
        timeout=httpx.Timeout(30.0),
        headers={"User-Agent": _USER_AGENT},
        transport=transport,
    ) as client:
        for _ in range(_MAX_REDIRECTS + 1):
            problem = _url_problem(current, allow_private=cfg.allow_private_urls)
            if problem:
                raise ToolError(f"[blocked url] {problem}: {current}")
            try:
                with client.stream("GET", current) as response:
                    if response.is_redirect:
                        location = response.headers.get("location", "")
                        if not location:
                            raise ToolError("[fetch failed] redirect without a location")
                        current = urljoin(current, location)
                        continue
                    response.raise_for_status()
                    body = bytearray()
                    for chunk in response.iter_bytes():
                        body.extend(chunk)
                        if len(body) > _MAX_BODY_BYTES:
                            raise ToolError(
                                f"[too large] the page exceeds "
                                f"{_MAX_BODY_BYTES // 1_000_000} MB"
                            )
                    content_type = (
                        response.headers.get("content-type", "").split(";")[0].strip().lower()
                    )
                    charset = response.encoding or "utf-8"
                    text = bytes(body).decode(charset, errors="replace")
            except httpx.HTTPError as error:
                raise ToolError(
                    f"[fetch failed] {type(error).__name__}: {error}"
                ) from error

            if content_type in {"text/html", "application/xhtml+xml"}:
                return "", html_to_text(text)
            if content_type.startswith("text/") or content_type in {
                "application/json",
                "application/xml",
                "application/x-yaml",
            }:
                return "", text
            raise ToolError(
                f"[unsupported content] {content_type or 'unknown'} — "
                "this tool reads text and HTML pages."
            )
    raise ToolError("[fetch failed] too many redirects")


def read_url(args: ReadUrlInput, ctx: ToolContext) -> str:
    url = args.url.strip().strip("`\"'<>")
    if not re.match(r"^https?://", url, re.I):
        raise ToolError("[invalid url] Use an http:// or https:// address.")

    title = ""
    content = ""
    note = ""
    try:
        page = ctx.client.web_fetch(url)
        title = str(getattr(page, "title", "") or "").strip()
        content = str(getattr(page, "content", "") or "")
    except Exception as error:
        note = f"[hosted fetch failed: {type(error).__name__}; downloaded directly]"
        title, content = _direct_fetch(url, ctx.cfg)

    if not content.strip():
        return f"{url}\n\nThe page returned no readable text."

    limit = args.max_chars or ctx.cfg.read_url_limit
    header = f"# {title}\n{url}" if title else url
    parts = [header]
    if note:
        parts.append(note)
    parts.append(_clip(content, limit))
    return "\n\n".join(parts)


TOOLS = [
    Tool(
        name="web_search",
        description=(
            "Search the web with Ollama's hosted search. Returns titles, URLs and snippets. "
            "Use read_url to open a page."
        ),
        parameters=WebSearchInput,
        function=web_search,
    ),
    Tool(
        name="read_url",
        description=(
            "Fetch a web page as readable text. Falls back to a direct download if the hosted "
            "fetch fails. Only http and https pages."
        ),
        parameters=ReadUrlInput,
        function=read_url,
    ),
]
