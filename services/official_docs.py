from __future__ import annotations

import asyncio
import html
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from urllib.parse import urldefrag, urljoin, urlparse

import httpx


TOKEN_RE = re.compile(r"[a-zA-Zа-яА-ЯёЁ0-9_+#.-]+")
HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/125.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.7,en;q=0.6",
}


@dataclass(frozen=True)
class OfficialDocPage:
    url: str
    title: str
    text: str
    score: float
    domain: str


class OfficialDocsError(RuntimeError):
    pass


class OfficialDocsClient:
    def __init__(
        self,
        allowed_domains: list[str],
        timeout_seconds: int = 20,
        max_pages: int = 3,
        max_chars: int = 9000,
        search_cache_ttl_seconds: int = 3600,
    ) -> None:
        self.allowed_domains = []
        for domain in allowed_domains:
            normalized = self.normalize_allowed_domain(domain)
            if normalized and normalized not in self.allowed_domains:
                self.allowed_domains.append(normalized)
        self.timeout_seconds = timeout_seconds
        self.max_pages = max_pages
        self.max_chars = max_chars
        self.search_cache_ttl_seconds = search_cache_ttl_seconds
        self._sitemap_cache: dict[str, tuple[float, list[str]]] = {}
        self._search_cache: dict[str, tuple[float, list[OfficialDocPage]]] = {}
        self.last_search_cache_hit = False

    def normalize_allowed_domain(self, value: str) -> str:
        raw = (value or "").strip().rstrip("/")
        if not raw:
            return ""
        if not re.match(r"^https?://", raw, flags=re.IGNORECASE):
            raw = f"https://{raw}"
        parsed = urlparse(raw)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            return ""
        if parsed.username or parsed.password:
            return ""
        path = parsed.path.rstrip("/")
        if path == "/":
            path = ""
        return f"{parsed.netloc.lower()}{path}"

    def add_allowed_domain(self, domain: str) -> bool:
        normalized = self.normalize_allowed_domain(domain)
        if not normalized:
            raise OfficialDocsError(f"Invalid documentation domain: {domain}")
        if normalized in self.allowed_domains:
            return False
        self.allowed_domains.append(normalized)
        self._sitemap_cache.pop(normalized, None)
        self._search_cache.clear()
        return True

    def remove_allowed_domain(self, domain: str) -> bool:
        normalized = self.normalize_allowed_domain(domain)
        if not normalized:
            raise OfficialDocsError(f"Invalid documentation domain: {domain}")
        before = len(self.allowed_domains)
        self.allowed_domains = [item for item in self.allowed_domains if item != normalized]
        removed = len(self.allowed_domains) != before
        if removed:
            self._sitemap_cache.pop(normalized, None)
            self._search_cache.clear()
        return removed

    def list_allowed_domains(self) -> list[str]:
        return list(self.allowed_domains)

    async def search(self, question: str) -> list[OfficialDocPage]:
        cache_key = self._search_cache_key(question)
        cached = self._search_cache.get(cache_key)
        if cached and time.time() - cached[0] < self.search_cache_ttl_seconds:
            self.last_search_cache_hit = True
            return list(cached[1])
        self.last_search_cache_hit = False

        domains = self._candidate_domains(question)
        if not domains:
            return []

        query_tokens = self._tokens(question)
        url_candidates: list[tuple[float, str, str]] = []
        for domain in domains:
            try:
                urls = await self._sitemap_urls(domain)
            except OfficialDocsError:
                continue
            for url in urls:
                score = self._score_url(url, query_tokens)
                if score <= 0:
                    continue
                url_candidates.append((score, domain, url))

        url_candidates.sort(reverse=True, key=lambda item: item[0])
        pages = []
        seen = set()
        for url_score, domain, url in url_candidates[: max(self.max_pages * 6, 8)]:
            if url in seen:
                continue
            seen.add(url)
            try:
                page = await self._fetch_page(domain, url, query_tokens, url_score)
            except OfficialDocsError:
                continue
            if page and page.text:
                pages.append(page)
            if len(pages) >= self.max_pages:
                break
        result = sorted(pages, key=lambda page: page.score, reverse=True)
        self._search_cache[cache_key] = (time.time(), result)
        if len(self._search_cache) > 256:
            oldest_key = min(self._search_cache, key=lambda key: self._search_cache[key][0])
            self._search_cache.pop(oldest_key, None)
        return list(result)

    async def fetch_url(self, url: str, domain: str | None = None) -> OfficialDocPage:
        parsed = urlparse(url)
        resolved_domain = domain or parsed.netloc
        if not any(self._url_allowed(url, allowed_domain) for allowed_domain in self.allowed_domains):
            raise OfficialDocsError(f"URL is not allowed: {url}")
        tokens = self._tokens(f"{parsed.netloc} {parsed.path}")
        url_score = max(self._score_url(url, tokens), 1.0)
        return await self._fetch_page(resolved_domain, url, tokens, url_score)

    def format_context(self, pages: list[OfficialDocPage]) -> str:
        parts = []
        total = 0
        for index, page in enumerate(pages, start=1):
            text = page.text[: self.max_chars // max(len(pages), 1)]
            block = f"[official doc {index}: {page.title or page.url}, url={page.url}, score={page.score:.3f}]\n{text}"
            if total + len(block) > self.max_chars:
                break
            parts.append(block)
            total += len(block)
        return "\n\n---\n\n".join(parts)

    def route_domains(self, question: str, limit: int = 3) -> list[str]:
        """Return the official-doc domains that would be searched for this question."""
        return self._candidate_domains(question)[: max(limit, 1)]

    def _candidate_domains(self, question: str) -> list[str]:
        text = question.lower()
        scored = []
        for domain in self.allowed_domains:
            normalized = domain.lower()
            score = 0
            if "n8n" in text and "n8n" in normalized:
                score += 5
            if "supabase" in text and "supabase" in normalized:
                score += 5
            if "docker" in text and "docker" in normalized:
                score += 5
            if "openai" in text and "openai" in normalized:
                score += 5
            if (
                "claude code" in text
                or "claude-code" in text
                or "код клод" in text
                or "клод код" in text
                or "claude cli" in text
            ) and "code.claude.com" in normalized:
                score += 7
            if "anthropic" in text and "anthropic" in normalized:
                score += 5
            if "claude" in text and ("anthropic" in normalized or "code.claude.com" in normalized):
                score += 4
            if "google" in text or "gemini" in text:
                if "google" in normalized or "ai.google" in normalized:
                    score += 5
            if "mozilla" in text or "javascript" in text or "css" in text or "html" in text:
                if "mozilla" in normalized or "developer.mozilla" in normalized:
                    score += 4
            if "python" in text and "python" in normalized:
                score += 5
            if ("tilda" in text or "тильд" in text or "тилд" in text) and "tilda" in normalized:
                score += 6
            if ("robokassa" in text or "робокасс" in text) and "robokassa" in normalized:
                score += 6
            if (
                "yoomoney" in text
                or "юmoney" in text
                or "юмани" in text
                or "юмоней" in text
            ) and "yoomoney" in normalized:
                score += 6
            if (
                "yookassa" in text
                or "yoo kassa" in text
                or "юkassa" in text
                or "юкасс" in text
                or "яндекс.касс" in text
                or "yandex checkout" in text
            ) and "yookassa" in normalized:
                score += 6
            if (
                "gigachat" in text
                or "giga chat" in text
                or "гигачат" in text
                or "гига чат" in text
            ) and "gigachat" in normalized:
                score += 6
            if (
                "yandexgpt" in text
                or "yandex gpt" in text
                or "яндексgpt" in text
                or "яндекс gpt" in text
                or "яндекс гпт" in text
                or "yandex ai studio" in text
                or "ai studio" in text
                or "аистуди" in text
            ) and ("ai-studio" in normalized or "yandex" in normalized):
                score += 6
            generic_score = self._generic_domain_score(text, normalized)
            score += generic_score
            if score:
                scored.append((score, domain))

        return [domain for _, domain in sorted(scored, reverse=True)[:3]]

    def _generic_domain_score(self, question_text: str, normalized_domain: str) -> float:
        parsed = urlparse(f"https://{normalized_domain}")
        host = parsed.netloc.lower()
        path = parsed.path.lower()
        if host and host in question_text:
            return 8.0
        if normalized_domain in question_text:
            return 8.0

        technical_markers = (
            "документац",
            "официальн",
            "docs",
            "api",
            "webhook",
            "вебхук",
            "endpoint",
            "интеграц",
            "на сайте",
        )
        has_docs_intent = any(marker in question_text for marker in technical_markers)
        ignore_tokens = {
            "www",
            "docs",
            "doc",
            "help",
            "support",
            "api",
            "com",
            "ru",
            "io",
            "dev",
            "cloud",
            "developers",
            "developer",
            "reference",
            "manual",
            "guide",
            "guides",
            "en",
            "ru",
        }
        tokens = {
            token
            for token in re.split(r"[^a-zа-яё0-9]+", f"{host} {path}")
            if len(token) >= 3 and token not in ignore_tokens
        }
        if not tokens:
            return 0.0
        hits = [token for token in tokens if token in question_text]
        if not hits:
            return 0.0
        return min(len(hits), 3) + (2.0 if has_docs_intent else 0.0)

    async def _sitemap_urls(self, domain: str) -> list[str]:
        cached = self._sitemap_cache.get(domain)
        if cached and time.time() - cached[0] < 6 * 60 * 60:
            return cached[1]

        sitemap_url = self._sitemap_url(domain)
        seed_urls = self._seed_urls(domain)
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds, follow_redirects=True, trust_env=False) as client:
                response = await client.get(sitemap_url, headers=HTTP_HEADERS)
        except httpx.HTTPError as exc:
            if seed_urls:
                self._sitemap_cache[domain] = (time.time(), seed_urls)
                return seed_urls
            raise OfficialDocsError(f"Sitemap failed: {sitemap_url}") from exc
        if response.is_error:
            if seed_urls:
                self._sitemap_cache[domain] = (time.time(), seed_urls)
                return seed_urls
            raise OfficialDocsError(f"Sitemap failed: {sitemap_url} {response.status_code}")

        urls = self._parse_sitemap(response.text)
        if len(urls) < 5:
            urls = await self._expand_sitemap_index(response.text)
        if seed_urls:
            urls = [*seed_urls, *urls]
        urls = [url for url in urls if self._url_allowed(url, domain)]
        urls = list(dict.fromkeys(urls))
        if seed_urls and len(urls) < max(25, len(seed_urls) * 2):
            try:
                discovered_urls = await asyncio.wait_for(
                    self._discover_seed_links(seed_urls, domain),
                    timeout=min(max(self.timeout_seconds, 5), 12),
                )
            except (asyncio.TimeoutError, OfficialDocsError):
                discovered_urls = []
            urls = list(dict.fromkeys([*urls, *discovered_urls]))
        self._sitemap_cache[domain] = (time.time(), urls[:5000])
        return urls[:5000]

    async def _expand_sitemap_index(self, xml_text: str) -> list[str]:
        sitemap_urls = self._parse_sitemap(xml_text, tag_name="sitemap")
        urls: list[str] = []
        async with httpx.AsyncClient(timeout=self.timeout_seconds, follow_redirects=True, trust_env=False) as client:
            for sitemap_url in sitemap_urls[:40]:
                try:
                    response = await client.get(sitemap_url, headers=HTTP_HEADERS)
                except httpx.HTTPError:
                    continue
                if response.is_error:
                    continue
                urls.extend(self._parse_sitemap(response.text))
                if len(urls) >= 5000:
                    break
        return urls

    async def _discover_seed_links(self, seed_urls: list[str], domain: str) -> list[str]:
        discovered: list[str] = []
        queue = list(dict.fromkeys(seed_urls))
        seen = set(queue)
        async with httpx.AsyncClient(timeout=self.timeout_seconds, follow_redirects=True, trust_env=False) as client:
            while queue and len(discovered) < 150:
                url = queue.pop(0)
                try:
                    response = await client.get(url, headers=HTTP_HEADERS)
                except httpx.HTTPError:
                    continue
                if response.is_error or "text/html" not in response.headers.get("content-type", ""):
                    continue
                for href in re.findall(r"""href=["']([^"']+)["']""", response.text, flags=re.IGNORECASE):
                    absolute_url = urldefrag(urljoin(str(response.url), html.unescape(href)))[0].split("?")[0].rstrip("/")
                    if not absolute_url or absolute_url in seen:
                        continue
                    seen.add(absolute_url)
                    if not self._url_allowed(absolute_url, domain):
                        continue
                    discovered.append(absolute_url)
                    if len(discovered) < 150 and self._should_follow_discovered_link(absolute_url):
                        queue.append(absolute_url)
        return discovered

    def _should_follow_discovered_link(self, url: str) -> bool:
        path = urlparse(url).path.lower()
        return any(
            part in path
            for part in (
                "/docs/",
                "/developers/",
                "/using-api/",
                "/process-payments/",
                "/payment-acceptance/",
                "/forms/",
                "/gigachat/",
                "/ai-studio/",
                "/operations/generation/",
                "/embeddings/",
                "/api/reference/",
            )
        )

    def _parse_sitemap(self, xml_text: str, tag_name: str = "url") -> list[str]:
        try:
            root = ET.fromstring(xml_text.encode("utf-8"))
        except ET.ParseError:
            return []
        urls = []
        namespace = ""
        if root.tag.startswith("{"):
            namespace = root.tag.split("}")[0] + "}"
        for item in root.findall(f".//{namespace}{tag_name}"):
            loc = item.find(f"{namespace}loc")
            if loc is not None and loc.text:
                urls.append(loc.text.strip())
        return urls

    async def _fetch_page(
        self,
        domain: str,
        url: str,
        query_tokens: set[str],
        url_score: float = 0.0,
    ) -> OfficialDocPage:
        async with httpx.AsyncClient(timeout=self.timeout_seconds, follow_redirects=True, trust_env=False) as client:
            response = await client.get(url, headers=HTTP_HEADERS)
        if response.is_error or "text/html" not in response.headers.get("content-type", ""):
            raise OfficialDocsError(f"Page fetch failed: {url}")
        title, text = self._extract_text(response.text)
        if self._is_blocked_page(title, text):
            raise OfficialDocsError(f"Page returned anti-bot or verification screen: {url}")
        score = max(self._score_text(f"{title}\n{url}\n{text[:6000]}", query_tokens), url_score)
        if score <= 0:
            raise OfficialDocsError(f"Page not relevant: {url}")
        return OfficialDocPage(url=url, title=title, text=text[: self.max_chars], score=score, domain=domain)

    def _is_blocked_page(self, title: str, text: str) -> bool:
        sample = f"{title}\n{text[:800]}".lower()
        markers = (
            "вы не робот",
            "are you not a robot",
            "верификация",
            "verification",
            "captcha",
            "enable javascript",
        )
        return any(marker in sample for marker in markers)

    def _extract_text(self, html_text: str) -> tuple[str, str]:
        title_match = re.search(r"<title[^>]*>(.*?)</title>", html_text, flags=re.IGNORECASE | re.DOTALL)
        title = self._clean_text(title_match.group(1)) if title_match else ""
        text = re.sub(r"(?is)<(script|style|svg|noscript|header|footer|nav|aside)[^>]*>.*?</\1>", " ", html_text)
        main_match = re.search(r"(?is)<main[^>]*>(.*?)</main>", text)
        if main_match:
            text = main_match.group(1)
        text = re.sub(r"(?is)<pre[^>]*>(.*?)</pre>", r"\n\1\n", text)
        text = re.sub(r"(?is)<code[^>]*>(.*?)</code>", r"\1", text)
        text = re.sub(r"(?is)<br\s*/?>", "\n", text)
        text = re.sub(r"(?is)</(p|div|li|h[1-6]|tr)>", "\n", text)
        text = re.sub(r"(?is)<[^>]+>", " ", text)
        return title, self._clean_text(text)

    def _clean_text(self, value: str) -> str:
        value = html.unescape(value or "")
        value = re.sub(r"[ \t]{2,}", " ", value)
        value = re.sub(r"\n{3,}", "\n\n", value)
        lines = [" ".join(line.strip().split()) for line in value.splitlines()]
        lines = [line for line in lines if len(line) > 2]
        return "\n".join(lines).strip()

    def _score_url(self, url: str, query_tokens: set[str]) -> float:
        parsed = urlparse(url)
        haystack = f"{parsed.netloc} {parsed.path}".lower().replace("-", " ").replace("_", " ")
        score = self._score_text(haystack, query_tokens)
        path = parsed.path.lower()
        token_text = " ".join(query_tokens)
        is_overview_query = any(token in token_text for token in ("документац", "docs", "раздел", "есть", "обзор"))
        if "robokassa" in parsed.netloc:
            if is_overview_query and any(part in path for part in ("/ru", "quick-start", "invoice-api", "pay-interface")):
                score += 0.8
            if any(
                token in token_text
                for token in (
                    "signature",
                    "подпис",
                    "ссылк",
                    "формирован",
                    "сформир",
                    "redirect",
                    "счет",
                    "счёт",
                    "оплат",
                    "invoice",
                )
            ):
                if any(part in path for part in ("invoice-api", "pay-interface", "script", "parameters")):
                    score += 1.2
            if any(token in token_text for token in ("фискал", "чек", "receipt", "fiscal")) and "fiscalization" in path:
                score += 1.2
            if "partner" in token_text and "partner-api" in path:
                score += 1.2
        if "yoomoney" in parsed.netloc:
            if is_overview_query and any(part in path for part in ("/docs", "/wallet", "using-api", "user-account")):
                score += 0.8
            if any(token in token_text for token in ("токен", "token", "oauth", "авторизац", "прилож", "register")):
                if any(part in path for part in ("authorization", "register-client", "obtain-access-token", "request-access-token", "using-api")):
                    score += 1.4
            if any(token in token_text for token in ("уведом", "notification", "http")) and any(part in path for part in ("notification", "incoming")):
                score += 1.0
            if any(token in token_text for token in ("payment", "request-payment", "платеж", "платёж")) and any(part in path for part in ("request-payment", "process-payments")):
                score += 1.0
            if any(token in token_text for token in ("истор", "history")) and "operation-history" in path:
                score += 1.5
            if any(token in token_text for token in ("детал", "detail")) and "operation-details" in path:
                score += 1.5
            if any(token in token_text for token in ("операц", "operation")) and any(part in path for part in ("operation-history", "operation-details")):
                score += 1.2
            if any(token in token_text for token in ("account", "счет", "счёт", "аккаунт", "баланс")) and "account-info" in path:
                score += 1.3
            if "authorization" in path and not any(token in token_text for token in ("токен", "token", "oauth", "авторизац", "прилож", "register")):
                score -= 0.4
        if "yookassa" in parsed.netloc:
            if is_overview_query and any(
                part in path
                for part in (
                    "/developers",
                    "/developers/api",
                    "quick-start",
                    "payment-acceptance",
                    "using-api",
                    "webhooks",
                )
            ):
                score += 0.8
            if any(token in token_text for token in ("payment", "платеж", "платёж", "оплата", "create", "создать")):
                if any(part in path for part in ("payments", "payment", "api", "quick-start")):
                    score += 1.3
            if any(token in token_text for token in ("webhook", "callback", "уведом", "notification", "http")):
                if any(part in path for part in ("webhooks", "notifications")):
                    score += 1.4
            if any(token in token_text for token in ("receipt", "чек", "54", "фискал")):
                if any(part in path for part in ("receipts", "54fz", "fiscal")):
                    score += 1.4
            if any(token in token_text for token in ("refund", "возврат")) and "refund" in path:
                score += 1.2
            if any(token in token_text for token in ("idempotence", "идемпотент", "повтор")) and any(part in path for part in ("idempotence", "interaction-format")):
                score += 1.2
            if "receipts" in path and not any(token in token_text for token in ("receipt", "чек", "54", "фискал")):
                score -= 0.6
            if "webhooks" in path and not any(token in token_text for token in ("webhook", "callback", "уведом", "notification", "http")):
                score -= 0.6
        if "tilda" in parsed.netloc and "/api" in path:
            score += 1.0
        if "tilda" in parsed.netloc:
            if is_overview_query and any(part in path for part in ("/api", "/forms", "/domain", "/seo")):
                score += 0.8
            if any(token in token_text for token in ("webhook", "вебхук")):
                if any(part in path for part in ("forms/webhook", "webhook")):
                    score += 1.5
            if "telegram" in token_text and "forms/telegram" in path:
                score += 1.5
            if any(token in token_text for token in ("google", "sheet", "таблиц")) and "google-sheets" in path:
                score += 1.5
            if any(token in token_text for token in ("form", "форм", "заявк", "submission")) and "/forms" in path:
                score += 0.4
        if "developers.sber.ru" in parsed.netloc and "/gigachat" in path:
            if is_overview_query and any(part in path for part in ("guides/main", "api/reference", "models", "quickstart")):
                score += 1.0
            if any(token in token_text for token in ("api", "rest", "request", "запрос", "метод", "endpoint")):
                if any(part in path for part in ("api/reference", "gigachat-api", "guides")):
                    score += 1.4
            if any(token in token_text for token in ("auth", "oauth", "токен", "ключ", "авторизац", "certificate", "сертификат")):
                if any(part in path for part in ("quickstart", "authorization", "auth", "certificate", "token")):
                    score += 1.4
            if any(token in token_text for token in ("model", "models", "модель", "модели", "lite", "pro", "max")):
                if path.rstrip("/").endswith("/gigachat/models"):
                    score += 3.0
                elif "models" in path:
                    score += 2.0
                if "3d-models" in path and "3d" not in token_text:
                    score -= 1.4
                if "api/reference" in path:
                    score -= 0.3
            if any(token in token_text for token in ("embedding", "embeddings", "эмбед", "вектор")) and "embedding" in path:
                score += 1.3
            if any(token in token_text for token in ("limit", "лимит", "квот", "ошибк", "error")):
                if any(part in path for part in ("limitations", "error", "api/reference")):
                    score += 1.0
        if "code.claude.com" in parsed.netloc and path.startswith("/docs"):
            if "/docs/en/" in path:
                score += 0.9
            elif re.search(r"/docs/[a-z]{2}/", path):
                score -= 0.45
            if is_overview_query and path.rstrip("/") in ("/docs", "/docs/overview", "/docs/getting-started"):
                score += 1.2
            if any(token in token_text for token in ("claude", "клод", "code", "код", "cli", "terminal", "терминал")):
                score += 1.0
            if any(token in token_text for token in ("install", "установ", "setup", "настро", "start", "запуск")):
                if any(part in path for part in ("setup", "getting-started", "installation", "quickstart")):
                    score += 1.5
            if any(token in token_text for token in ("command", "команд", "slash", "settings", "настрой", "config")):
                if any(part in path for part in ("commands", "settings", "config", "slash")):
                    score += 1.4
        if "yandex.cloud" in parsed.netloc and "/ai-studio" in path:
            if is_overview_query and any(part in path for part in ("/ai-studio", "concepts/api", "concepts/generation", "operations/generation", "api-ref")):
                score += 1.0
            if any(token in token_text for token in ("yandexgpt", "яндексgpt", "яндекс", "gpt", "generation", "генерац", "responses", "prompt", "запрос")):
                if any(part in path for part in ("operations/generation", "concepts/generation", "create-prompt", "text-generation")):
                    score += 1.4
            if any(token in token_text for token in ("api", "rest", "openai", "endpoint", "метод")):
                if any(part in path for part in ("concepts/api", "api-ref", "operations/generation", "responses")):
                    score += 1.2
            if any(token in token_text for token in ("auth", "token", "key", "токен", "ключ", "api-key", "apikey", "авторизац", "folder")):
                if any(part in path for part in ("get-api-key", "iam", "access", "auth")):
                    score += 1.5
            if any(token in token_text for token in ("embedding", "embeddings", "эмбед", "вектор")) and "embeddings" in path:
                score += 1.5
            if any(token in token_text for token in ("model", "модель", "модели", "lite", "pro")) and "models" in path:
                score += 1.2
            if any(token in token_text for token in ("function", "функц", "tool")) and "function" in path:
                score += 1.2
            if any(token in token_text for token in ("limit", "лимит", "квот", "тариф", "стоим", "pricing")):
                if any(part in path for part in ("quotas", "pricing")):
                    score += 1.2
        return score

    def _score_text(self, text: str, query_tokens: set[str]) -> float:
        if not query_tokens:
            return 0.0
        haystack = text.lower()
        hits = sum(1 for token in query_tokens if token in haystack)
        exact_bonus = 0.0
        for phrase in ("match_documents", "vector store", "supabase", "n8n", "error workflow"):
            if phrase in " ".join(query_tokens) and phrase in haystack:
                exact_bonus += 0.4
        return hits / max(len(query_tokens), 1) + exact_bonus

    def _tokens(self, text: str) -> set[str]:
        stopwords = {"как", "что", "для", "или", "если", "это", "the", "and", "with", "from", "your"}
        tokens = set()
        for match in TOKEN_RE.finditer(text.lower()):
            token = match.group(0).strip(".-")
            if len(token) < 3 or token in stopwords:
                continue
            tokens.add(token)
        return tokens

    def _search_cache_key(self, question: str) -> str:
        normalized = " ".join((question or "").lower().split())
        return normalized[:1000]

    def _sitemap_url(self, domain: str) -> str:
        if domain.startswith("http"):
            base = domain
        else:
            base = f"https://{domain}"
        parsed = urlparse(base)
        return f"{parsed.scheme}://{parsed.netloc}/sitemap.xml"

    def _seed_urls(self, domain: str) -> list[str]:
        base = domain if domain.startswith("http") else f"https://{domain}"
        parsed = urlparse(base)
        urls = []
        if parsed.path and parsed.path != "/":
            urls.append(f"{parsed.scheme}://{parsed.netloc}{parsed.path.rstrip('/')}")
        if "help.tilda.cc" in parsed.netloc:
            urls.extend(
                [
                    "https://help.tilda.cc/api",
                    "https://help.tilda.cc/forms",
                    "https://help.tilda.cc/forms/webhook",
                    "https://help.tilda.cc/forms/google-sheets",
                    "https://help.tilda.cc/forms/telegram",
                    "https://help.tilda.cc/domain",
                    "https://help.tilda.cc/seo",
                    "https://help.tilda.cc/online-store-payments",
                ]
            )
        if "yoomoney.ru" in parsed.netloc:
            urls.extend(
                [
                    "https://yoomoney.ru/docs",
                    "https://yoomoney.ru/docs/wallet",
                    "https://yoomoney.ru/docs/wallet/using-api/authorization/register-client",
                    "https://yoomoney.ru/docs/wallet/using-api/authorization/basics",
                    "https://yoomoney.ru/docs/wallet/using-api/authorization/obtain-access-token",
                    "https://yoomoney.ru/docs/wallet/using-api/authorization/request-access-token",
                    "https://yoomoney.ru/docs/wallet/using-api/notification-p2p-incoming",
                    "https://yoomoney.ru/docs/wallet/process-payments/request-payment",
                    "https://yoomoney.ru/document/api-dlya-razrabotchikov",
                ]
            )
        if "robokassa.ru" in parsed.netloc:
            urls.extend(
                [
                    "https://docs.robokassa.ru/ru",
                    "https://docs.robokassa.ru/ru/quick-start",
                    "https://docs.robokassa.ru/ru/invoice-api",
                    "https://docs.robokassa.ru/ru/pay-interface",
                    "https://docs.robokassa.ru/ru/pay-interface/parameters",
                    "https://docs.robokassa.ru/partner-api/",
                ]
            )
        if "yookassa.ru" in parsed.netloc:
            urls.extend(
                [
                    "https://yookassa.ru/developers",
                    "https://yookassa.ru/developers/api",
                    "https://yookassa.ru/developers/payment-acceptance/getting-started/quick-start",
                    "https://yookassa.ru/developers/payment-acceptance/receipts/54fz/basics",
                    "https://yookassa.ru/developers/payment-acceptance/receipts/54fz/other-services/basics",
                    "https://yookassa.ru/developers/using-api/webhooks",
                    "https://yookassa.ru/developers/using-api/interaction-format",
                    "https://yookassa.ru/developers/api#create_payment",
                    "https://yookassa.ru/developers/api#refunds",
                ]
            )
        if "developers.sber.ru" in parsed.netloc:
            urls.extend(
                [
                    "https://developers.sber.ru/docs/ru/gigachat/guides/main",
                    "https://developers.sber.ru/docs/ru/gigachat/guides/quickstart-individuals",
                    "https://developers.sber.ru/docs/ru/gigachat/guides/quickstart-legal",
                    "https://developers.sber.ru/docs/ru/gigachat/api/reference/rest/gigachat-api",
                    "https://developers.sber.ru/docs/ru/gigachat/models",
                ]
            )
        if "code.claude.com" in parsed.netloc:
            urls.extend(
                [
                    "https://code.claude.com/docs",
                    "https://code.claude.com/docs/en/overview",
                    "https://code.claude.com/docs/en/getting-started",
                    "https://code.claude.com/docs/en/cli-reference",
                    "https://code.claude.com/docs/en/settings",
                    "https://code.claude.com/docs/en/slash-commands",
                    "https://code.claude.com/docs/en/agent-sdk/overview",
                    "https://code.claude.com/docs/en/agent-sdk/quickstart",
                    "https://code.claude.com/docs/en/agent-sdk/slash-commands",
                ]
            )
        if "yandex.cloud" in parsed.netloc and "/ai-studio" in parsed.path:
            docs_prefix = "/en/docs/ai-studio" if parsed.path.startswith("/en/") else "/ru/docs/ai-studio"
            docs_base = f"https://yandex.cloud{docs_prefix}"
            urls.extend(
                [
                    docs_base,
                    f"{docs_base}/api-ref/authentication",
                    f"{docs_base}/concepts/api",
                    f"{docs_base}/concepts/generation/",
                    f"{docs_base}/concepts/generation/models",
                    f"{docs_base}/concepts/embeddings",
                    f"{docs_base}/operations/get-api-key",
                    f"{docs_base}/operations/generation/create-prompt",
                    f"{docs_base}/operations/generation/function-call",
                    f"{docs_base}/operations/embeddings/search",
                    f"{docs_base}/embeddings/api-ref/Embeddings/textEmbedding",
                    f"{docs_base}/pricing",
                    f"{docs_base}/concepts/limits",
                ]
            )
        return list(dict.fromkeys(urls))

    def _url_allowed(self, url: str, domain: str) -> bool:
        parsed_url = urlparse(url)
        parsed_domain = urlparse(domain if domain.startswith("http") else f"https://{domain}")
        if parsed_url.netloc != parsed_domain.netloc:
            return False
        if parsed_domain.path and not parsed_url.path.startswith(parsed_domain.path):
            return False
        path = parsed_url.path.lower()
        if parsed_url.netloc == "help.tilda.cc":
            blocked_tilda = (
                "/blog",
                "/plans",
                "/pricing",
                "/experts",
                "/webinars",
                "/education",
                "/madeontilda",
                "/inspiration",
            )
            return not any(part in path for part in blocked_tilda)
        blocked = ("/blog/", "/pricing", "/customers", "/changelog", "/search")
        return not any(part in parsed_url.path.lower() for part in blocked)
