"""Response headers that tell the browser what a response may do: the second line of defence if text from a question,
an answer or a course page ever ends up as HTML (the pages render it as text, never as HTML).

- Content-Security-Policy: what a page may load and run. An API answer (JSON) may run nothing: "default-src 'none'".
  The chat page may run only the script and style written inside it (named by their SHA-256, page_policy) and talk
  only to this server. "frame-ancestors 'none'": no other site may show either inside a frame (clickjacking).
- X-Content-Type-Options: nosniff: the browser treats a response as its stated type (JSON is never run as script).
- X-Frame-Options: DENY: the same as frame-ancestors, for browsers older than CSP level 2.
- Referrer-Policy: no-referrer: opening a source link does not tell the course site which page it came from.
- Cache-Control: no-store: no browser or proxy cache keeps an answer or a profile.
The list is the OWASP REST Security Cheat Sheet's ("Security Headers") plus Referrer-Policy. Strict-Transport-Security
is not set: it only means something over HTTPS, which a TLS proxy in front of the API would add.
"""

import base64
import hashlib
import re

from starlette.datastructures import MutableHeaders

API_POLICY = "default-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
HEADERS = {"Content-Security-Policy": API_POLICY, "X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY",
           "Referrer-Policy": "no-referrer", "Cache-Control": "no-store"}


def page_policy(html: str) -> str:
    """The Content-Security-Policy for a page whose script and style are written inside it (no files of their own):
    each <script> and <style> block is allowed by its SHA-256, so the browser runs exactly those blocks and nothing
    added to the page later. The page may fetch only from its own server."""
    html = html.replace("\r\n", "\n")  # what the browser hashes: HTML reads every line end as "\n"

    def hashes(tag: str) -> str:
        blocks = re.findall(rf"<{tag}(?:\s[^>]*)?>(.*?)</{tag}>", html, re.S)
        return " ".join(f"'sha256-{base64.b64encode(hashlib.sha256(b.encode()).digest()).decode()}'" for b in blocks)

    return (f"default-src 'none'; script-src {hashes('script')}; style-src {hashes('style')}; connect-src 'self'; "
            "img-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")


class SecurityHeaders:
    """ASGI middleware: adds HEADERS to every response that has not set them itself (the chat page sets its own
    policy). Paths in `no_policy` get no Content-Security-Policy: FastAPI's /docs pages load their script from a CDN
    (only with API_DOCS=1, a development setting). A plain ASGI wrapper around `send`, as Starlette's docs show for
    adding headers, so it does not stand between a streamed answer and its client."""

    def __init__(self, app, no_policy: tuple[str, ...] = ()):
        self.app, self.no_policy = app, set(no_policy)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        skip = {"content-security-policy"} if scope["path"] in self.no_policy else set()

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for key, value in HEADERS.items():
                    if key.lower() not in skip and key not in headers:
                        headers[key] = value
            await send(message)

        await self.app(scope, receive, send_with_headers)
