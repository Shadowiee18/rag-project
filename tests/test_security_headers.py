"""Security headers (security_headers.py) on a tiny app, apart from the API."""

from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from ragapp.security_headers import API_POLICY, SecurityHeaders, page_policy


def app_with(no_policy=()):
    async def plain(request):
        return PlainTextResponse("x")

    async def own_policy(request):
        return PlainTextResponse("x", headers={"Content-Security-Policy": "default-src 'self'"})

    app = Starlette(routes=[Route("/plain", plain), Route("/own", own_policy), Route("/docs", plain)])
    return TestClient(SecurityHeaders(app, no_policy=no_policy))


def test_a_response_keeps_a_policy_it_set_itself():
    client = app_with()
    assert client.get("/plain").headers["content-security-policy"] == API_POLICY
    assert client.get("/own").headers["content-security-policy"] == "default-src 'self'"


def test_paths_without_a_policy_still_get_the_other_headers():
    """API_DOCS=1: FastAPI's docs pages load their script from a CDN, which the API's policy would block."""
    response = app_with(no_policy=("/docs",)).get("/docs")
    assert "content-security-policy" not in response.headers
    assert response.headers["x-content-type-options"] == "nosniff"


def test_a_page_policy_names_each_inline_block_and_ignores_line_ends():
    windows = page_policy("<style>a{}\r\n</style><script>x()\r\n</script><script>y()</script>")
    assert windows == page_policy("<style>a{}\n</style><script>x()\n</script><script>y()</script>")
    script_src = windows.split("script-src ")[1].split(";")[0]
    assert script_src.count("'sha256-") == 2
