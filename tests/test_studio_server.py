"""Tests for the Studio HTTP surface.

Everything else in studio/ is covered by unit tests, but the server is the
transport that carries all of them: the CORS check, the size limit, the
security headers and the endpoint allowlist live here. These run against a
real server on an ephemeral loopback port rather than a mocked handler, so the
headers and status codes are the ones a browser would actually receive.
"""

import json
import socket
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from studio import server


@pytest.fixture(scope="module")
def base_url():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    host, port = httpd.server_address
    try:
        yield f"http://{host}:{port}"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def get(base, path):
    try:
        with urllib.request.urlopen(base + path, timeout=10) as response:
            return response.status, response.headers, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.headers, exc.read()


def post(base, path, body=b"{}", content_type="application/json", origin=None):
    request = urllib.request.Request(base + path, data=body, method="POST")
    if content_type is not None:
        request.add_header("Content-Type", content_type)
    if origin is not None:
        request.add_header("Origin", origin)
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, response.headers, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.headers, exc.read()


def test_health_reports_ok(base_url):
    status, _, body = get(base_url, "/api/health")
    assert status == 200
    assert json.loads(body) == {"status": "ok"}


def test_index_is_served_as_html_with_security_headers(base_url):
    status, headers, body = get(base_url, "/")
    assert status == 200
    assert "text/html" in headers["Content-Type"]
    assert b"datapilot" in body.lower()
    # The headers that make the local server safe to leave running.
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert "no-store" in headers["Cache-Control"]
    assert "default-src 'self'" in headers["Content-Security-Policy"]
    assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]


def test_an_unknown_page_is_a_404_not_a_dropped_connection(base_url):
    status, _, body = get(base_url, "/does-not-exist.js")
    assert status == 404
    assert "error" in json.loads(body)


def test_an_unknown_endpoint_is_a_404(base_url):
    status, _, body = post(base_url, "/api/nope")
    assert status == 404
    assert "error" in json.loads(body)


def test_a_cross_origin_post_is_refused(base_url):
    status, _, body = post(base_url, "/api/analyze", origin="http://evil.example")
    assert status == 403
    assert "Cross-origin" in json.loads(body)["error"]


def test_a_same_origin_post_clears_the_cors_check(base_url):
    # The payload is irrelevant here; the point is that the origin stage lets
    # a same-origin request through rather than rejecting it as cross-origin.
    status, _, _ = post(base_url, "/api/analyze", origin=base_url)
    assert status != 403


def test_a_non_json_content_type_is_refused(base_url):
    status, _, body = post(base_url, "/api/analyze", body=b"a,b\n1,2\n",
                           content_type="text/csv")
    assert status == 415
    assert "application/json" in json.loads(body)["error"]


def raw_post(base, path, content_length):
    """Send only the request head, declaring a body we never transmit.

    The server rejects on the declared Content-Length before reading, so this
    asserts the guard without pushing megabytes through loopback (which the
    Windows socket stack aborts mid-write).
    """
    host, port = base.removeprefix("http://").split(":")
    with socket.create_connection((host, int(port)), timeout=10) as sock:
        head = (
            f"POST {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {content_length}\r\n"
            f"Connection: close\r\n\r\n"
        )
        sock.sendall(head.encode())
        chunks = []
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            chunks.append(chunk)
    return b"".join(chunks).decode("latin-1")


def test_an_oversized_body_is_refused_before_it_is_read(base_url):
    response = raw_post(base_url, "/api/analyze", server.MAX_BODY + 1)
    assert response.startswith("HTTP/1.1 413") or response.startswith("HTTP/1.0 413")
    assert "error" in json.loads(response.split("\r\n\r\n", 1)[1])


def test_an_empty_body_is_refused(base_url):
    status, _, payload = post(base_url, "/api/analyze", body=b"",
                              content_type="application/json")
    assert status == 413
    assert "error" in json.loads(payload)


def test_a_json_array_payload_is_refused(base_url):
    status, _, payload = post(base_url, "/api/analyze", body=b"[1, 2, 3]")
    assert status == 400
    assert "JSON object" in json.loads(payload)["error"]
