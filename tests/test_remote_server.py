import http.client
import json
import unittest
from remote_server import Service
from product_info import APP_DISPLAY_NAME


class RemoteTests(unittest.TestCase):
    def setUp(self):
        self.s = Service(0)
        self.addCleanup(self.s.close)
        self.s.state = dict(canStart=True, canStop=False, nonce="current")

    def request(self, path, payload=None, auth=True, **headers):
        conn = http.client.HTTPConnection(self.s.host, timeout=3)
        try:
            if auth:
                headers["Authorization"] = "Bearer " + self.s.token
            headers["Content-Type"] = "application/json"
            conn.request("POST" if payload else "GET", path,
                         json.dumps(payload) if payload else None, headers)
            res = conn.getresponse()
            data = res.read()
            self.assertNotIn(self.s.token.encode(), data)
            return res.status
        finally:
            conn.close()

    def test_access(self):
        self.assertEqual(self.s.http.server_address[0], "127.0.0.1")
        for asset in ("/", "/themes.json", "/app.js", "/app.css", "/logo.svg"):
            self.assertEqual(self.request(asset, auth=False), 200)
        self.assertEqual(self.request("/api/state", auth=False), 401)
        self.assertEqual(self.request("/api/state", Origin="https://example.com"), 403)
        self.assertEqual(self.request("/api/state", Host="example.com"), 403)
        self.assertEqual(self.request("/api/state"), 200)
        self.assertEqual(self.request("/config.json"), 404)

    def test_console_uses_desktop_product_identity(self):
        page = self.s.assets["/"][0].decode()
        self.assertIn(f"<title>{APP_DISPLAY_NAME} · 训练控制台</title>", page)
        self.assertIn(f"<strong>{APP_DISPLAY_NAME} ", page)
        self.assertNotIn("{{APP_DISPLAY_NAME}}", page)

    def test_limited_commands(self):
        for epochs in (False, -1, 1001, 0, "1", 1.5):
            self.assertEqual(self.request("/api/start", dict(nonce="current", epochs=epochs)), 400)
        start = dict(nonce="current", epochs=1)
        self.assertEqual(self.request("/api/start", dict(start, model="other.pt")), 400)
        self.assertEqual(self.request("/api/start", dict(start, nonce="previous")), 409)
        self.assertEqual(self.request("/api/stop", dict(nonce="current")), 409)
        self.assertTrue(self.s.commands.empty())
        self.assertEqual(self.request("/api/start", start), 202)
        self.assertEqual(self.request("/api/start", start), 409)
        self.assertEqual(self.s.commands.get_nowait(), start)
