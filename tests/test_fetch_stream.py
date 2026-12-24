"""Twitch chat replay fetch tests (built-in GraphQL, no network)."""

import io
import json
import tempfile
import unittest
from pathlib import Path

from src import fetch_stream


def _page(edges, has_next):
    return json.dumps([{"data": {"video": {"comments": {
        "edges": edges,
        "pageInfo": {"hasNextPage": has_next},
    }}}}]).encode()


def _edge(cursor, offset, user, text):
    return {"cursor": cursor, "node": {
        "contentOffsetSeconds": offset,
        "commenter": {"login": user.lower(), "displayName": user},
        "message": {"fragments": [{"text": text}]},
    }}


class TestTwitchChat(unittest.TestCase):
    def test_vod_id_extraction(self):
        self.assertEqual(
            fetch_stream.twitch_vod_id(
                "https://www.twitch.tv/videos/2964920810?t=0h1m42s"),
            "2964920810")
        self.assertIsNone(fetch_stream.twitch_vod_id(
            "https://www.twitch.tv/somechannel"))

    def test_paginated_fetch_parses_messages(self):
        pages = [
            _page([_edge("c1", 5, "Alice", "hello"),
                   _edge("c2", 9, "Bob", "NO WAY")], True),
            _page([_edge("c3", 42, "Alice", "clip it")], False),
        ]
        calls = []

        def opener(request, timeout=None):
            calls.append(json.loads(request.data.decode()))
            return io.BytesIO(pages[len(calls) - 1])

        messages = fetch_stream.fetch_twitch_chat_messages(
            "123", opener=opener)
        self.assertEqual(
            [(m.time, m.user, m.message) for m in messages],
            [(5.0, "Alice", "hello"), (9.0, "Bob", "NO WAY"),
             (42.0, "Alice", "clip it")])
        # Second page paginates by cursor, not offset.
        self.assertEqual(calls[1][0]["variables"]["cursor"], "c2")
        self.assertEqual(
            calls[0][0]["operationName"], "VideoCommentsByOffsetOrCursor")

    def test_error_shape_raises_plain_runtime_error(self):
        def opener(request, timeout=None):
            return io.BytesIO(json.dumps(
                [{"errors": [{"message": "PersistedQueryNotFound"}]}]
            ).encode())

        with self.assertRaises(RuntimeError):
            fetch_stream.fetch_twitch_chat_messages("123", opener=opener)


class TestSourceMetadata(unittest.TestCase):
    def test_category_flows_for_auto_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "vid.mp4"
            (Path(tmp) / "vid.info.json").write_text(json.dumps({
                "title": "IRL day", "channel": "Someone",
                "extractor_key": "Youtube",
                "categories": ["Travel & Events"]}))
            meta = fetch_stream.load_source_metadata(video)
        self.assertEqual(meta["category"], "Travel & Events")
        self.assertEqual(meta["categories"], ["Travel & Events"])
        self.assertEqual(meta["source_title"], "IRL day")

    def test_missing_sidecar_is_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(
                fetch_stream.load_source_metadata(Path(tmp) / "x.mp4"), {})


if __name__ == "__main__":
    unittest.main()
