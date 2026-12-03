import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from backend import main


class FetchLatencyTests(unittest.TestCase):
    def test_recent_matching_run_without_discussions_is_not_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(main, 'DB', Path(directory) / 'test.db'):
                main.store([], 'delimitation bill', [], '', '', 'test')

                result = main.cached_fetch('delimitation bill', [], '', '')

        self.assertIsNone(result)

    def test_recent_matching_run_returns_cached_media_without_network_calls(self):
        article = (
            'https://indianexpress.com/article/delimitation',
            'Delimitation bill debate shapes Parliament seat allocation',
            'indianexpress.com',
            '2026-12-01T10:00:00+00:00',
            'en',
            '',
            'delimitation bill',
            '2026-12-01T10:00:00+00:00',
        )
        video = {
            'video_id': 'abcdefghijk',
            'title': 'Delimitation bill debate explained',
            'channel': 'News',
        }
        discussion = {
            'source': 'hackernews',
            'url': 'https://news.ycombinator.com/item?id=123',
            'title': 'Delimitation bill debate explained',
            'snippet': '',
        }

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(main, 'DB', Path(directory) / 'test.db'):
                run_id, kept, _ = main.store(
                    [article], 'delimitation bill', ['indianexpress.com'], '', '', 'test'
                )
                main.store_videos([video], 'delimitation bill', run_id)
                main.store_discussions([discussion], 'delimitation bill', run_id)
                with (
                    patch.object(main, 'gdelt', side_effect=AssertionError('unexpected fetch')),
                    patch.object(main, 'rss', side_effect=AssertionError('unexpected fetch')),
                    patch.object(main, 'fetch_youtube_videos', side_effect=AssertionError('unexpected fetch')),
                    patch.object(main, 'fetch_public_opinion_rss', side_effect=AssertionError('unexpected fetch')),
                    patch.object(main, 'fetch_hn_discussions', side_effect=AssertionError('unexpected fetch')),
                ):
                    result = main.fetch({
                        'query': 'delimitation bill',
                        'domains': ['indianexpress.com'],
                    })

        self.assertEqual(kept, 1)
        self.assertTrue(result['cached'])
        self.assertEqual(result['run_id'], run_id)
        self.assertEqual(result['videos'], 1)
        self.assertEqual(result['discussions'], 1)

    def test_external_fetchers_start_concurrently_and_store_as_one_run(self):
        barrier = threading.Barrier(6)
        started = set()
        lock = threading.Lock()

        def wait_for_peers(name, result):
            with lock:
                started.add(name)
            barrier.wait(timeout=2)
            return result

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(main, 'DB', Path(directory) / 'test.db'):
                with (
                    patch.object(main, 'gdelt', side_effect=lambda *args: wait_for_peers('gdelt', ([], 'test'))),
                    patch.object(main, 'rss', side_effect=lambda *args: wait_for_peers('rss', [])),
                    patch.object(main, 'fetch_youtube_videos', side_effect=lambda *args: wait_for_peers('youtube', ([], None))),
                    patch.object(main, 'fetch_public_opinion_rss', side_effect=lambda *args: wait_for_peers('public', ([], None))),
                    patch.object(main, 'fetch_indexed_public_opinion', side_effect=lambda *args: wait_for_peers('indexed', ([], None))),
                    patch.object(main, 'fetch_hn_discussions', side_effect=lambda *args: wait_for_peers('hn', ([], None))),
                ):
                    result = main.fetch({
                        'query': 'delimitation bill',
                        'force_refresh': True,
                    })

                c = main.conn()
                try:
                    persisted = c.execute(
                        'SELECT topic,count FROM runs WHERE id=?', (result['run_id'],)
                    ).fetchone()
                    journal_mode = c.execute('PRAGMA journal_mode').fetchone()[0]
                finally:
                    c.close()

        self.assertEqual(started, {'gdelt', 'rss', 'youtube', 'public', 'indexed', 'hn'})
        self.assertEqual(tuple(persisted), ('delimitation bill', 0))
        self.assertEqual(journal_mode.lower(), 'wal')


if __name__ == '__main__':
    unittest.main()
