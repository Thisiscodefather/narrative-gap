import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import requests

from backend import main


class VideoAndSuggestionTests(unittest.TestCase):
    def test_suggest_returns_at_most_eight_google_results(self):
        response = Mock()
        response.json.return_value = [
            'delimitation',
            [f'delimitation topic {i}' for i in range(10)],
        ]

        with patch.object(main.requests, 'get', return_value=response) as get:
            result = main.suggest('delimitation')

        self.assertEqual(len(result), 8)
        self.assertEqual(result[0], 'delimitation topic 0')
        self.assertEqual(get.call_args.kwargs['timeout'], 3)

    def test_suggest_falls_back_to_recent_stored_topics_offline(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(main, 'DB', Path(directory) / 'test.db'):
                main.store([], 'delimitation bill', [], '', '', 'test')
                with patch.object(main.requests, 'get', side_effect=requests.Timeout):
                    result = main.suggest('delimitation')

        self.assertEqual(result, ['delimitation bill'])

    def test_youtube_search_parser_keeps_relevant_real_video_metadata(self):
        payload = {
            'contents': [
                {
                    'videoRenderer': {
                        'videoId': 'abcdefghijk',
                        'title': {'runs': [{'text': 'Delimitation debate in Parliament'}]},
                        'ownerText': {'runs': [{'text': 'Example News'}]},
                        'publishedTimeText': {'simpleText': '2 hours ago'},
                    }
                },
                {
                    'videoRenderer': {
                        'videoId': 'lmnopqrstuv',
                        'title': {'runs': [{'text': 'India wins cricket match'}]},
                        'ownerText': {'runs': [{'text': 'Sports Channel'}]},
                    }
                },
            ]
        }

        result = main.parse_youtube_search(
            f'var ytInitialData = {json.dumps(payload)};</script>',
            'delimitation bill',
        )

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['url'], 'https://www.youtube.com/watch?v=abcdefghijk')
        self.assertEqual(result[0]['channel'], 'Example News')
        self.assertEqual(result[0]['published'], '2 hours ago')

    def test_fetch_persists_relevant_video_rows_with_the_article_run(self):
        video = {
            'video_id': 'abcdefghijk',
            'url': 'https://www.youtube.com/watch?v=abcdefghijk',
            'title': 'Delimitation debate in Parliament',
            'channel': 'Example News',
            'published': '2 hours ago',
        }
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(main, 'DB', Path(directory) / 'test.db'):
                with patch.object(main, 'gdelt', return_value=([], 'gdelt')):
                    with patch.object(main, 'rss', return_value=[]):
                        with patch.object(main, 'fetch_youtube_videos', return_value=([video], None)):
                            with patch.object(main, 'fetch_discussions', return_value=([], None)):
                                with patch.object(main, 'fetch_indexed_public_opinion', return_value=([], None)):
                                    result = main.fetch({'query': 'delimitation bill'})

                records = main.api_videos('delimitation bill', result['run_id'])

        self.assertEqual(result['videos'], 1)
        self.assertIsNone(result['video_error'])
        self.assertEqual(records[0]['video_id'], 'abcdefghijk')
        self.assertEqual(records[0]['run_id'], result['run_id'])


if __name__ == '__main__':
    unittest.main()
