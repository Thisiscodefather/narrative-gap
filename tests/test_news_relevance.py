import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from backend import main


class NewsRelevanceTests(unittest.TestCase):
    def test_google_news_query_quotes_topic_and_scopes_site(self):
        self.assertEqual(
            main.google_news_query('"delimitation bill"', 'indianexpress.com', '', ''),
            '"delimitation bill" site:indianexpress.com',
        )

    def test_big_boss_query_includes_spelling_variant_and_indian_rss_locale(self):
        response = SimpleNamespace(content=b'<rss><channel/></rss>', raise_for_status=Mock())
        with patch.object(main.requests,'get',return_value=response) as get:
            main.rss('big boss',[], '', '')

        params=get.call_args.kwargs['params']
        self.assertIn('"big boss"',params['q'])
        self.assertIn('"bigg boss"',params['q'])
        self.assertEqual((params['hl'],params['gl'],params['ceid']),('en-IN','IN','IN:en'))
        self.assertTrue(main.relevant('Bigg Boss contestant joins the Indian television season','big boss'))
        self.assertFalse(main.relevant('The real reason why the big boss at MU was sacked','big boss'))

    def test_gdelt_results_require_relevant_headline_and_requested_domain(self):
        records = {
            'articles': [
                {
                    'url': 'https://indianexpress.com/article/a',
                    'title': 'Delimitation debate shapes Parliament seat allocation',
                    'domain': 'indianexpress.com',
                    'seendate': '20261201100000',
                },
                {
                    'url': 'https://indianexpress.com/article/b',
                    'title': 'IND vs NZ: India alive in Christchurch after win',
                    'domain': 'indianexpress.com',
                    'seendate': '20261201100000',
                },
                {
                    'url': 'https://thehindu.com/article/c',
                    'title': 'Delimitation debate shapes Parliament seat allocation',
                    'domain': 'thehindu.com',
                    'seendate': '20261201100000',
                },
            ]
        }

        result = main.gdelt_rows(records, 'delimitation bill', ['indianexpress.com'])

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0][2], 'indianexpress.com')

    def test_rss_filters_each_site_and_unrelated_headlines(self):
        def fake_get(_url, params, timeout):
            site = params['q'].split('site:', 1)[1]
            xml = f"""<rss><channel>
                <item><title>Delimitation debate shapes Parliament seat allocation</title>
                <link>https://news.google.com/rss/articles/{site}/story</link>
                <source url="https://{site}">Source</source>
                <pubDate>Mon, 30 Nov 2026 10:00:00 GMT</pubDate></item>
                <item><title>IND vs NZ: India alive in Christchurch after win</title>
                <link>https://news.google.com/rss/articles/{site}/unrelated</link>
                <source url="https://{site}">Source</source>
                <pubDate>Mon, 30 Nov 2026 10:00:00 GMT</pubDate></item>
            </channel></rss>"""
            return SimpleNamespace(content=xml.encode(), raise_for_status=Mock())

        with patch.object(main.requests, 'get', side_effect=fake_get) as request:
            result = main.rss(
                'delimitation bill',
                ['indianexpress.com', 'thehindu.com'],
                '',
                '',
            )

        self.assertEqual([call.kwargs['params']['q'] for call in request.call_args_list], [
            '"delimitation bill" site:indianexpress.com',
            '"delimitation bill" site:thehindu.com',
        ])
        self.assertEqual({row[2] for row in result}, {'indianexpress.com', 'thehindu.com'})
        self.assertEqual(len(result), 2)

    def test_storage_and_analytics_exclude_unrelated_and_other_topics(self):
        relevant = (
            'https://indianexpress.com/article/a',
            'Delimitation debate shapes Parliament seat allocation',
            'indianexpress.com',
            '2026-12-01T10:00:00+00:00',
            'en',
            '',
            'delimitation bill',
            '2026-12-01T10:00:00+00:00',
        )
        unrelated = (
            'https://indianexpress.com/article/b',
            'IND vs NZ: India alive in Christchurch after win',
            'indianexpress.com',
            '2026-12-01T10:00:00+00:00',
            'en',
            '',
            'delimitation bill',
            '2026-12-01T10:00:00+00:00',
        )
        climate = (
            'https://thehindu.com/article/c',
            'Climate policy shifts power grid planning',
            'thehindu.com',
            '2026-12-01T10:00:00+00:00',
            'en',
            '',
            'climate policy',
            '2026-12-01T10:00:00+00:00',
        )

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(main, 'DB', Path(directory) / 'test.db'):
                run_id, kept, _ = main.store(
                    [relevant, unrelated], 'delimitation bill',
                    ['indianexpress.com'], '', '', 'test',
                )
                main.store([climate], 'climate policy', ['thehindu.com'], '', '', 'test')

                analytics = main.overview('delimitation bill')

        self.assertEqual(kept, 1)
        self.assertEqual(analytics['total'], 1)
        self.assertEqual(analytics['recent'][0]['run_id'], run_id)
        self.assertIn(analytics['recent'][0]['tone'], {'Positive', 'Neutral', 'Negative'})


if __name__ == '__main__':
    unittest.main()
