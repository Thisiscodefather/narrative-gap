import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from backend import main


class ContextAndDiscussionTests(unittest.TestCase):
    def test_wikipedia_context_is_cached_and_includes_latest_coverage(self):
        article = (
            'https://example.com/human-trafficking',
            'Human trafficking victims seek stronger protections',
            'example.com',
            '2026-12-01T10:00:00+00:00',
            'en',
            '',
            'human trafficking',
            '2026-12-01T10:00:00+00:00',
        )
        search_response = Mock()
        search_response.json.return_value = {'query': {'search': [{'title': 'Human trafficking'}]}}
        summary_response = Mock()
        summary_response.json.return_value = {
            'title': 'Human trafficking',
            'description': 'A form of exploitation',
            'extract': 'Human trafficking is the trade of people for exploitation. It can take many forms.',
            'thumbnail': {'source': 'https://upload.wikimedia.org/example.jpg'},
            'content_urls': {'desktop': {'page': 'https://en.wikipedia.org/wiki/Human_trafficking'}},
        }

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(main, 'DB', Path(directory) / 'test.db'):
                _, _, _ = main.store([article], 'human trafficking', [], '', '', 'test')
                with patch.object(main.requests, 'get', side_effect=[search_response, summary_response]) as get:
                    result = main.api_context('human trafficking')
                    cached = main.api_context('human trafficking')

        self.assertTrue(result['available'])
        self.assertEqual(result['title'], 'Human trafficking')
        self.assertEqual(result['snapshot']['latest_headline'], article[1])
        self.assertIn('victims', result['snapshot']['terms'])
        self.assertEqual(cached['extract'], result['extract'])
        self.assertEqual(get.call_count, 2)
        self.assertEqual(get.call_args_list[0].kwargs['params']['srlimit'],5)

    def test_big_boss_context_ranks_indian_reality_show_above_film(self):
        candidates = [
            {'title':'The Big Boss','snippet':'A 1971 Hong Kong martial arts film starring Bruce Lee.'},
            {'title':'Bigg Boss','snippet':'An Indian reality competition television franchise and show.'},
        ]
        headlines = [
            'Bigg Boss contestant receives a surprise eviction',
            'Big Boss 20 promo features a new television season',
            'The Big Boss at MU was sacked',
        ]

        ranked = main.rank_wikipedia_candidates('big boss',candidates,headlines)

        self.assertEqual(ranked[0]['title'],'Bigg Boss')
        self.assertTrue(main.relevant(headlines[0],'big boss'))
        self.assertFalse(main.relevant(headlines[2],'big boss'))

    def test_wikipedia_context_returns_clickable_alternatives_and_switches(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(main, 'DB', Path(directory) / 'test.db'):
                search = Mock()
                search.json.return_value = {'query': {'search': [
                    {'title':'The Big Boss','snippet':'A Hong Kong film starring Bruce Lee.'},
                    {'title':'Bigg Boss','snippet':'An Indian reality television show franchise.'},
                ]}}
                film_summary = Mock()
                film_summary.json.return_value = {'extract':'The Big Boss is a Hong Kong martial arts film.', 'description':'1971 film'}
                show_summary = Mock()
                show_summary.json.return_value = {'extract':'Bigg Boss is an Indian reality television franchise.', 'description':'Indian television franchise'}
                with patch.object(main.requests,'get',side_effect=[search,show_summary,film_summary]) as get:
                    result=main.api_context('big boss')
                    selected=main.api_context('big boss',candidate='The Big Boss')

        self.assertEqual(result['title'],'Bigg Boss')
        self.assertIn('The Big Boss',result['alternatives'])
        self.assertEqual(selected['title'],'The Big Boss')
        self.assertIn('srlimit',get.call_args_list[0].kwargs['params'])
        self.assertEqual(get.call_args_list[0].kwargs['params']['srlimit'],5)

    def test_hacker_news_is_tech_only_phrase_exact_and_time_bounded(self):
        response = Mock()
        response.json.return_value = {
            'hits': [
                {
                    'objectID': '12345',
                    'story_title': 'Machine learning tools in current research',
                    'comment_text': 'An overview of machine learning systems.',
                    'author': 'reader1',
                    'points': 7,
                    'created_at': '2026-12-01T10:00:00Z',
                },
                {
                    'objectID': '67890',
                    'title': 'Machine systems can learn from data',
                    'comment_text': 'A discussion about model evaluation.',
                    'author': 'reader2',
                    'created_at': '2026-12-01T10:00:00Z',
                },
                {
                    'objectID': '54321',
                    'title': 'Machine learning was discussed years ago',
                    'comment_text': 'An old discussion.',
                    'created_at': '2015-04-26T20:40:17Z',
                },
            ]
        }

        with patch.object(main.requests, 'get', return_value=response) as get:
            items, error = main.fetch_hn_discussions('machine learning','2026-11-25','2026-12-02')

        self.assertIsNone(error)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]['url'], 'https://news.ycombinator.com/item?id=12345')
        self.assertEqual(items[0]['author'], 'reader1')
        self.assertEqual(items[0]['points'], 7)
        self.assertIn('"machine learning"',get.call_args.kwargs['params']['query'])
        self.assertEqual(get.call_args.kwargs['params']['tags'], '(story,comment)')

    def test_hacker_news_is_not_queried_for_non_tech_topics(self):
        with patch.object(main.requests, 'get') as get:
            items, error = main.fetch_hn_discussions('big boss')

        self.assertEqual(items, [])
        self.assertIsNone(error)
        get.assert_not_called()

    def test_google_news_discussion_links_decode_to_original_platform_url(self):
        source_url = 'https://news.google.com/rss/articles/article-token?oc=5'
        original_url = 'https://www.reddit.com/r/worldnews/comments/abc123/thread'
        page = SimpleNamespace(text='data-n-a-sg="signature" data-n-a-ts="123456"', raise_for_status=Mock())
        payload = json.dumps(['garturlres', original_url, 1])
        response = SimpleNamespace(
            text=")]}'\n" + json.dumps([['wrb.fr', 'Fbv4je', payload, 'generic', '0']]),
            raise_for_status=Mock(),
        )
        session = Mock()
        session.get.return_value = page
        session.post.return_value = response

        with patch.object(main.requests, 'Session', return_value=session):
            links = main.resolve_public_opinion_urls([source_url])

        self.assertEqual(links[source_url], original_url)
        session.post.assert_called_once()

    def test_public_opinion_rss_decodes_and_keeps_recent_relevant_reddit_item(self):
        source_url = 'https://news.google.com/rss/articles/article-token?oc=5'
        original_url = 'https://www.reddit.com/r/biggboss/comments/abc123/thread'
        xml = f"""<rss><channel><item>
          <title>Bigg Boss contestants discuss the latest episode</title>
          <link>{source_url}</link>
          <description>Fans discuss Bigg Boss.</description>
          <pubDate>Tue, 01 Dec 2026 10:00:00 GMT</pubDate>
          <source url="https://www.reddit.com">Reddit</source>
        </item></channel></rss>""".encode()
        rss_response = SimpleNamespace(content=xml, raise_for_status=Mock())
        page = SimpleNamespace(text='data-n-a-sg="signature" data-n-a-ts="123456"', raise_for_status=Mock())
        payload = json.dumps(['garturlres', original_url, 1])
        decode_response = SimpleNamespace(
            text=")]}'\n" + json.dumps([['wrb.fr', 'Fbv4je', payload, 'generic', '0']]),
            raise_for_status=Mock(),
        )
        session = Mock()
        session.get.return_value = page
        session.post.return_value = decode_response

        with patch.object(main.requests, 'get', return_value=rss_response), patch.object(
            main.requests, 'Session', return_value=session
        ):
            items, error = main.fetch_public_opinion_rss('big boss', '2026-12-01', '2026-12-02')

        self.assertIsNone(error)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]['url'], original_url)
        self.assertEqual(items[0]['source'], 'reddit')

    def test_reddit_and_quora_rss_require_relevance_and_use_direct_links(self):
        xml = b"""<rss><channel>
          <item><title>Human trafficking survivors discuss a new report</title>
          <link>https://www.reddit.com/r/worldnews/comments/abc123/thread/</link>
          <description>Community discussion about human trafficking.</description>
          <pubDate>Tue, 01 Dec 2026 10:00:00 GMT</pubDate></item>
          <item><title>What can stop human trafficking?</title>
          <link>https://www.quora.com/What-can-stop-human-trafficking</link>
          <description>Opinions on preventing human trafficking.</description>
          <pubDate>Tue, 01 Dec 2026 10:00:00 GMT</pubDate></item>
          <item><title>AI tools reshape software development</title>
          <link>https://www.reddit.com/r/technology/comments/def456/thread/</link>
          <description>Community discussion about coding.</description>
          <pubDate>Tue, 01 Dec 2026 10:00:00 GMT</pubDate></item>
          <item><title>Human trafficking survivors discuss a report</title>
          <link>https://www.quora.com/old-human-trafficking-report</link>
          <description>Older discussion.</description>
          <pubDate>Tue, 01 Dec 2020 10:00:00 GMT</pubDate></item>
        </channel></rss>"""
        response = SimpleNamespace(content=xml, raise_for_status=Mock())

        with patch.object(main.requests, 'get', return_value=response) as get:
            items, error = main.fetch_public_opinion_rss('human trafficking', '2026-12-01', '2026-12-02')

        self.assertIsNone(error)
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0]['subreddit'], 'r/worldnews')
        self.assertEqual({item['source'] for item in items},{'reddit','quora'})
        self.assertTrue(items[0]['url'].startswith('https://www.reddit.com/'))
        self.assertIn('site:reddit.com', get.call_args.kwargs['params']['q'])
        self.assertIn('site:quora.com', get.call_args.kwargs['params']['q'])
        self.assertNotIn('after:', get.call_args.kwargs['params']['q'])
        self.assertEqual(get.call_args.kwargs['params']['hl'],'en-IN')

    def test_indexed_opinion_search_collects_instagram_snippets(self):
        response = SimpleNamespace(
            text="""<div class="result">
              <a class="result__a" href="https://www.instagram.com/reel/example/">Gullu fans react to latest reels</a>
              <a class="result__snippet">Public discussion around Gullu has 120 comments.</a>
            </div>""",
            raise_for_status=Mock(),
        )

        with patch.object(main.requests, 'get', return_value=response) as get:
            items, error = main.fetch_indexed_public_opinion('gullu')

        self.assertIsNone(error)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]['source'], 'instagram')
        self.assertEqual(items[0]['engagement'], '120 comments')
        self.assertEqual(get.call_count, 3)
        self.assertIn('site:instagram.com',get.call_args_list[0].kwargs['params']['q'])
        self.assertIn('120 comments',items[0]['snippet'])

    def test_indexed_opinion_search_reports_duckduckgo_challenge(self):
        response = SimpleNamespace(
            status_code=202,
            text='Unfortunately, bots use DuckDuckGo too.',
            raise_for_status=Mock(),
        )

        with patch.object(main.requests, 'get', return_value=response):
            items, error = main.fetch_indexed_public_opinion('delimitation bill')

        self.assertEqual(items, [])
        self.assertEqual(error, 'Indexed public-opinion search unavailable.')

    def test_short_query_context_explains_which_entity_was_selected(self):
        ranked = [
            {'title': 'Bigg Boss 20', 'snippet': 'Indian reality television season', 'score': 15},
            {'title': 'Gullu (film)', 'snippet': 'Indian comedy film', 'score': 3},
        ]

        note = main.context_disambiguation(
            'gullu', ranked, ranked[0], ['Bigg Boss 20 housemates discuss the new season']
        )

        self.assertIn('Several distinct entities match', note)
        self.assertIn('Bigg Boss 20', note)
        self.assertIn('retrieved headline context', note)
        switched_note = main.context_disambiguation('gullu', ranked, ranked[1], ['Bigg Boss 20 housemates discuss the new season'])
        self.assertIn('You selected Gullu (film)', switched_note)
        self.assertNotIn('best match', switched_note)

    def test_instagram_and_youtube_public_opinions_are_stored(self):
        items = [
            {
                'source': 'instagram',
                'url': 'https://www.instagram.com/reel/example/',
                'title': 'Gullu fans react to latest reels',
                'snippet': 'Public opinion on Gullu.',
                'engagement': '120 comments',
            },
            {
                'source': 'youtube',
                'url': 'https://www.youtube.com/watch?v=abcdefghijk',
                'title': 'Gullu discussion and reaction',
                'snippet': 'A video about Gullu.',
            },
        ]

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(main, 'DB', Path(directory) / 'test.db'):
                run_id, _, _ = main.store([], 'gullu', [], '', '', 'test')
                count = main.store_discussions(items, 'gullu', run_id)
                result = main.api_discussions('gullu', run_id)

        self.assertEqual(count, 2)
        self.assertEqual({item['source'] for item in result['items']}, {'instagram', 'youtube'})
        instagram = next(item for item in result['items'] if item['source'] == 'instagram')
        self.assertEqual(instagram['engagement'], '120 comments')
        self.assertIn(instagram['tone'], {'Positive', 'Neutral', 'Negative'})

    def test_big_boss_aliases_are_queried_separately_for_google_rss(self):
        empty = SimpleNamespace(content=b'<rss><channel /></rss>', raise_for_status=Mock())
        matching = SimpleNamespace(
            content=b"""<rss><channel>
              <item><title>Bigg Boss contestants discuss the latest episode</title>
              <link>https://www.reddit.com/r/biggboss/comments/abc123/thread/</link>
              <description>Fans discuss Bigg Boss.</description>
              <pubDate>Tue, 01 Dec 2026 10:00:00 GMT</pubDate></item>
            </channel></rss>""",
            raise_for_status=Mock(),
        )

        with patch.object(main.requests, 'get', side_effect=[empty, matching]) as get:
            items, error = main.fetch_public_opinion_rss('big boss', '2026-12-01', '2026-12-02')

        self.assertIsNone(error)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]['source'], 'reddit')
        self.assertEqual(get.call_count, 2)
        queries = [call.kwargs['params']['q'] for call in get.call_args_list]
        self.assertIn('"big boss"', queries[0])
        self.assertIn('"bigg boss"', queries[1])
        self.assertNotIn('"big boss" OR "bigg boss"', ' '.join(queries))

    def test_discussion_storage_is_topic_filtered_and_returns_sentiment_comparison(self):
        items = [
            {
                'source': 'hackernews',
                'url': 'https://news.ycombinator.com/item?id=123',
                'title': 'Human trafficking protections debated',
                'snippet': 'Human trafficking must be prevented.',
                'author': 'reader',
                'points': 5,
                'published': '2026-12-01T10:00:00+00:00',
            },
            {
                'source': 'hackernews',
                'url': 'https://news.ycombinator.com/item?id=456',
                'title': 'Cricket season begins',
                'snippet': 'A sports discussion.',
            },
            {
                'source': 'quora',
                'url': 'https://www.quora.com/How-can-human-trafficking-be-prevented',
                'title': 'How can human trafficking be prevented?',
                'snippet': 'Community responses discuss prevention.',
            },
        ]

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(main, 'DB', Path(directory) / 'test.db'):
                run_id, _, _ = main.store([], 'human trafficking', [], '', '', 'test')
                count = main.store_discussions(items, 'human trafficking', run_id)
                result = main.api_discussions('human trafficking', run_id)

        self.assertEqual(count, 2)
        self.assertEqual(len(result['items']), 2)
        self.assertIn('quora', {item['source'] for item in result['items']})
        self.assertIn(result['items'][0]['tone'], {'Positive', 'Neutral', 'Negative'})
        self.assertIsNone(result['sentiment']['press'])
        self.assertIsNotNone(result['sentiment']['public'])
        self.assertIsNone(result['sentiment']['gap'])


if __name__ == '__main__':
    unittest.main()
