"""Narrative Gap — resilient live news and comparative analysis API."""
from __future__ import annotations
import csv, html, io, json, logging, re, sqlite3
from concurrent.futures import ThreadPoolExecutor
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
from pathlib import Path
from threading import Lock
from urllib.parse import urlparse, urlunparse, parse_qsl, parse_qs, urlencode, quote
import requests
from bs4 import BeautifulSoup
from dateutil import parser as dateparser
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer as NltkSentimentIntensityAnalyzer
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer as BundledSentimentIntensityAnalyzer

ROOT=Path(__file__).resolve().parent.parent; DB=ROOT/'data.db'; GDELT='https://api.gdeltproject.org/api/v2/doc/doc'; RSS='https://news.google.com/rss/search'; YOUTUBE='https://www.youtube.com/results'; WIKIPEDIA_SEARCH='https://en.wikipedia.org/w/api.php'; WIKIPEDIA_SUMMARY='https://en.wikipedia.org/api/rest_v1/page/summary/'; HN_SEARCH='https://hn.algolia.com/api/v1/search'
STOP=set('a an the and or of to in on for with at by from as is are was were be been it its this that these those after before over under into about amid says say said new has have had will would not no but if than then up out vs via how why what who when where more most their his her they you we our your can could may might also one two latest live news report reports'.split())
QUERY_FILLER=STOP | {'bill','news','article','update','updates','today','latest'}
BIG_BOSS_ALIASES={'big boss','bigg boss'}
BIG_BOSS_SHOW_CUES={'actress','actor','audition','captain','colors','contestant','eliminated','elimination','episode','evicted','eviction','fame','hindi','host','housemate','india','indian','jiocinema','jiohotstar','kannada','muthukumaran','nomination','promo','reality','salman','season','show','tamil','telugu','television','tv','winner','wildcard'}
INDIAN_CONTEXT_KEYWORDS={'act','bill','election','india','indian','ministry','parliament','reality','show','television','tv'}
TECH_TOPIC_PHRASES={'ai','artificial intelligence','blockchain','cloud computing','computer science','cybersecurity','data science','deep learning','developer','machine learning','open source','programming','python','software','software engineering','technology'}
FOREIGN_NEWS_DOMAINS={'aljazeera.com','bbc.co.uk','bbc.com','cnn.com','reuters.com','theguardian.com'}
logger=logging.getLogger(__name__); analyzer=BundledSentimentIntensityAnalyzer(); app=FastAPI(title='Narrative Gap')
fetch_executor=ThreadPoolExecutor(max_workers=6,thread_name_prefix='narrative-fetch')
db_init_lock=Lock(); initialized_databases=set()

@app.exception_handler(Exception)
async def unhandled_exception(request: Request, exc: Exception):
 """Ensure client-side fetch callers always receive JSON for unexpected failures."""
 return JSONResponse(status_code=500,content={'detail':f'{type(exc).__name__}: {str(exc)}'})

def conn():
 c=sqlite3.connect(DB,timeout=5.0);c.row_factory=sqlite3.Row;c.execute('PRAGMA busy_timeout=5000')
 database_key=str(Path(DB).resolve())
 if database_key not in initialized_databases:
  with db_init_lock:
   if database_key not in initialized_databases:
    c.execute('PRAGMA journal_mode=WAL')
    c.executescript('CREATE TABLE IF NOT EXISTS runs(id INTEGER PRIMARY KEY AUTOINCREMENT,topic TEXT NOT NULL,domains TEXT,start TEXT,end TEXT,fetched TEXT NOT NULL,source TEXT,count INTEGER DEFAULT 0); CREATE TABLE IF NOT EXISTS articles(url TEXT PRIMARY KEY,title TEXT,domain TEXT,seen TEXT,language TEXT,country TEXT,topic TEXT,fetched TEXT,run_id INTEGER); CREATE TABLE IF NOT EXISTS videos(id INTEGER PRIMARY KEY AUTOINCREMENT,video_id TEXT NOT NULL,url TEXT NOT NULL,title TEXT NOT NULL,channel TEXT NOT NULL,published TEXT,topic TEXT NOT NULL,fetched TEXT NOT NULL,run_id INTEGER NOT NULL,UNIQUE(run_id,video_id)); CREATE INDEX IF NOT EXISTS videos_topic_run ON videos(topic,run_id); CREATE TABLE IF NOT EXISTS topic_context(topic TEXT PRIMARY KEY,title TEXT NOT NULL,description TEXT,extract TEXT NOT NULL,thumbnail TEXT,source_url TEXT NOT NULL,fetched TEXT NOT NULL); CREATE TABLE IF NOT EXISTS discussions(id INTEGER PRIMARY KEY AUTOINCREMENT,source TEXT NOT NULL,url TEXT NOT NULL,title TEXT NOT NULL,subreddit TEXT,author TEXT,points INTEGER,snippet TEXT,published TEXT,topic TEXT NOT NULL,fetched TEXT NOT NULL,run_id INTEGER NOT NULL,compound REAL NOT NULL,tone TEXT NOT NULL,engagement TEXT,UNIQUE(run_id,source,url)); CREATE INDEX IF NOT EXISTS discussions_topic_run ON discussions(topic,run_id);')
    discussion_cols={r[1] for r in c.execute('PRAGMA table_info(discussions)')}
    if 'engagement' not in discussion_cols:c.execute('ALTER TABLE discussions ADD COLUMN engagement TEXT')
    cols={r[1] for r in c.execute('PRAGMA table_info(articles)')}
    if 'run_id' not in cols:c.execute('ALTER TABLE articles ADD COLUMN run_id INTEGER')
    context_cols={r[1] for r in c.execute('PRAGMA table_info(topic_context)')}
    if 'run_id' not in context_cols:c.execute('ALTER TABLE topic_context ADD COLUMN run_id INTEGER')
    if 'alternatives' not in context_cols:c.execute("ALTER TABLE topic_context ADD COLUMN alternatives TEXT NOT NULL DEFAULT '[]'")
    c.execute("DELETE FROM articles WHERE title IS NULL OR length(trim(title)) < 12")
    for row in c.execute("SELECT url,title,topic FROM articles").fetchall():
     if not relevant(row['title'],row['topic']):c.execute("DELETE FROM articles WHERE url=?",(row['url'],))
    c.execute("UPDATE runs SET count=(SELECT count(*) FROM articles WHERE articles.run_id=runs.id)")
    c.commit();initialized_databases.add(database_key)
 c.execute('PRAGMA synchronous=NORMAL')
 return c
@app.on_event('startup')
def initialize_database():
 global analyzer
 c=conn();c.close()
 try:nltk.data.find('sentiment/vader_lexicon.zip')
 except LookupError:
  if not nltk.download('vader_lexicon',quiet=True):
   logger.warning('NLTK VADER lexicon unavailable; continuing with the bundled VADER lexicon')
   return
 analyzer=NltkSentimentIntensityAnalyzer()
def clean_url(x):
 p=urlparse(x or ''); q=[(k,v) for k,v in parse_qsl(p.query,keep_blank_values=True) if not(k.lower().startswith('utm_') or k.lower() in {'gclid','fbclid','ocid','cmpid'})];return urlunparse((p.scheme.lower(),p.netloc.lower(),p.path.rstrip('/'),'',urlencode(q),''))
def domain(x,f=''):
 raw=f or urlparse(x).netloc
 if '://' in raw: raw=urlparse(raw).netloc
 return raw.lower().replace('www.','').split(':')[0]
def title(x):
 raw=html.unescape(x or '')
 text=BeautifulSoup(raw,'html.parser').get_text(' ') if '<' in raw else raw
 return re.sub(r'\s+',' ',text).strip()
def core_terms(topic):
 return [w for w in re.findall(r"[a-z0-9]+",(topic or '').lower()) if w not in QUERY_FILLER]
def topic_variants(topic):
 value=re.sub(r'\s+',' ',normalize_topic(topic)).strip();folded=value.casefold()
 if folded=='big boss':return [value,'bigg boss']
 if folded=='bigg boss':return [value,'big boss']
 return [value]
def phrase_text(value):
 return re.sub(r'\s+',' ',re.sub(r'[^a-z0-9]+',' ',(value or '').casefold())).strip()
def is_big_boss_topic(topic):
 return phrase_text(topic) in BIG_BOSS_ALIASES
def exact_topic_phrase(text,topic):
 haystack=f" {phrase_text(text)} "
 return any(f" {phrase_text(variant)} " in haystack for variant in topic_variants(topic))
def is_tech_topic(topic):
 value=phrase_text(topic)
 words=set(value.split())
 return any(phrase in value.split() if ' ' not in phrase else phrase in value for phrase in TECH_TOPIC_PHRASES) or bool(words & {'ai','api','app','apps','chip','chips','code','coding','computer','computers','cyber','developer','developers','devops','gpu','gpus','llm','llms','linux','robotics','startup','startups','web','website'})
def relevant(text,topic):
 if is_big_boss_topic(topic):
  normalized=phrase_text(text)
  if not exact_topic_phrase(text,topic):return False
  has_g_spelling=' bigg boss ' in f' {normalized} '
  show_context=bool(set(normalized.split()) & BIG_BOSS_SHOW_CUES) or bool(re.search(r'\bbigg? boss (?:season )?\d{1,2}\b',normalized))
  return has_g_spelling or show_context
 terms=core_terms(topic);haystack=(text or '').lower()
 return bool(terms) and all(re.search(r'(?<!\w)'+re.escape(term)+r'(?!\w)',haystack) for term in terms)
def tone_label(score):
 return 'Positive' if score>=.05 else 'Negative' if score<=-.05 else 'Neutral'
def normalize_topic(topic):
 value=(topic or '').strip()
 return value[1:-1].strip() if len(value)>=2 and value[0]==value[-1]=='"' else value
def google_news_query(topic,target,start,end):
 variants=topic_variants(topic)
 q=' OR '.join(f'"{variant}"' for variant in variants)
 if len(variants)>1:q=f'({q})'
 if target:q+=f' site:{target}'
 if start:q+=' after:'+start
 if end:q+=' before:'+end
 return q
def iso(x):
 try:return dateparser.parse(x).astimezone(timezone.utc).isoformat()
 except Exception:return None
def bounds(start,end):
 now=datetime.now(timezone.utc);s=dateparser.parse(start).replace(tzinfo=timezone.utc) if start else now-timedelta(days=7);e=dateparser.parse(end).replace(tzinfo=timezone.utc) if end else now
 if e<s:raise HTTPException(400,'End date must follow start date.')
 return s,e
def gdelt_rows(data,topic,domains=None):
 out=[]
 for a in (data or {}).get('articles',[]) or []:
  u=clean_url(a.get('url'));t=title(a.get('title'));d=domain(u,a.get('domain',''));seen=iso(a.get('seendate'))
  if u and len(t)>=12 and len(t.split())>=3 and relevant(t,topic) and d and seen and (not domains or d in domains):out.append((u,t,d,seen,a.get('language',''),a.get('sourcecountry',''),topic,datetime.now(timezone.utc).isoformat()))
 return out
def rss(topic,domains,start,end):
 targets=domains or [''];out=[]
 for target in targets:
  q=google_news_query(topic,target,start,end)
  india_locale=not target or target not in FOREIGN_NEWS_DOMAINS
  locale={'hl':'en-IN','gl':'IN','ceid':'IN:en'} if india_locale else {'hl':'en-US','gl':'US','ceid':'US:en'}
  try:
   r=requests.get(RSS,params={'q':q,**locale},timeout=4.0);r.raise_for_status()
  except requests.RequestException:
   continue
  s=BeautifulSoup(r.content,'xml')
  for x in s.find_all('item'):
   t=title(x.title.get_text() if x.title else '');u=clean_url(x.link.get_text() if x.link else '');source=x.find('source');d=domain(u,source.get('url','') if source else '');seen=iso(x.pubDate.get_text() if x.pubDate else '')
   if len(t)>=12 and len(t.split())>=3 and relevant(t,topic) and u and d and seen and (not target or d==target):out.append((u,t,d,seen,'en','',topic,datetime.now(timezone.utc).isoformat()))
 return out
def recent_topics(query,limit=8):
 c=conn();found=[];seen=set()
 for row in c.execute('SELECT topic FROM runs WHERE topic LIKE ? ORDER BY id DESC LIMIT 50',(f'%{query}%',)):
  value=(row['topic'] or '').strip()
  if value and value.casefold() not in seen:seen.add(value.casefold());found.append(value)
 return found[:limit]
@app.get('/api/suggest')
def suggest(q:str=''):
 query=q.strip()
 if len(query)<2:return []
 try:
  r=requests.get('https://suggestqueries.google.com/complete/search',params={'client':'firefox','q':query},timeout=3);r.raise_for_status();payload=r.json()
  if not isinstance(payload,list) or len(payload)<2 or not isinstance(payload[1],list):raise ValueError('Unexpected Google autocomplete response.')
  suggestions=[];seen=set()
  for item in payload[1]:
   if not isinstance(item,str):continue
   value=item.strip()
   if value and value.casefold()!=query.casefold() and value.casefold() not in seen:seen.add(value.casefold());suggestions.append(value)
   if len(suggestions)==8:break
  if suggestions:return suggestions
 except (requests.RequestException,ValueError) as exc:
  logger.warning('Google autocomplete unavailable: %s',exc)
 return recent_topics(query)
def video_text(value):
 if not isinstance(value,dict):return ''
 if isinstance(value.get('simpleText'),str):return value['simpleText'].strip()
 runs=value.get('runs')
 if isinstance(runs,list):return ' '.join(x.get('text','').strip() for x in runs if isinstance(x,dict) and isinstance(x.get('text'),str)).strip()
 return ''
def video_engagement(item):
 return video_text(item.get('viewCountText')) or video_text(item.get('shortViewCountText'))
def video_renderers(value):
 if isinstance(value,dict):
  renderer=value.get('videoRenderer')
  if isinstance(renderer,dict):yield renderer
  for child in value.values():yield from video_renderers(child)
 elif isinstance(value,list):
  for child in value:yield from video_renderers(child)
def parse_youtube_search(content,topic):
 match=re.search(r'ytInitialData\s*=\s*(\{.*?\})\s*;',content,re.S)
 if not match:return []
 data=json.loads(match.group(1));found=[];seen=set()
 for item in video_renderers(data):
  video_id=item.get('videoId','')
  headline=video_text(item.get('title'))
  if not re.fullmatch(r'[A-Za-z0-9_-]{11}',video_id) or video_id in seen or not headline or not relevant(headline,topic):continue
  channel=video_text(item.get('ownerText')) or video_text(item.get('shortBylineText')) or video_text(item.get('longBylineText')) or 'YouTube'
  published=video_text(item.get('publishedTimeText')) or ''
  description=video_text(item.get('descriptionSnippet'))
  if not description:
   metadata=item.get('detailedMetadataSnippets',[])
   if isinstance(metadata,list):
    description=' '.join(video_text(value.get('snippetText')) for value in metadata if isinstance(value,dict)).strip()
  seen.add(video_id);found.append({'video_id':video_id,'url':f'https://www.youtube.com/watch?v={video_id}','title':headline,'channel':channel,'published':published,'description':description,'engagement':video_engagement(item),'topic':topic})
  if len(found)==8:break
 return found
def fetch_youtube_videos(topic):
 try:
  r=requests.get(YOUTUBE,params={'search_query':topic},headers={'User-Agent':'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/131 Safari/537.36'},timeout=4.0);r.raise_for_status()
 except requests.RequestException as exc:
  logger.warning('YouTube search unavailable for %r: %s',topic,exc)
  return [],'YouTube search unavailable.'
 try:result=parse_youtube_search(r.text,topic)
 except json.JSONDecodeError as exc:
  logger.warning('Could not parse YouTube search results for %r: %s',topic,exc)
  return [],'YouTube search results could not be parsed.'
 if not result and 'ytInitialData' not in r.text:
  logger.warning('YouTube search response did not contain results for %r.',topic)
  return [],'YouTube search response did not contain results.'
 return result,None
def store_videos(results,topic,run_id,connection=None):
 fetched=datetime.now(timezone.utc).isoformat();unique=[];seen=set()
 for video in results:
  if not isinstance(video,dict):continue
  video_id=video.get('video_id','');headline=video.get('title','')
  if not re.fullmatch(r'[A-Za-z0-9_-]{11}',video_id) or video_id in seen or not relevant(headline,topic):continue
  seen.add(video_id);unique.append((video_id,f'https://www.youtube.com/watch?v={video_id}',headline,video.get('channel') or 'YouTube',video.get('published') or '',topic,fetched,run_id))
 if not unique:return 0
 c=connection or conn();c.executemany('INSERT INTO videos(video_id,url,title,channel,published,topic,fetched,run_id) VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(run_id,video_id) DO UPDATE SET url=excluded.url,title=excluded.title,channel=excluded.channel,published=excluded.published,topic=excluded.topic,fetched=excluded.fetched',unique)
 if connection is None:c.commit();c.close()
 return len(unique)
def video_records(topic='',run_id=None,limit=1000):
 if not topic and not run_id:return []
 clauses=[];values=[]
 if topic:clauses.append('topic=?');values.append(topic)
 if run_id:clauses.append('run_id=?');values.append(run_id)
 c=conn();return [dict(x) for x in c.execute('SELECT video_id,url,title,channel,published,topic,run_id FROM videos WHERE '+' AND '.join(clauses)+' ORDER BY id DESC LIMIT ?',values+[min(max(limit,1),5000)])]
@app.get('/api/videos')
def api_videos(topic:str='',run_id:int|None=None,limit:int=1000):
 return video_records(topic,run_id,limit)
def resolve_public_opinion_urls(urls):
 def source_host(candidate):
  host=(urlparse(candidate).hostname or '').lower()
  return 'reddit' if host=='reddit.com' or host.endswith('.reddit.com') else 'quora' if host=='quora.com' or host.endswith('.quora.com') else ''
 def decode_parameters(source_url):
  parsed=urlparse(source_url)
  match=re.fullmatch(r'/rss/articles/([^/]+)',parsed.path) if parsed.hostname=='news.google.com' else None
  if not match:return None
  article_id=match.group(1);session=requests.Session()
  try:
   page=session.get(f'https://news.google.com/rss/articles/{article_id}',params={'hl':'en-IN','gl':'IN','ceid':'IN:en'},timeout=4.0)
   page.raise_for_status()
   signature=re.search(r'data-n-a-sg="([^"]+)"',page.text)
   timestamp=re.search(r'data-n-a-ts="([^"]+)"',page.text)
   if not signature or not timestamp:
    logger.info('Google News did not provide decode parameters for a public discussion link.')
    return None
   return source_url,article_id,timestamp.group(1),signature.group(1)
  except requests.RequestException as exc:
   logger.info('Could not load Google News decode parameters: %s',exc)
   return None
  finally:
   session.close()
 resolved={};pending=[]
 for url in dict.fromkeys(urls):
  if source_host(url):
   resolved[url]=clean_url(url)
  else:pending.append(url)
 if pending:
  decoded=[]
  with ThreadPoolExecutor(max_workers=min(6,len(pending))) as resolver:
   for future in [resolver.submit(decode_parameters,url) for url in pending]:
    try:
     value=future.result()
     if value:decoded.append(value)
    except (requests.RequestException,ValueError,TypeError) as exc:
     logger.info('Could not decode Google News discussion link: %s',exc)
  pending=decoded
 if not pending:
  return resolved
 context=[['X','X',['X','X'],None,None,1,1,'US:en',None,1,None,None,None,None,None,0,1],'X','X',1,[1,1,1],1,1,None,0,0,None,0]
 payloads=[]
 for index,(_,article_id,timestamp,signature) in enumerate(pending):
  inner=json.dumps(['garturlreq',context,article_id,int(timestamp) if timestamp.isdigit() else timestamp,signature],separators=(',',':'))
  payloads.append(['Fbv4je',inner,None,str(index)])
 session=requests.Session()
 try:
  response=session.post('https://news.google.com/_/DotsSplashUi/data/batchexecute',data={'f.req':json.dumps([payloads],separators=(',',':'))},headers={'Content-Type':'application/x-www-form-urlencoded;charset=UTF-8'},timeout=4.0)
  response.raise_for_status()
  body=response.text.split('\n\n',1)[-1].lstrip()
  if body.startswith(")]}'"):body=body.split('\n',1)[1] if '\n' in body else body[4:]
  rows=json.loads(body)
  ordered=[]
  for row in rows:
   if not isinstance(row,list) or len(row)<3 or not (row[0]=='wrb.fr' or row[1]=='Fbv4je'):continue
   value=json.loads(row[2]) if isinstance(row[2],str) else row[2]
   if not isinstance(value,list) or len(value)<2 or value[0]!='garturlres':continue
   request_id=next((str(cell) for cell in reversed(row[3:]) if cell is not None),None)
   ordered.append((request_id,value[1]))
  by_index={int(index):url for index,url in ordered if index is not None and index.isdigit()}
  if not by_index:
   by_index={index:url for index,(_,url) in enumerate(ordered)}
  for index,(source_url,_,_,_) in enumerate(pending):
   target=by_index.get(index,'')
   if source_host(target):resolved[source_url]=clean_url(target)
   elif target:logger.info('Google News discussion link resolved to an unexpected host.')
 except (requests.RequestException,ValueError,TypeError,IndexError) as exc:
  logger.info('Could not decode Google News public discussion links: %s',exc)
 finally:
  session.close()
 return resolved
def fetch_public_opinion_rss(topic,start='',end=''):
 variants=topic_variants(topic);start_dt,end_dt=discussion_bounds(start,end)
 found=[];seen=set();counts=Counter();errors=[]
 for variant in variants:
  if all(counts[source]>=8 for source in ('reddit','quora')):break
  query=f'"{variant}" (site:reddit.com OR site:quora.com)'
  try:
   r=requests.get(RSS,params={'q':query,'hl':'en-IN','gl':'IN','ceid':'IN:en'},timeout=4.0);r.raise_for_status()
  except requests.RequestException as exc:
   errors.append(exc)
   logger.warning('Reddit/Quora RSS unavailable for %r variant %r: %s',topic,variant,exc)
   continue
  for item in BeautifulSoup(r.content,'xml').find_all('item'):
   if all(counts[source]>=8 for source in ('reddit','quora')):break
   headline=title(item.title.get_text() if item.title else '')
   snippet=title(item.description.get_text() if item.description else '')
   if not headline or not exact_topic_phrase(f'{headline} {snippet}',topic) or not relevant(f'{headline} {snippet}',topic):continue
   source_tag=item.find('source')
   source_host=(urlparse(source_tag.get('url','')).hostname or '').lower() if source_tag else ''
   source_guess='reddit' if source_host=='reddit.com' or source_host.endswith('.reddit.com') else 'quora' if source_host=='quora.com' or source_host.endswith('.quora.com') else ''
   link=item.link.get_text().strip() if item.link else ''
   if not source_guess:
    link_host=(urlparse(link).hostname or '').lower()
    source_guess='reddit' if link_host=='reddit.com' or link_host.endswith('.reddit.com') else 'quora' if link_host=='quora.com' or link_host.endswith('.quora.com') else ''
   if not source_guess or counts[source_guess]>=8:continue
   try:
    published_at=dateparser.parse(item.pubDate.get_text() if item.pubDate else '')
    if published_at is None:continue
    if published_at.tzinfo is None:published_at=published_at.replace(tzinfo=timezone.utc)
    else:published_at=published_at.astimezone(timezone.utc)
   except (TypeError,ValueError,OverflowError):continue
   if published_at<start_dt or published_at>end_dt:continue
   published=published_at.isoformat()
   found.append({'source':source_guess,'link':link,'title':headline,'author':'','points':None,'snippet':snippet[:500],'published':published})
   counts[source_guess]+=1
 resolved=resolve_public_opinion_urls(item['link'] for item in found)
 output=[]
 for item in found:
  url=resolved.get(item.pop('link'),'')
  if not url or url in seen:continue
  host=(urlparse(url).hostname or '').lower()
  source='reddit' if host=='reddit.com' or host.endswith('.reddit.com') else 'quora'
  if source!=item['source']:continue
  path=urlparse(url).path
  match=re.search(r'/r/([^/]+)',path,re.I) if source=='reddit' else None
  item.update(url=url,subreddit=f"r/{match.group(1)}" if match else '')
  output.append(item);seen.add(url)
 if not output and errors:return [],'Reddit/Quora RSS unavailable.'
 return output,None
def fetch_indexed_public_opinion(topic,start='',end=''):
 start_dt,end_dt=discussion_bounds(start,end)
 date_filter=f' after:{start_dt.date().isoformat()} before:{(end_dt.date()+timedelta(days=1)).isoformat()}'
 found=[];seen=set();errors=[]
 targets=(('instagram','instagram.com'),('reddit','reddit.com'),('quora','quora.com'))
 variants=topic_variants(topic)
 phrase=' OR '.join(f'"{variant}"' for variant in variants)
 if len(variants)>1:phrase=f'({phrase})'
 def search(source,site):
  try:
   response=requests.get('https://html.duckduckgo.com/html/',params={'q':f'{phrase} site:{site}{date_filter}'},headers={'User-Agent':'Mozilla/5.0 (compatible; NarrativeGap/1.0)'},timeout=4.0)
   if getattr(response,'status_code',200)!=200 or re.search(r'unfortunately, bots use DuckDuckGo too|anomaly-modal',response.text,re.I):
    raise requests.HTTPError('DuckDuckGo returned an anti-bot challenge or unexpected status.')
   response.raise_for_status()
   return source,site,response.text,None
  except requests.RequestException as exc:
   return source,site,'',exc
 with ThreadPoolExecutor(max_workers=len(targets)) as executor:
  responses=list(executor.map(lambda target:search(*target),targets))
 for source,site,content,error in responses:
  if error:
   errors.append(error)
   logger.info('Indexed %s opinion search unavailable for %r: %s',source,topic,error)
   continue
  for result in BeautifulSoup(content,'html.parser').select('.result'):
   link=result.select_one('a.result__a')
   snippet_node=result.select_one('.result__snippet')
   headline=title(link.get_text(' ',strip=True) if link else '')
   snippet=title(snippet_node.get_text(' ',strip=True) if snippet_node else '')
   href=link.get('href','') if link else ''
   parsed=urlparse(href)
   if parsed.hostname and 'duckduckgo.com' in parsed.hostname.lower():
    href=parse_qs(parsed.query).get('uddg',[''])[0]
   parsed=urlparse(href)
   host=(parsed.hostname or '').lower()
   if not headline or parsed.scheme!='https' or not (host==site or host.endswith('.'+site)):continue
   if not relevant(f'{headline} {snippet}',topic):continue
   if not is_big_boss_topic(topic) and not exact_topic_phrase(f'{headline} {snippet}',topic):continue
   if href in seen:continue
   engagement_match=re.search(r'\b\d[\d,.]*\s*(?:likes?|comments?|views?)\b',snippet,re.I)
   found.append({'source':source,'url':clean_url(href),'title':headline,'snippet':snippet[:500],'engagement':engagement_match.group(0) if engagement_match else ''})
   seen.add(href)
   if len(found)>=24:break
 return found,('Indexed public-opinion search unavailable.' if not found and errors else None)
def youtube_discussions(videos,topic):
 items=[]
 for video in videos:
  if not isinstance(video,dict):continue
  headline=title(video.get('title',''))
  snippet=title(video.get('description',''))
  if not headline or not relevant(f'{headline} {snippet}',topic):continue
  items.append({'source':'youtube','url':video.get('url',''),'title':headline,'snippet':snippet[:500] or headline,'published':'','engagement':video.get('engagement','')})
 return items
def discussion_bounds(start,end):
 start_dt,end_dt=bounds(start,end)
 if end and re.fullmatch(r'\d{4}-\d{2}-\d{2}',end.strip()):
  end_dt+=timedelta(days=1)-timedelta(microseconds=1)
 return start_dt,end_dt
def fetch_hn_discussions(topic,start='',end=''):
 if not is_tech_topic(topic):return [],None
 start_dt,end_dt=discussion_bounds(start,end)
 try:
  phrase=' OR '.join(f'"{variant}"' for variant in topic_variants(topic))
  if len(topic_variants(topic))>1:phrase=f'({phrase})'
  r=requests.get(HN_SEARCH,params={'query':phrase,'tags':'(story,comment)','hitsPerPage':25},timeout=4.0);r.raise_for_status();payload=r.json()
 except (requests.RequestException,ValueError) as exc:
  logger.warning('Hacker News discussions unavailable for %r: %s',topic,exc)
  return [],'Hacker News search unavailable.'
 found=[];seen=set();hits=payload.get('hits',[]) if isinstance(payload,dict) else []
 if not isinstance(hits,list):return [],'Hacker News returned an unexpected response.'
 for hit in hits:
  if not isinstance(hit,dict):continue
  object_id=str(hit.get('objectID') or '')
  if not object_id or not object_id.isdigit():continue
  headline=title(hit.get('story_title') or hit.get('title') or '')
  snippet=title(hit.get('comment_text') or hit.get('story_text') or '')
  if not headline:headline=snippet[:180]
  if not headline or not exact_topic_phrase(f'{headline} {snippet}',topic):continue
  created=hit.get('created_at') or ''
  try:
   published_at=dateparser.parse(created)
   if published_at.tzinfo is None:published_at=published_at.replace(tzinfo=timezone.utc)
   else:published_at=published_at.astimezone(timezone.utc)
  except (TypeError,ValueError,OverflowError):continue
  if published_at<start_dt or published_at>end_dt:continue
  if not relevant(f'{headline} {snippet}',topic):continue
  url=f'https://news.ycombinator.com/item?id={object_id}'
  if url in seen:continue
  try:points=int(hit.get('points') or 0)
  except (TypeError,ValueError):points=0
  found.append({'source':'hackernews','url':url,'title':headline,'subreddit':'','author':str(hit.get('author') or ''),'points':points,'snippet':snippet[:500],'published':published_at.isoformat()})
  seen.add(url)
 return found,None
def fetch_discussions(topic,start='',end=''):
 with ThreadPoolExecutor(max_workers=2) as executor:
  public_future=executor.submit(fetch_public_opinion_rss,topic,start,end)
  hn_future=executor.submit(fetch_hn_discussions,topic,start,end)
  public_opinions,rss_error=public_future.result()
  hacker_news,hn_error=hn_future.result()
 errors=[error for error in (rss_error,hn_error) if error]
 return public_opinions+hacker_news,(' '.join(errors) if errors else None)
def store_discussions(results,topic,run_id,connection=None):
 fetched=datetime.now(timezone.utc).isoformat();unique=[];seen=set()
 for item in results:
  if not isinstance(item,dict):continue
  source=item.get('source','');url=item.get('url','');headline=title(item.get('title',''));snippet=title(item.get('snippet',''))
  if source not in {'reddit','quora','hackernews','instagram','youtube'} or not headline or not relevant(f'{headline} {snippet}',topic):continue
  parsed=urlparse(url);host=(parsed.hostname or '').lower()
  if source in {'reddit','quora','instagram','youtube'}:
   platform={'reddit':'reddit.com','quora':'quora.com','instagram':'instagram.com','youtube':'youtube.com'}[source]
   if parsed.scheme!='https' or not (host==platform or host.endswith('.'+platform)):continue
  if source=='hackernews':
   match=re.search(r'[?&]id=(\d+)',url)
   if not match:continue
   url=f'https://news.ycombinator.com/item?id={match.group(1)}'
  if url in seen:continue
  seen.add(url);score=analyzer.polarity_scores(f'{headline} {snippet}')['compound']
  try:points=int(item.get('points') or 0) if source=='hackernews' else None
  except (TypeError,ValueError):points=0
  unique.append((source,url,headline,item.get('subreddit') or '',item.get('author') or '',points,snippet[:500],item.get('published') or '',topic,fetched,run_id,score,tone_label(score),item.get('engagement') or ''))
 if not unique:return 0
 c=connection or conn();c.executemany('INSERT INTO discussions(source,url,title,subreddit,author,points,snippet,published,topic,fetched,run_id,compound,tone,engagement) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(run_id,source,url) DO UPDATE SET title=excluded.title,subreddit=excluded.subreddit,author=excluded.author,points=excluded.points,snippet=excluded.snippet,published=excluded.published,topic=excluded.topic,fetched=excluded.fetched,compound=excluded.compound,tone=excluded.tone,engagement=excluded.engagement',unique)
 if connection is None:c.commit();c.close()
 return len(unique)
def discussion_records(topic='',run_id=None,limit=500):
 if not topic and not run_id:return []
 clauses=[];values=[]
 if topic:clauses.append('topic=?');values.append(topic)
 if run_id:clauses.append('run_id=?');values.append(run_id)
 c=conn();return [dict(x) for x in c.execute('SELECT source,url,title,subreddit,author,points,snippet,published,topic,run_id,compound,tone,engagement FROM discussions WHERE '+' AND '.join(clauses)+' ORDER BY COALESCE(published,fetched) DESC,id DESC LIMIT ?',values+[min(max(limit,1),5000)])]
@app.get('/api/discussions')
def api_discussions(topic:str='',run_id:int|None=None,limit:int=500):
 items=discussion_records(topic,run_id,limit)
 press=[analyzer.polarity_scores(item['title'])['compound'] for item in rows(topic,run_id=run_id)]
 public=[item['compound'] for item in items]
 press_mean=round(sum(press)/len(press),3) if press else None
 public_mean=round(sum(public)/len(public),3) if public else None
 return {'items':items,'sentiment':{'press':press_mean,'public':public_mean,'gap':round(public_mean-press_mean,3) if press_mean is not None and public_mean is not None else None,'press_count':len(press),'public_count':len(public)}}
def gdelt(topic,domains,start,end,maxrecords):
 if len(topic.strip())<3:raise HTTPException(400,'Query must be at least 3 characters.')
 q=topic.strip();variants=topic_variants(q)
 if len(variants)>1:q='('+' OR '.join(f'"{variant}"' for variant in variants)+')'
 else:q='"'+q+'"' if ' ' in q and not q.startswith('"') else q
 if domains:q+=' ('+' OR '.join('domain:'+d for d in domains)+')'
 s,e=bounds(start,end);par={'query':q,'mode':'artlist','format':'json','sort':'datedesc','maxrecords':min(max(1,maxrecords),250),'STARTDATETIME':s.strftime('%Y%m%d%H%M%S'),'ENDDATETIME':e.strftime('%Y%m%d%H%M%S')}
 try:
  r=requests.get(GDELT,params=par,timeout=4.0)
  if r.status_code==429:raise ValueError('GDELT throttled')
  data=r.json()
  if isinstance(data,dict):return gdelt_rows(data,topic,domains),'gdelt'
  raise ValueError('non-JSON reply')
 except (requests.RequestException,ValueError) as ex:return [],'gdelt unavailable: '+str(ex)
def store(rows,topic,domains,start,end,source,connection=None):
 seen=set();unique=[]
 for r in rows:
  if not relevant(r[1],topic) or (domains and r[2] not in domains):continue
  key=(r[2],re.sub(r'\W+','',r[1].lower()))
  if key not in seen:seen.add(key);unique.append(r)
 c=connection or conn();run=c.execute('INSERT INTO runs(topic,domains,start,end,fetched,source,count) VALUES(?,?,?,?,?,?,?)',(topic,','.join(domains),start,end,datetime.now(timezone.utc).isoformat(),source,len(unique))).lastrowid;before=c.total_changes;c.executemany('INSERT INTO articles(url,title,domain,seen,language,country,topic,fetched,run_id) VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(url) DO UPDATE SET title=excluded.title,domain=excluded.domain,seen=excluded.seen,language=excluded.language,country=excluded.country,topic=excluded.topic,fetched=excluded.fetched,run_id=excluded.run_id',[r+(run,) for r in unique]);new=c.total_changes-before
 if connection is None:c.commit();c.close()
 return run,len(unique),new
def result_or_error(future,label,fallback):
 try:return future.result()
 except Exception as exc:
  logger.exception('%s retrieval failed',label)
  return fallback(exc)
def cached_fetch(topic,domains,start,end):
 cutoff=(datetime.now(timezone.utc)-timedelta(minutes=15)).isoformat()
 key=re.sub(r'\s+',' ',topic).strip().casefold();c=conn()
 try:
  candidates=c.execute("SELECT id,topic,count,source FROM runs WHERE domains=? AND COALESCE(start,'')=? AND COALESCE(end,'')=? AND fetched>=? ORDER BY id DESC",(','.join(domains),start,end,cutoff)).fetchall()
  for run in candidates:
   if re.sub(r'\s+',' ',normalize_topic(run['topic'])).strip().casefold()!=key:continue
   run_id=run['id']
   video_count=c.execute('SELECT count(*) FROM videos WHERE run_id=?',(run_id,)).fetchone()[0]
   discussion_count=c.execute('SELECT count(*) FROM discussions WHERE run_id=?',(run_id,)).fetchone()[0]
   if discussion_count==0:return None
   return {'run_id':run_id,'returned':run['count'],'kept':run['count'],'new':0,'source':run['source'],'videos':video_count,'video_error':None,'discussions':discussion_count,'discussion_error':None,'cached':True}
  return None
 finally:c.close()
@app.post('/api/fetch')
def fetch(body:dict):
 topic=normalize_topic(body.get('query'));domains=[domain('https://'+x.strip()) for x in body.get('domains',[]) if x and x.strip()];start,end=body.get('start') or '',body.get('end') or '';s,e=bounds(start,end);maxrecords=int(body.get('max',250))
 if len(topic.strip())<3:raise HTTPException(400,'Query must be at least 3 characters.')
 if not body.get('force_refresh') and maxrecords==250:
  cached=cached_fetch(topic,domains,start,end)
  if cached:return cached
 rss_start=(s.date()-timedelta(days=1)).isoformat();rss_end=(e.date()+timedelta(days=1)).isoformat()
 gdelt_future=fetch_executor.submit(gdelt,topic,domains,start,end,maxrecords)
 youtube_future=fetch_executor.submit(fetch_youtube_videos,topic)
 public_future=fetch_executor.submit(fetch_public_opinion_rss,topic,start or s.isoformat(),end or e.isoformat())
 indexed_future=fetch_executor.submit(fetch_indexed_public_opinion,topic,start or s.isoformat(),end or e.isoformat())
 hn_future=fetch_executor.submit(fetch_hn_discussions,topic,start or s.isoformat(),end or e.isoformat())
 rss_futures=[fetch_executor.submit(rss,topic,[target],rss_start,rss_end) for target in (domains or [''])]
 extra=[]
 for future in rss_futures:extra.extend(result_or_error(future,'Google News RSS',lambda exc:[]))
 if extra and not gdelt_future.done():
  rows,source=[], 'gdelt pending'
 else:
  rows,source=result_or_error(gdelt_future,'GDELT',lambda exc:([],f'gdelt unavailable: {exc}'))
 known={row[0] for row in rows}
 for row in extra:
  if row[0] not in known:known.add(row[0]);rows.append(row)
 if extra:source+=' + google-news-rss'
 video_results,video_error=result_or_error(youtube_future,'YouTube',lambda exc:([],'YouTube search unavailable.'))
 public_results,discussion_error=result_or_error(public_future,'Reddit/Quora',lambda exc:([],'Reddit/Quora RSS unavailable.'))
 indexed_results,indexed_error=result_or_error(indexed_future,'Indexed public opinion',lambda exc:([],'Indexed public-opinion search unavailable.'))
 hn_results,hn_error=result_or_error(hn_future,'Hacker News',lambda exc:([],'Hacker News search unavailable.'))
 if extra and not gdelt_future.done():
  source='gdelt pending + google-news-rss'
 else:
  gdelt_rows,gdelt_source=result_or_error(gdelt_future,'GDELT',lambda exc:([],f'gdelt unavailable: {exc}'))
  existing_urls={row[0] for row in rows}
  rows.extend(row for row in gdelt_rows if row[0] not in existing_urls)
  source=gdelt_source+(' + google-news-rss' if extra else '')
  for row in extra:
   if row[0] not in existing_urls:existing_urls.add(row[0]);rows.append(row)
 discussion_error=' '.join(error for error in (discussion_error,indexed_error,hn_error) if error) or None
 c=conn()
 try:
  run,kept,new=store(rows,topic,domains,start,end,source,c)
  video_count=store_videos(video_results,topic,run,c)
  discussion_count=store_discussions(public_results+indexed_results+hn_results+youtube_discussions(video_results,topic),topic,run,c)
  c.execute('UPDATE runs SET fetched=? WHERE id=?',(datetime.now(timezone.utc).isoformat(),run))
  c.commit()
 except Exception:
  c.rollback()
  raise
 finally:c.close()
 return {'run_id':run,'returned':len(rows),'kept':kept,'new':new,'source':source,'videos':video_count,'video_error':video_error,'discussions':discussion_count,'discussion_error':discussion_error,'cached':False}
def where(topic='',domain_='',q='',start='',end='',run_id=None):
 w=['1=1'];p=[]
 for clause,val in [('topic=?',topic),('domain=?',domain_),('title LIKE ?','%'+q+'%' if q else '')]:
  if val:w.append(clause);p.append(val)
 if start:w.append('seen>=?');p.append(start)
 if end:w.append('seen<=?');p.append(end+'T23:59:59')
 if run_id:w.append('run_id=?');p.append(run_id)
 return ' AND '.join(w),p
def rows(topic='',start='',end='',run_id=None):
 if not topic and not run_id:return []
 w,p=where(topic,'','',start,end,run_id);return [dict(x) for x in conn().execute(f'SELECT url,title,domain,seen,language,country,topic,run_id FROM articles WHERE {w} ORDER BY seen DESC',p)]
@app.get('/api/articles')
def articles(topic:str='',domain:str='',q:str='',start:str='',end:str='',run_id:int|None=None,limit:int=1000):
 w,p=where(topic,domain,q,start,end,run_id);return [dict(x) for x in conn().execute(f'SELECT url,title,domain,seen,language,country,topic,run_id FROM articles WHERE {w} ORDER BY seen DESC LIMIT ?',p+[min(limit,5000)])]
@app.get('/api/export')
def export(topic:str='',run_id:int|None=None):
 out=io.StringIO();w=csv.DictWriter(out,fieldnames=['title','domain','seen','url','topic','country']);w.writeheader();w.writerows(rows(topic,run_id=run_id));return StreamingResponse(iter([out.getvalue()]),media_type='text/csv',headers={'Content-Disposition':'attachment; filename=narrative_gap.csv'})
@app.get('/api/runs')
def runs():return [dict(r) for r in conn().execute('SELECT * FROM runs ORDER BY id DESC')]
@app.delete('/api/runs/{rid}')
def delrun(rid:int):
 c=conn();c.execute('DELETE FROM articles WHERE run_id=?',(rid,));c.execute('DELETE FROM videos WHERE run_id=?',(rid,));c.execute('DELETE FROM discussions WHERE run_id=?',(rid,));c.execute('DELETE FROM runs WHERE id=?',(rid,));c.commit();return {'ok':True}
@app.post('/api/runs/merge')
def merge(body:dict):
 ids=[int(x) for x in body.get('ids',[])];
 if len(ids)<2:raise HTTPException(400,'Select at least two saved runs.')
 c=conn();topic=body.get('topic') or 'Merged dataset';rid=c.execute('INSERT INTO runs(topic,fetched,source) VALUES(?,?,?)',(topic,datetime.now(timezone.utc).isoformat(),'merged')).lastrowid;marks=','.join('?'*len(ids));c.execute(f'UPDATE articles SET run_id=?,topic=? WHERE run_id IN ({marks})',[rid,topic]+ids);c.execute(f'UPDATE videos SET run_id=?,topic=? WHERE run_id IN ({marks})',[rid,topic]+ids);c.execute(f'UPDATE discussions SET run_id=?,topic=? WHERE run_id IN ({marks})',[rid,topic]+ids);n=c.execute('SELECT count(*) FROM articles WHERE run_id=?',(rid,)).fetchone()[0];c.execute('UPDATE runs SET count=? WHERE id=?',(n,rid));c.commit();return {'run_id':rid,'count':n}
def toks(t):return [x for x in re.findall(r"[a-z][a-z'-]{2,}",t.lower()) if x not in STOP]
def groups(rs):
 d=defaultdict(list)
 for r in rs:d[r['domain']].append(r)
 return d
@app.get('/api/overview')
def overview(topic:str='',start:str='',end:str='',run_id:int|None=None):
 rs=rows(topic,start,end,run_id)
 if not rs:return {'empty':True}
 pubs=Counter(r['domain'] for r in rs);days=Counter(r['seen'][:10] for r in rs);lens=[len(r['title'].split()) for r in rs];top,n=pubs.most_common(1)[0]
 recent=[]
 for r in rs[:8]:
  score=analyzer.polarity_scores(r['title'])['compound'];tone='Positive' if score>=.05 else 'Negative' if score<=-.05 else 'Neutral';recent.append({**r,'tone':tone,'compound':round(score,3)})
 return {'empty':False,'total':len(rs),'publications':len(pubs),'by_pub':[{'domain':d,'articles':n} for d,n in pubs.most_common()],'timeline':sorted(days.items()),'avg_headline_words':round(sum(lens)/len(lens),1),'first':min(r['seen'] for r in rs),'last':max(r['seen'] for r in rs),'top_outlet':top,'recent':recent,'takeaways':[f'{top} accounts for {n/len(rs):.0%} of this retrieved sample.',f'Coverage spans {len(days)} day(s).',f'Average headline length is {sum(lens)/len(lens):.1f} words.']}
@app.get('/api/comparison')
def comparison(topic:str='',run_id:int|None=None):
 rs=rows(topic,run_id=run_id);g=groups(rs);days=sorted({r['seen'][:10] for r in rs});terms={d:set(w for r in a for w in toks(r['title'])) for d,a in g.items()};v=[]
 for d,t in terms.items():
  other=set().union(*(x for k,x in terms.items() if k!=d));v.append({'domain':d,'unique':sorted(t-other)[:12],'overlap':len(t&other),'cadence':round(len(g[d])/max(1,len({r['seen'][:10] for r in g[d]})),2)})
 return {'empty':not rs,'volumes':[{'domain':d,'articles':len(a)} for d,a in sorted(g.items(),key=lambda x:-len(x[1]))],'timeline':[{'domain':d,'x':days,'y':[sum(r['seen'].startswith(day) for r in a) for day in days]} for d,a in g.items()],'vocabulary':v}
@app.get('/api/headlines')
def headlines(topic:str='',run_id:int|None=None):
 rs=rows(topic,run_id=run_id);docs=[' '.join(toks(r['title'])) for r in rs];uni=Counter(w for x in docs for w in x.split());bi=Counter(' '.join(x) for d in docs for x in zip(d.split(),d.split()[1:]));tri=Counter(' '.join(x) for d in docs for x in zip(d.split(),d.split()[1:],d.split()[2:]));g=groups(rs);dist=[]
 if len(rs)>=2 and any(docs):
  try:
   vec=TfidfVectorizer(stop_words=list(STOP),ngram_range=(1,2));mat=vec.fit_transform([' '.join(r['title'] for r in a) for a in g.values()]);names=vec.get_feature_names_out()
   for i,d in enumerate(g):dist.append({'domain':d,'terms':[names[j] for j in mat[i].toarray()[0].argsort()[-10:][::-1]]})
  except ValueError:pass
 return {'empty':not rs,'unigrams':uni.most_common(25),'bigrams':bi.most_common(20),'trigrams':tri.most_common(20),'lengths':[{'domain':r['domain'],'words':len(r['title'].split()),'chars':len(r['title'])} for r in rs],'distinctive':dist}
@app.get('/api/topics')
def clusters(topic:str='',run_id:int|None=None,k:int=3):
 rs=rows(topic,run_id=run_id);k=max(2,min(8,k))
 if len(rs)<k:return {'empty':True,'note':'At least k articles are needed to form clusters.'}
 try:
  vec=TfidfVectorizer(stop_words=list(STOP),ngram_range=(1,2));x=vec.fit_transform([r['title'] for r in rs]);model=KMeans(n_clusters=k,random_state=42,n_init=10).fit(x);names=vec.get_feature_names_out();result=[]
  for n in range(k):
   ids=[i for i,x in enumerate(model.labels_) if x==n];a=[rs[i] for i in ids];result.append({'id':n+1,'keywords':[names[i] for i in model.cluster_centers_[n].argsort()[-8:][::-1]],'count':len(a),'outlets':dict(Counter(r['domain'] for r in a)),'headlines':[r['title'] for r in a[:3]]})
  return {'empty':False,'clusters':result,'note':'Exploratory clustering: with fewer than 30 articles, patterns are indicative rather than robust.' if len(rs)<30 else 'Clusters are descriptive headline-vocabulary groupings.'}
 except ValueError as e:return {'empty':True,'note':str(e)}
def context_tokens(text):
 return ['big' if token=='bigg' else token for token in re.findall(r'[a-z0-9]+',(text or '').casefold()) if token not in STOP]
def rank_wikipedia_candidates(topic,candidates,headlines):
 query_words=set(context_tokens(topic));news_counts=Counter()
 for headline in headlines:news_counts.update(context_tokens(headline))
 news_counts.subtract(query_words)
 news_counts=Counter({word:count for word,count in news_counts.items() if count>0})
 ranked=[]
 for position,item in enumerate(candidates):
  if not isinstance(item,dict) or not isinstance(item.get('title'),str):continue
  candidate_title=title(item['title']);snippet=title(item.get('snippet',''));candidate_words=set(context_tokens(candidate_title+' '+snippet))
  overlap=candidate_words & set(news_counts)
  score=8*len(candidate_words & query_words)+sum(min(news_counts[word],5)*(5 if word in INDIAN_CONTEXT_KEYWORDS else 2) for word in overlap)
  score+=5*len(candidate_words & INDIAN_CONTEXT_KEYWORDS)
  if exact_topic_phrase(candidate_title,topic):score+=4
  if is_big_boss_topic(topic):
   if candidate_words & {'reality','television','show','tv'}:score+=12
   if candidate_words & {'india','indian','hindi'}:score+=10
   if candidate_words & {'film','hong','kong','martial','bruce','lee'}:score-=12
  ranked.append({'title':candidate_title,'snippet':snippet,'score':score,'position':position})
 return sorted(ranked,key=lambda item:(-item['score'],item['position']))
def context_disambiguation(topic,ranked,selected,headlines):
 distinct={item['title'] for item in ranked if item.get('title')}
 short_query=len(topic.strip())<=12 or len(core_terms(topic))<=2
 if not short_query or len(distinct)<2:return ''
 if ranked and selected.get('title')!=ranked[0].get('title'):
  return f'Several distinct entities match “{topic}”. You selected {selected["title"]}; use “Did you mean” to switch again.'
 if headlines:
  rationale='because its terms best match the retrieved headline context'
 else:
  rationale="as Wikipedia's closest match for this query"
 return f'Several distinct entities match “{topic}”. Showing {selected["title"]} {rationale}; use “Did you mean” to switch.'
def wikipedia_context(topic,headlines,run_id=None,candidate=''):
 c=conn();cached=c.execute('SELECT title,description,extract,thumbnail,source_url,run_id,alternatives FROM topic_context WHERE topic=?',(topic,)).fetchone()
 cached_for_run=cached is not None and cached['run_id']==run_id
 cached_candidates=[]
 if cached_for_run:
  try:cached_candidates=json.loads(cached['alternatives'] or '[]')
  except (TypeError,ValueError):cached_candidates=[]
  if not candidate or candidate==cached['title']:
   return {'title':cached['title'],'description':cached['description'],'extract':cached['extract'],'thumbnail':cached['thumbnail'],'source_url':cached['source_url'],'alternatives':[item['title'] for item in cached_candidates if isinstance(item,dict) and item.get('title')!=cached['title']][:3],'disambiguation_note':context_disambiguation(topic,cached_candidates,next((item for item in cached_candidates if item.get('title')==cached['title']),{'title':cached['title']}),headlines)}
 headers={'User-Agent':'NarrativeGap/1.0 (topic background; educational project)'}
 if cached_for_run and candidate:
  ranked=[item for item in cached_candidates if isinstance(item,dict)]
  selected=next((item for item in ranked if item.get('title')==candidate),None)
  if selected is None:return {'error':'That Wikipedia alternative is no longer available.'}
 else:
  try:
   response=requests.get(WIKIPEDIA_SEARCH,params={'action':'query','list':'search','srsearch':topic,'format':'json','srlimit':5},headers=headers,timeout=4.0);response.raise_for_status();payload=response.json()
   if not isinstance(payload,dict):return {'error':'Wikipedia returned an unexpected search response.'}
   query_data=payload.get('query')
   if not isinstance(query_data,dict):return {'error':'Wikipedia returned an unexpected search response.'}
   results=query_data.get('search',[])
   if not isinstance(results,list):return {'error':'Wikipedia returned an unexpected search response.'}
  except (requests.RequestException,ValueError,TypeError) as exc:
   logger.warning('Wikipedia search unavailable for %r: %s',topic,exc)
   return {'error':'Wikipedia background is temporarily unavailable.'}
  ranked=rank_wikipedia_candidates(topic,results,headlines)
  if not ranked:
   values={'title':'','description':'','extract':'','thumbnail':'','source_url':'','alternatives':[]}
   c.execute('INSERT INTO topic_context(topic,title,description,extract,thumbnail,source_url,fetched,run_id,alternatives) VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(topic) DO UPDATE SET title=excluded.title,description=excluded.description,extract=excluded.extract,thumbnail=excluded.thumbnail,source_url=excluded.source_url,fetched=excluded.fetched,run_id=excluded.run_id,alternatives=excluded.alternatives',(topic,'','','','','',datetime.now(timezone.utc).isoformat(),run_id,'[]'));c.commit()
   return values
  selected=next((item for item in ranked if item['title']==candidate),None) if candidate else ranked[0]
  if selected is None:return {'error':'That Wikipedia alternative is not one of the topic matches.'}
  cached_candidates=ranked
 canonical=selected['title']
 if cached_for_run and cached['title']==canonical and cached['extract']:
  summary_values={'title':canonical,'description':cached['description'],'extract':cached['extract'],'thumbnail':cached['thumbnail'],'source_url':cached['source_url']}
 else:
  try:
   summary_response=requests.get(WIKIPEDIA_SUMMARY+quote(canonical.replace(' ','_'),safe=''),headers=headers,timeout=4.0);summary_response.raise_for_status();summary=summary_response.json()
   if not isinstance(summary,dict):return {'error':'Wikipedia returned an unexpected summary response.'}
  except (requests.RequestException,ValueError,TypeError) as exc:
   logger.warning('Wikipedia summary unavailable for %r (%s): %s',topic,canonical,exc)
   return {'error':'Wikipedia background is temporarily unavailable.'}
  extract=title(summary.get('extract',''))
  if not extract:return {'error':'Wikipedia did not provide a background summary for this topic.'}
  description=title(summary.get('description',''))
  thumbnail=summary.get('thumbnail',{}).get('source','') if isinstance(summary.get('thumbnail'),dict) else ''
  urls=summary.get('content_urls',{});desktop=urls.get('desktop',{}) if isinstance(urls,dict) else {}
  source_url=desktop.get('page') if isinstance(desktop,dict) else ''
  source_url=source_url or 'https://en.wikipedia.org/wiki/'+quote(canonical.replace(' ','_'),safe='')
  summary_values={'title':canonical,'description':description,'extract':extract,'thumbnail':thumbnail,'source_url':source_url}
 c.execute('INSERT INTO topic_context(topic,title,description,extract,thumbnail,source_url,fetched,run_id,alternatives) VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(topic) DO UPDATE SET title=excluded.title,description=excluded.description,extract=excluded.extract,thumbnail=excluded.thumbnail,source_url=excluded.source_url,fetched=excluded.fetched,run_id=excluded.run_id,alternatives=excluded.alternatives',(topic,canonical,summary_values['description'],summary_values['extract'],summary_values['thumbnail'],summary_values['source_url'],datetime.now(timezone.utc).isoformat(),run_id,json.dumps(cached_candidates,ensure_ascii=False)));c.commit()
 summary_values['alternatives']=[item['title'] for item in cached_candidates if item['title']!=canonical][:3]
 summary_values['disambiguation_note']=context_disambiguation(topic,cached_candidates,selected,headlines)
 return summary_values
def coverage_snapshot(topic,run_id=None):
 articles=rows(topic,run_id=run_id);counts=Counter();phrases=Counter()
 for article in articles:
  words=toks(article['title'])
  counts.update(words)
  phrases.update(' '.join(pair) for pair in zip(words,words[1:]))
 terms=[phrase for phrase,_ in phrases.most_common(5) if len(phrase)>2]
 terms.extend(word for word,_ in counts.most_common(8) if word not in terms)
 terms=terms[:8] or core_terms(topic)[:8]
 latest=articles[0] if articles else None
 return {'count':len(articles),'terms':terms,'latest_headline':latest['title'] if latest else '', 'latest_outlet':latest['domain'] if latest else ''}
@app.get('/api/context')
def api_context(q:str='',run_id:int|None=None,candidate:str=''):
 topic=normalize_topic(q)
 if len(topic)<2:raise HTTPException(400,'A topic of at least two characters is required.')
 headlines=[row['title'] for row in rows(topic,run_id=run_id)]
 background=wikipedia_context(topic,headlines,run_id,candidate)
 snapshot=coverage_snapshot(topic,run_id)
 return {**background,'available':bool(background.get('extract')),'topic':topic,'snapshot':snapshot}
@app.get('/api/sentiment')
def sentiment(topic:str='',run_id:int|None=None):
 rs=rows(topic,run_id=run_id);dist=defaultdict(Counter);daily=defaultdict(list)
 for r in rs:
  x=analyzer.polarity_scores(r['title'])['compound'];label=tone_label(x);dist[r['domain']][label]+=1;daily[r['seen'][:10]].append(x)
 return {'empty':not rs,'distribution':[{'domain':d,**{x:c[x] for x in ('Positive','Neutral','Negative')}} for d,c in dist.items()],'trend':[{'date':d,'compound':round(sum(x)/len(x),3)} for d,x in sorted(daily.items())],'scored':[{'title':r['title'],'domain':r['domain'],'score':round(analyzer.polarity_scores(r['title'])['compound'],3)} for r in rs]}
@app.delete('/api/articles')
def clear():
 c=conn();c.execute('DELETE FROM articles');c.execute('DELETE FROM videos');c.execute('DELETE FROM discussions');c.execute('DELETE FROM runs');c.commit();return {'ok':True}
@app.get('/favicon.ico')
def favicon():
 return FileResponse(ROOT/'frontend'/'assets'/'favicon.jpg',media_type='image/jpeg')

app.mount('/',StaticFiles(directory=ROOT/'frontend',html=True),name='ui')
