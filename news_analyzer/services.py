import requests
from newspaper import Article
from bs4 import BeautifulSoup
import json
from urllib.parse import urlparse
import re
from django.conf import settings
import time
import hashlib

# Import configuration
try:
    from .config import *
except ImportError:
    # Fallback if config file doesn't exist
    GOOGLE_FACT_CHECK_API_KEY = None
    HIVE_API_KEY = None
    MAX_CONTENT_LENGTH = 5000
    REQUEST_TIMEOUT = 15
    MAX_CLAIMS_TO_CHECK = 3
    MIN_CONTENT_LENGTH = 200
    HIGH_CONFIDENCE_THRESHOLD = 0.7
    LOW_CONFIDENCE_THRESHOLD = 0.3
    FAKE_NEWS_INDICATORS = []
    CREDIBLE_NEWS_INDICATORS = []
    RELIABLE_SOURCES = []
    UNRELIABLE_SOURCES = []

class NewsAPIService:
    """Service for handling News API integration and web scraping"""
    
    def __init__(self):
        self.api_key = "aa7ce526c3c34252ad8a8af006eba7f6"
        self.base_url = "https://newsapi.org/v2"
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        # Fact-checking API keys from config
        self.google_fact_check_api_key = GOOGLE_FACT_CHECK_API_KEY
        self.hive_api_key = HIVE_API_KEY
    
    def extract_article_from_url(self, url):
        """Enhanced article extraction with multiple fallback methods"""
        try:
            # Validate URL
            if not url or not url.startswith(('http://', 'https://')):
                return None
            
            print(f"Starting extraction for URL: {url}")
            
            # Method 1: Try newspaper3k with enhanced configuration
            article_info = self._extract_with_newspaper3k(url)
            if article_info and len(article_info.get('content', '')) > 200:
                print(f"Successfully extracted with newspaper3k: {len(article_info['content'])} chars")
                return article_info
            
            # Method 2: Try with Readability.js approach (simulated)
            article_info = self._extract_with_readability_approach(url)
            if article_info and len(article_info.get('content', '')) > 200:
                print(f"Successfully extracted with readability approach: {len(article_info['content'])} chars")
                return article_info
            
            # Method 3: Enhanced web scraping
            article_info = self._scrape_article_content_enhanced(url)
            if article_info and len(article_info.get('content', '')) > 200:
                print(f"Successfully extracted with enhanced scraping: {len(article_info['content'])} chars")
                return article_info
            
            # Method 4: Try News API as last resort
            article_info = self._get_article_from_newsapi(url)
            if article_info and len(article_info.get('content', '')) > 100:
                print(f"Successfully extracted with News API: {len(article_info['content'])} chars")
                return article_info
            
            print(f"Failed to extract meaningful content from URL: {url}")
            return None
            
        except Exception as e:
            print(f"Error extracting article from URL: {e}")
            return None
    
    def _extract_with_newspaper3k(self, url):
        """Enhanced newspaper3k extraction with better configuration"""
        try:
            # Configure newspaper3k for better extraction
            news_article = Article(url, language='en')
            news_article.config.browser_user_agent = self.headers['User-Agent']
            news_article.config.request_timeout = 15
            news_article.config.fetch_images = False  # Don't fetch images for faster processing
            
            # Download and parse
            news_article.download()
            news_article.parse()
            
            # Extract content
            title = news_article.title
            content = news_article.text
            authors = news_article.authors
            publish_date = news_article.publish_date
            
            # Clean and validate content
            if content:
                # Remove extra whitespace and normalize
                content = re.sub(r'\s+', ' ', content).strip()
                
                # Extract source from domain
                parsed_url = urlparse(url)
                source = parsed_url.netloc.replace('www.', '')
                
                return {
                    'title': title,
                    'content': content,
                    'source': source,
                    'url': url,
                    'published_at': publish_date.strftime('%Y-%m-%d') if publish_date else '',
                    'author': ', '.join(authors) if authors else '',
                    'extraction_method': 'newspaper3k'
                }
        except Exception as e:
            print(f"Error with newspaper3k extraction: {e}")
        
        return None
    
    def _extract_with_readability_approach(self, url):
        """Simulate Readability.js approach with enhanced content extraction"""
        try:
            response = requests.get(url, headers=self.headers, timeout=15)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Remove unwanted elements
            for element in soup(['script', 'style', 'nav', 'header', 'footer', 'aside', 'advertisement']):
                element.decompose()
            
            # Try to find the main content area using common selectors
            content_selectors = [
                'article',
                '[role="main"]',
                'main',
                '.article-content',
                '.post-content',
                '.entry-content',
                '.story-body',
                '.article-body',
                '.content',
                '.post-body',
                '#content',
                '#main-content'
            ]
            
            content_element = None
            for selector in content_selectors:
                content_element = soup.select_one(selector)
                if content_element:
                    break
            
            # If no specific content area found, try to extract from body
            if not content_element:
                content_element = soup.find('body')
            
            if content_element:
                # Extract text content
                content = ' '.join(content_element.get_text().split())
                content = re.sub(r'\s+', ' ', content).strip()
                
                # Extract title
                title = ''
                title_selectors = ['h1', 'title', '[property="og:title"]', '.article-title', '.post-title']
                for selector in title_selectors:
                    title_elem = soup.select_one(selector)
                    if title_elem:
                        title = title_elem.get_text().strip()
                        break
                
                if not title:
                    title_elem = soup.find('title')
                    if title_elem:
                        title = title_elem.get_text().strip()
                
                # Extract source
                parsed_url = urlparse(url)
                source = parsed_url.netloc.replace('www.', '')
                
                return {
                    'title': title,
                    'content': content,
                    'source': source,
                    'url': url,
                    'published_at': '',
                    'author': '',
                    'extraction_method': 'readability_approach'
                }
        except Exception as e:
            print(f"Error with readability approach: {e}")
        
        return None
    
    def _scrape_article_content_enhanced(self, url):
        """Enhanced web scraping with better content extraction"""
        try:
            response = requests.get(url, headers=self.headers, timeout=15)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Remove unwanted elements
            for element in soup(['script', 'style', 'nav', 'header', 'footer', 'aside', 'advertisement', 'ad']):
                element.decompose()
            
            # Extract title
            title = ''
            title_selectors = [
                'h1',
                'title',
                '[property="og:title"]',
                '[name="twitter:title"]',
                '.article-title',
                '.post-title',
                '.entry-title',
                '.headline'
            ]
            
            for selector in title_selectors:
                title_elem = soup.select_one(selector)
                if title_elem:
                    title = title_elem.get_text().strip()
                    break
            
            if not title:
                title_elem = soup.find('title')
                if title_elem:
                    title = title_elem.get_text().strip()
            
            # Extract content with multiple strategies
            content = ''
            
            # Strategy 1: Look for article-specific containers
            content_selectors = [
                'article',
                '.article-content',
                '.post-content',
                '.entry-content',
                '.story-body',
                '.article-body',
                '[role="main"]',
                'main',
                '.content',
                '.post-body'
            ]
            
            for selector in content_selectors:
                content_elem = soup.select_one(selector)
                if content_elem:
                    content = ' '.join(content_elem.get_text().split())
                    if len(content) > 200:
                        break
            
            # Strategy 2: Extract from paragraphs if no specific container found
            if not content or len(content) < 200:
                paragraphs = soup.find_all('p')
                content_parts = []
                for p in paragraphs:
                    text = p.get_text().strip()
                    if len(text) > 50:  # Only include substantial paragraphs
                        content_parts.append(text)
                content = ' '.join(content_parts)
            
            # Strategy 3: Extract from divs with substantial text
            if not content or len(content) < 200:
                divs = soup.find_all('div')
                content_parts = []
                for div in divs:
                    text = div.get_text().strip()
                    if len(text) > 100 and not any(tag in str(div) for tag in ['nav', 'header', 'footer', 'aside']):
                        content_parts.append(text)
                content = ' '.join(content_parts[:5])  # Limit to first 5 substantial divs
            
            # Clean up content
            content = re.sub(r'\s+', ' ', content).strip()
            
            # Extract source from domain
            parsed_url = urlparse(url)
            source = parsed_url.netloc.replace('www.', '')
            
            return {
                'title': title,
                'content': content,
                'source': source,
                'url': url,
                'published_at': '',
                'author': '',
                'extraction_method': 'enhanced_scraping'
            }
            
        except Exception as e:
            print(f"Error with enhanced scraping: {e}")
            return None
    
    def analyze_article_with_fact_checking(self, article_info):
        """Analyze article using fact-checking APIs and misinformation detection"""
        if not article_info or not article_info.get('content'):
            return None
        
        analysis_results = {
            'fact_check_results': [],
            'misinformation_score': None,
            'source_reliability': self.analyze_source_reliability(article_info.get('source', '')),
            'content_analysis': self._analyze_content_indicators(article_info.get('content', '')),
            'overall_verdict': 'unknown'
        }
        
        # Step 1: Google Fact Check API
        fact_check_results = self._check_with_google_fact_check(article_info)
        if fact_check_results:
            analysis_results['fact_check_results'].extend(fact_check_results)
        
        # Step 2: Hive Misinformation Detection
        misinformation_score = self._check_with_hive_api(article_info)
        if misinformation_score is not None:
            analysis_results['misinformation_score'] = misinformation_score
        
        # Step 3: Determine overall verdict
        analysis_results['overall_verdict'] = self._determine_overall_verdict(analysis_results)
        
        return analysis_results
    
    def _check_with_google_fact_check(self, article_info):
        """Check article with Google Fact Check API"""
        if not self.google_fact_check_api_key:
            return []
        
        try:
            # Extract key claims from the article
            claims = self._extract_claims_from_content(article_info.get('content', ''))
            
            fact_check_results = []
            for claim in claims[:3]:  # Check top 3 claims
                url = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
                params = {
                    'query': claim,
                    'key': self.google_fact_check_api_key,
                    'languageCode': 'en'
                }
                
                response = requests.get(url, params=params, timeout=10)
                if response.status_code == 200:
                    data = response.json()
                    if data.get('claims'):
                        fact_check_results.extend(data['claims'])
            
            return fact_check_results
        except Exception as e:
            print(f"Error with Google Fact Check API: {e}")
            return []
    
    def _check_with_hive_api(self, article_info):
        """Check article with Hive API for misinformation detection"""
        if not self.hive_api_key:
            return None
        
        try:
            url = "https://api.thehive.ai/api/v1/task/sync"
            headers = {
                'Authorization': f'Token {self.hive_api_key}',
                'Content-Type': 'application/json'
            }
            
            # Prepare the content for analysis
            content = article_info.get('content', '')[:1000]  # Limit content length
            
            payload = {
                'url': article_info.get('url', ''),
                'text': content,
                'models': ['misinformation']
            }
            
            response = requests.post(url, headers=headers, json=payload, timeout=15)
            if response.status_code == 200:
                data = response.json()
                if data.get('status') == 'completed':
                    return data.get('output', {}).get('misinformation', {}).get('score', None)
        except Exception as e:
            print(f"Error with Hive API: {e}")
        
        return None
    
    def _extract_claims_from_content(self, content):
        """Extract potential factual claims from content"""
        # Simple claim extraction - look for statements that could be fact-checked
        claims = []
        
        # Look for sentences that contain numbers, dates, or specific claims
        sentences = re.split(r'[.!?]+', content)
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) > 20 and len(sentence) < 200:
                # Look for sentences with numbers, dates, or specific claims
                if (re.search(r'\d+', sentence) or 
                    re.search(r'\b(according to|study shows|research indicates|experts say|officials say)\b', sentence, re.IGNORECASE)):
                    claims.append(sentence)
        
        return claims[:5]  # Return top 5 claims
    
    def _analyze_content_indicators(self, content):
        """Analyze content for fake news indicators"""
        content_lower = content.lower()
        
        # Use indicators from config
        fake_indicators = FAKE_NEWS_INDICATORS if FAKE_NEWS_INDICATORS else [
            'fake news', 'conspiracy', 'shocking', 'you won\'t believe',
            'doctors hate', 'one weird trick', 'miracle cure', 'secret',
            'they don\'t want you to know', 'mainstream media lies',
            'clickbait', 'viral', 'going viral', 'shocking truth',
            'what they don\'t want you to know', 'insider information',
            'exclusive', 'breaking', 'urgent', 'last chance',
            'limited time', 'act now', 'don\'t miss out',
            'government cover-up', 'suppressed', 'censored',
            'alternative facts', 'fake media', 'fake news media',
            'deep state', 'global elite', 'illuminati', 'new world order'
        ]
        
        credible_indicators = CREDIBLE_NEWS_INDICATORS if CREDIBLE_NEWS_INDICATORS else [
            'study shows', 'research indicates', 'according to experts',
            'peer-reviewed', 'scientific evidence', 'official statement',
            'verified sources', 'fact-checked', 'journal article',
            'academic study', 'university research', 'published in',
            'according to data', 'statistics show', 'official report',
            'government report', 'verified by', 'confirmed by',
            'multiple sources', 'reliable source', 'credible source',
            'fact-check', 'verified', 'confirmed', 'official'
        ]
        
        fake_score = sum(1 for indicator in fake_indicators if indicator in content_lower)
        credible_score = sum(1 for indicator in credible_indicators if indicator in content_lower)
        
        return {
            'fake_indicators_found': fake_score,
            'credible_indicators_found': credible_score,
            'total_indicators': fake_score + credible_score,
            'fake_ratio': fake_score / (fake_score + credible_score) if (fake_score + credible_score) > 0 else 0
        }
    
    def _determine_overall_verdict(self, analysis_results):
        """Determine overall verdict based on all analysis results"""
        # Weight different factors
        source_weight = 0.3
        content_weight = 0.4
        fact_check_weight = 0.2
        misinformation_weight = 0.1
        
        score = 0.5  # Start neutral
        
        # Source reliability
        source_reliability = analysis_results.get('source_reliability', 'unknown')
        if source_reliability == 'reliable':
            score += 0.2
        elif source_reliability == 'unreliable':
            score -= 0.2
        
        # Content analysis
        content_analysis = analysis_results.get('content_analysis', {})
        fake_ratio = content_analysis.get('fake_ratio', 0)
        score -= fake_ratio * 0.3
        
        # Fact check results
        fact_check_results = analysis_results.get('fact_check_results', [])
        if fact_check_results:
            # Count verified vs unverified claims
            verified_claims = sum(1 for claim in fact_check_results if claim.get('claimReview', [{}])[0].get('textualRating') in ['TRUE', 'MOSTLY_TRUE'])
            total_claims = len(fact_check_results)
            if total_claims > 0:
                verification_ratio = verified_claims / total_claims
                score += (verification_ratio - 0.5) * 0.2
        
        # Misinformation score
        misinformation_score = analysis_results.get('misinformation_score')
        if misinformation_score is not None:
            score -= misinformation_score * 0.1
        
        # Determine verdict
        if score > 0.4:  # Updated threshold: confidence > 0.4 = real
            return 'likely_real'
        elif score < 0.3:
            return 'likely_fake'
        else:
            return 'uncertain'
    
    def _get_article_from_newsapi(self, url):
        """Try to get article information from News API"""
        try:
            # Extract domain from URL for better search
            parsed_url = urlparse(url)
            domain = parsed_url.netloc.replace('www.', '')
            
            # Search for the article in News API using domain
            search_url = f"{self.base_url}/everything"
            params = {
                'q': domain,
                'apiKey': self.api_key,
                'language': 'en',
                'sortBy': 'relevancy',
                'pageSize': 5
            }
            
            response = requests.get(search_url, params=params, headers=self.headers, timeout=10)
            if response.status_code == 200:
                data = response.json()
                if data.get('articles') and len(data['articles']) > 0:
                    # Find the most relevant article
                    for article in data['articles']:
                        article_url = article.get('url', '')
                        if url in article_url or article_url in url:
                            return {
                                'title': article.get('title', ''),
                                'content': (article.get('description', '') + ' ' + (article.get('content', '') or '')).strip(),
                                'source': article.get('source', {}).get('name', ''),
                                'url': article.get('url', url),
                                'published_at': article.get('publishedAt', ''),
                                'author': article.get('author', ''),
                                'extraction_method': 'news_api'
                            }
                    
                    # If no exact match, return the first article
                    article = data['articles'][0]
                    return {
                        'title': article.get('title', ''),
                        'content': (article.get('description', '') + ' ' + (article.get('content', '') or '')).strip(),
                        'source': article.get('source', {}).get('name', ''),
                        'url': article.get('url', url),
                        'published_at': article.get('publishedAt', ''),
                        'author': article.get('author', ''),
                        'extraction_method': 'news_api'
                    }
        except Exception as e:
            print(f"Error getting article from News API: {e}")
        
        return None
    
    def get_news_sources(self):
        """Get list of news sources from News API"""
        try:
            url = f"{self.base_url}/sources"
            params = {
                'apiKey': self.api_key,
                'language': 'en',
                'country': 'us'
            }
            
            response = requests.get(url, params=params, headers=self.headers, timeout=10)
            if response.status_code == 200:
                data = response.json()
                return data.get('sources', [])
        except Exception as e:
            print(f"Error getting news sources: {e}")
        
        return []
    
    def analyze_source_reliability(self, source_name):
        """Analyze the reliability of a news source"""
        if not source_name:
            return 'unknown'
        
        # Use sources from config
        reliable_sources = RELIABLE_SOURCES if RELIABLE_SOURCES else [
            'reuters', 'associated press', 'ap', 'bbc', 'cnn', 'nbc', 'abc', 'cbs',
            'the new york times', 'washington post', 'wall street journal', 'usa today',
            'npr', 'pbs', 'time', 'newsweek', 'the atlantic', 'the economist',
            'scientific american', 'nature', 'science', 'national geographic',
            'forbes', 'bloomberg', 'cnbc', 'fox news', 'msnbc', 'al jazeera'
        ]
        
        unreliable_sources = UNRELIABLE_SOURCES if UNRELIABLE_SOURCES else [
            'infowars', 'breitbart', 'daily stormer', 'stormfront', 'the blaze',
            'natural news', 'health impact news', 'collective evolution',
            'before it\'s news', 'your news wire', 'activist post',
            'conspiracy', 'truth', 'real news', 'alternative news'
        ]
        
        source_lower = source_name.lower()
        
        for reliable in reliable_sources:
            if reliable in source_lower:
                return 'reliable'
        
        for unreliable in unreliable_sources:
            if unreliable in source_lower:
                return 'unreliable'
        
        return 'unknown'
    
    def test_api_connection(self):
        """Test the News API connection"""
        try:
            url = f"{self.base_url}/sources"
            params = {
                'apiKey': self.api_key,
                'language': 'en',
                'country': 'us'
            }
            
            response = requests.get(url, params=params, headers=self.headers, timeout=10)
            if response.status_code == 200:
                return True, "API connection successful"
            else:
                return False, f"API error: {response.status_code}"
        except Exception as e:
            return False, f"Connection error: {str(e)}" 