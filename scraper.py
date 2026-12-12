"""
ProductScraper: Free web scraping using DuckDuckGo Search + Trafilatura
- DuckDuckGo: No API key needed, no rate limits
- Trafilatura: Extracts main text content from web pages
"""

import time
import random
import logging
from typing import List, Dict
from ddgs import DDGS
import trafilatura

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ProductScraper:
    """
    Scrapes product reviews from multiple sources without API keys.
    Strategy: Cast a wide net across diverse sources to avoid bias.
    """

    def __init__(self, max_results_per_query: int = 10):
        self.max_results_per_query = max_results_per_query

    def generate_queries(self, company: str) -> List[str]:
        """
        Generate 4 targeted search queries to capture different angles.
        - Reviews: User opinions
        - Complaints: Pain points
        - Alternatives: Competitive landscape
        - Features: Feature requests
        """
        return [
            f"{company} reviews reddit",
            f"{company} complaints issues problems",
            f"{company} alternatives competitors",
            f"{company} feature requests wishlist"
        ]

    def search_links(self, query: str) -> List[str]:
        """
        Execute DuckDuckGo search (completely free, no API key needed).
        Returns: List of URLs from search results.
        """
        links = []
        try:
            logger.info(f"🔍 Searching: {query}")
            with DDGS() as ddgs:
                results = ddgs.text(query, max_results=self.max_results_per_query)
                for result in results:
                    links.append(result['href'])

            # Be polite: add delay between requests
            delay = random.uniform(1.0, 2.0)
            time.sleep(delay)

            logger.info(f"✓ Found {len(links)} URLs for: {query}")

        except Exception as e:
            logger.warning(f"⚠ Search failed for '{query}': {str(e)}")

        return links

    def extract_content(self, url: str) -> str:
        """
        Extract main body text from a webpage.
        Trafilatura removes: navigation menus, footers, ads, boilerplate
        Returns: Clean text content, empty string if extraction fails
        """
        try:
            # Fetch the webpage
            downloaded = trafilatura.fetch_url(url)

            if downloaded:
                # Extract main text body only (no ads, menus, etc.)
                extracted_text = trafilatura.extract(
                    downloaded,
                    include_comments=False,
                    include_tables=False
                )
                return extracted_text if extracted_text else ""

        except Exception as e:
            logger.warning(f"⚠ Could not extract content from {url}: {str(e)}")

        return ""

    def run(self, company: str) -> List[Dict[str, str]]:
        """
        Main pipeline: Generate queries -> Search -> Scrape -> Validate

        Returns: List of dicts with 'source' (URL) and 'text' (content)
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"🚀 STARTING SCRAPE: {company}")
        logger.info(f"{'='*60}\n")

        # Step 1: Generate search queries
        queries = self.generate_queries(company)
        unique_urls = set()

        # Step 2: Search for URLs
        for query in queries:
            urls = self.search_links(query)
            unique_urls.update(urls)

        logger.info(f"\n📊 Total unique URLs found: {len(unique_urls)}")

        # Step 3: Extract content from each URL
        scraped_data = []
        url_list = list(unique_urls)[:25]  # Cap to stay fast and within rate limits

        logger.info(f"📄 Extracting text from {len(url_list)} URLs...\n")

        for idx, url in enumerate(url_list, 1):
            logger.info(f"[{idx}/{len(url_list)}] Extracting: {url[:60]}...")

            text = self.extract_content(url)

            # Only keep high-quality extractions
            if text and len(text.strip()) > 300:
                # TODO: Adjust text length cap if needed (currently 3000 chars)
                # Longer text = more context but slower LLM processing
                scraped_data.append({
                    "source": url,
                    "text": text[:3000]  # Limit to 3000 chars per page
                })
                logger.info(f"✓ Extracted {len(text)} chars")
            else:
                logger.info(f"✗ Text too short ({len(text)} chars), skipping")

            # Polite delay between requests
            time.sleep(random.uniform(0.5, 1.0))

        logger.info(f"\n{'='*60}")
        logger.info(f"✓ SUCCESS: Collected {len(scraped_data)} quality sources")
        logger.info(f"{'='*60}\n")

        return scraped_data
