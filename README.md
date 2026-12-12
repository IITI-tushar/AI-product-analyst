# AI Product Analyst

Type a product name and get a dashboard of what people say about it: sentiment, pain points, feature requests, competitors, and a short strategy report.

Web search needs no API key. The analysis uses an LLM on Groq, which has a free tier.

## How it works

1. `scraper.py` searches DuckDuckGo and extracts the text of up to 25 pages.
2. `analyzer.py` asks the LLM to turn each page into JSON.
3. The LLM groups findings that mean the same thing.
4. `app.py` counts how many sources mention each group, draws the charts, links every finding to its pages and asks the LLM for a report.

## Run it

You need Python 3.10 to 3.12 and a free key from [Groq](https://console.groq.com/keys).

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
echo "GROQ_API_KEY=your_key_here" > .env
streamlit run app.py
```

## Limitations

- Results depend on what the search returns, and some sites block scraping.
- Grouping is done by the LLM, so it can merge or miss similar findings.
- Scraped page text is sent to Groq, and the free tier is rate limited.
- The LLM can get things wrong, so check the sources before acting on a report.
- There are no automated tests yet.
