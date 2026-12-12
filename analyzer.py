"""
IntelligenceAnalyzer: sends scraped text to an LLM on Groq and gets structured insights back.

Needs a free API key from https://console.groq.com/keys in a .env file:
    GROQ_API_KEY=your_key_here
"""

import os
import json
import time
import logging
import requests
from typing import List, Dict, Any
from dotenv import load_dotenv

load_dotenv()  # reads GROQ_API_KEY from .env
logger = logging.getLogger(__name__)


class IntelligenceAnalyzer:
    """
    Analyzes scraped text with an LLM.
    Extracts: pain points, feature requests, competitors, sentiment
    """

    def __init__(self, model_name: str = "openai/gpt-oss-20b"):
        self.model_name = model_name
        self.url = "https://api.groq.com/openai/v1/chat/completions"
        self.api_key = os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("GROQ_API_KEY is missing. Add it to the .env file.")

    def _call_llm(self, messages: List[Dict[str, str]], as_json: bool = False) -> str:
        """
        Send a chat request to Groq and return the reply text.
        Returns an empty string if the request fails.
        """
        payload = {
            "model": self.model_name,
            "messages": messages,
            "reasoning_effort": "low"  # faster and uses fewer tokens
        }
        if as_json:
            payload["response_format"] = {"type": "json_object"}

        try:
            for attempt in range(4):
                response = requests.post(
                    self.url,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json=payload,
                    timeout=60
                )
                # 429 means the free-tier rate limit was hit: wait, then retry
                if response.status_code != 429 or attempt == 3:
                    break
                wait = float(response.headers.get("retry-after", 10))
                if wait > 60:
                    break  # a daily limit, waiting will not help
                logger.info(f"Rate limit hit, waiting {wait:.0f}s...")
                time.sleep(wait)

            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"] or ""

        except Exception as e:
            logger.error(f"✗ LLM error: {str(e)}")
            return ""

    def analyze_batch(self, scraped_data: List[Dict[str, str]]) -> List[Dict[str, Any]]:
        """
        Analyze each scraped page independently and extract structured JSON.

        Strategy: Process one page at a time to avoid overwhelming context window

        Returns: List of JSON objects with keys:
                 pain_points, feature_requests, competitors, sentiment
        """
        extracted_reports = []

        system_prompt = (
            "You are a Product Intelligence AI. Your job is to analyze user feedback "
            "and extract structured insights.\n\n"
            "You MUST respond ONLY with valid JSON (no other text).\n"
            "Your response must have EXACTLY these 4 keys:\n"
            '{"pain_points": [], "feature_requests": [], "competitors": [], "sentiment": ""}\n\n'
            "Rules:\n"
            "- pain_points: Array of 3-5 strings describing what users complain about\n"
            "- feature_requests: Array of 3-5 strings describing wanted features\n"
            "- competitors: Array of competitor product names mentioned\n"
            "- sentiment: ONE word only: 'Positive', 'Neutral', or 'Negative'\n"
            "- Keep strings short (under 80 chars)\n"
            "- Return ONLY JSON, nothing else"
        )

        logger.info("\n" + "="*60)
        logger.info("📊 ANALYZING TEXT WITH LLM")
        logger.info("="*60 + "\n")

        for idx, item in enumerate(scraped_data, 1):
            logger.info(f"[{idx}/{len(scraped_data)}] Processing: {item['source'][:50]}...")

            # Create the user message
            user_message = (
                f"Analyze this product feedback and extract insights:\n\n"
                f"{item['text']}"
            )

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message}
            ]

            # Call LLM
            response_text = self._call_llm(messages, as_json=True)

            # Try to parse as JSON
            try:
                parsed_json = json.loads(response_text)

                # Validate required keys exist
                required_keys = {"pain_points", "feature_requests", "competitors", "sentiment"}
                if not all(key in parsed_json for key in required_keys):
                    logger.warning(f"  ⚠ Missing keys in JSON response, skipping")
                    continue

                # Small models sometimes return the wrong types, so clean them up
                for key in ("pain_points", "feature_requests", "competitors"):
                    values = parsed_json[key] if isinstance(parsed_json[key], list) else []
                    parsed_json[key] = [v for v in values if isinstance(v, str) and v.strip()]
                parsed_json["sentiment"] = str(parsed_json["sentiment"]).strip().capitalize()

                parsed_json["source"] = item["source"]
                extracted_reports.append(parsed_json)
                logger.info(f"  ✓ Extracted {len(parsed_json.get('pain_points', []))} insights")

            except json.JSONDecodeError:
                logger.warning(f"  ⚠ Invalid JSON from LLM, skipping this source")
                continue

        logger.info("\n" + "="*60)
        logger.info(f"✓ SUCCESS: Analyzed {len(extracted_reports)} sources")
        logger.info("="*60 + "\n")

        return extracted_reports

    def group_similar(self, findings: List[tuple]) -> List[Dict[str, Any]]:
        """
        Group findings that mean the same thing.

        Takes (text, source_url) pairs. The LLM only decides which ones belong
        together; the links are tracked here in code.
        """
        numbered = "\n".join(f"{i}. {text}" for i, (text, _) in enumerate(findings))
        prompt = (
            "Group the items below only when they describe the same specific problem or "
            "feature. Never use broad labels such as 'Limitations' or 'Usability'. If "
            "unsure, keep items separate. Respond ONLY with JSON: "
            '{"groups": [{"label": "short name", "ids": [0, 3]}]}'
        )

        groups = []
        if findings:
            response_text = self._call_llm(
                [{"role": "system", "content": prompt}, {"role": "user", "content": numbered}],
                as_json=True
            )
            try:
                groups = [(str(g["label"]), list(g["ids"])) for g in json.loads(response_text)["groups"]]
            except (json.JSONDecodeError, KeyError, TypeError):
                logger.warning("  ⚠ Grouping failed, showing findings ungrouped")

        results = []
        used = set()
        # Anything the LLM left out stays as its own group, so nothing is lost
        for label, ids in groups + [(text, [i]) for i, (text, _) in enumerate(findings)]:
            ids = [i for i in ids if isinstance(i, int) and 0 <= i < len(findings) and i not in used]
            if not ids:
                continue
            used.update(ids)
            results.append({
                "label": label,
                "sources": sorted({findings[i][1] for i in ids}),
                "wording": [findings[i][0] for i in ids]
            })

        return sorted(results, key=lambda g: len(g["sources"]), reverse=True)

    def generate_final_insights(
        self,
        company: str,
        aggregated_data: Dict[str, Any]
    ) -> str:
        """
        Generate a CEO-level strategic report using aggregated metrics.

        Takes the frequency tables and sentiment scores, then synthesizes
        them into actionable business insights and product strategy recommendations.
        """
        logger.info("\n" + "="*60)
        logger.info("📝 GENERATING EXECUTIVE REPORT")
        logger.info("="*60 + "\n")

        system_prompt = (
            "You are a Chief Product Officer writing a strategic market analysis report. "
            "Be concise, data-driven, and action-oriented. "
            "Use only the data provided. Do not add facts, numbers or trends that are not in it. "
            "The sample is small, so say so and do not generalise beyond it."
        )

        # Format the aggregated data nicely
        pain_points_text = "\n".join(
            list(aggregated_data["pain_points"])[:5]
        ) if aggregated_data.get("pain_points") else "None identified"

        feature_requests_text = "\n".join(
            list(aggregated_data["feature_requests"])[:5]
        ) if aggregated_data.get("feature_requests") else "None identified"

        competitors_text = "\n".join(
            list(aggregated_data["competitors"])[:5]
        ) if aggregated_data.get("competitors") else "None identified"

        sentiment_data = aggregated_data.get("sentiment", {})

        user_message = f"""
Generate an executive product strategy report for: {company}

Based on this market data:

TOP PAIN POINTS (What users complain about):
{pain_points_text}

TOP FEATURE REQUESTS (What users want):
{feature_requests_text}

COMPETITOR MENTIONS:
{competitors_text}

SENTIMENT DISTRIBUTION:
{json.dumps(sentiment_data, indent=2)}

Please write a concise 3-4 paragraph report with these sections:
1. Market Position Summary (1 paragraph)
2. Top 3 User Frustrations & Impact (1 paragraph)
3. Product Roadmap Recommendations (1 paragraph)
4. Competitive Differentiation Strategy (1 paragraph)

Keep it professional, data-driven, and actionable.
"""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ]

        report = self._call_llm(messages)

        logger.info("✓ Report generated successfully\n")

        return report if report else "Report generation failed. Check your Groq API key and rate limit."
