# Enhanced URL Analysis Workflow

This document explains the enhanced URL analysis workflow implemented in the Fake News Detector project.

## Overview

The enhanced URL analyzer implements a multi-step workflow for analyzing news articles:

1. **Text Extraction**: Extract text from the URL using multiple methods
2. **Fact-Checking**: Pass the text to fact-checking APIs
3. **Misinformation Detection**: Use specialized models for misinformation detection
4. **Combined Analysis**: Combine all results for final verdict

## Text Extraction Methods

The system tries multiple extraction methods in order of preference:

### 1. Newspaper3k (Primary)
- Uses the `newspaper3k` library with enhanced configuration
- Better content extraction with proper article parsing
- Extracts title, content, authors, and publication date

### 2. Readability Approach (Secondary)
- Simulates Readability.js approach
- Uses BeautifulSoup with content-specific selectors
- Focuses on main content areas

### 3. Enhanced Web Scraping (Fallback)
- Multiple strategies for content extraction
- Handles various website structures
- Robust fallback method

### 4. News API (Last Resort)
- Uses News API to find related articles
- Useful when direct extraction fails

## Fact-Checking Integration

### Google Fact Check API
- Extracts claims from article content
- Searches for fact-checked versions of claims
- Provides verification status for statements

**Setup**: Get API key from [Google Fact Check Tools](https://developers.google.com/fact-check/tools/api)

### Hive API for Misinformation Detection
- Specialized AI model for misinformation detection
- Provides confidence scores for fake news detection
- Analyzes content patterns and indicators

**Setup**: Get API key from [Hive AI](https://thehive.ai/)

## Configuration

Create a `config_local.py` file in the `news_analyzer` directory with your API keys:

```python
# Google Fact Check API
GOOGLE_FACT_CHECK_API_KEY = "your_google_api_key_here"

# Hive API for misinformation detection
HIVE_API_KEY = "your_hive_api_key_here"

# Optional: OpenAI API for GPT-based classification
OPENAI_API_KEY = "your_openai_api_key_here"
```

## Analysis Components

### 1. Source Reliability Analysis
- Checks against lists of reliable/unreliable sources
- Configurable source lists in `config.py`
- Provides source credibility assessment

### 2. Content Indicator Analysis
- Analyzes text for fake news indicators
- Looks for credible news indicators
- Calculates fake/credible ratio

### 3. Fact-Checking Results
- Extracts factual claims from content
- Searches for verified fact-checks
- Provides verification status

### 4. Misinformation Detection
- AI-powered content analysis
- Pattern recognition for fake news
- Confidence scoring

## Final Verdict Calculation

The system combines all analysis results:

1. **ML Model Result**: Base classification from trained model
2. **Source Reliability**: Adjusts confidence based on source
3. **Content Analysis**: Considers fake/credible indicators
4. **Fact-Checking**: Incorporates verified fact-checks
5. **Misinformation Score**: AI detection results

### Confidence Adjustment
- **High Confidence (>0.4)**: Likely Real
- **Low Confidence (<0.3)**: Likely Fake
- **Medium Confidence (0.3-0.4)**: Uncertain

## Usage

The enhanced analysis is automatically used when analyzing URLs through the web interface. The system will:

1. Extract content using the best available method
2. Run all configured fact-checking analyses
3. Combine results for final verdict
4. Provide detailed explanation of findings

## API Requirements

### Required APIs
- **News API**: Already configured (free tier available)
- **Google Fact Check API**: Optional but recommended
- **Hive API**: Optional but recommended

### Optional APIs
- **OpenAI API**: For GPT-based classification (future enhancement)

## Error Handling

The system gracefully handles:
- Missing API keys (falls back to basic analysis)
- Failed extractions (tries multiple methods)
- API timeouts (continues with available data)
- Invalid URLs (provides clear error messages)

## Performance Considerations

- Content extraction timeout: 15 seconds
- Maximum content length: 5000 characters
- Maximum claims to fact-check: 3 per article
- Caching of analysis results (future enhancement)

## Future Enhancements

1. **GPT-based Classification**: Integrate OpenAI for advanced text analysis
2. **Result Caching**: Cache analysis results to improve performance
3. **Batch Processing**: Analyze multiple URLs simultaneously
4. **Custom Models**: Train domain-specific fake news detectors
5. **Real-time Updates**: Live fact-checking as new information becomes available 