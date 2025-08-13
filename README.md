# 🚨 Fake News Detector

A comprehensive Django web application that analyzes news articles to detect fake news using machine learning, fact-checking APIs, and advanced content analysis techniques.

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![Django](https://img.shields.io/badge/Django-5.2+-green.svg)](https://www.djangoproject.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## ✨ Features

- 🔗 **URL Analysis**: Extract and analyze articles directly from URLs
- 📰 **Enhanced Text Extraction**: Multiple extraction methods (newspaper3k, readability, web scraping)
- ✅ **Fact-Checking Integration**: Google Fact Check API and Hive misinformation detection
- 🤖 **ML Model**: Trained machine learning model for fake news classification
- 🏛️ **Source Reliability**: Analysis of news source credibility
- 📊 **Content Indicators**: Detection of fake news and credible news indicators
- 💬 **User Feedback**: Allow users to provide corrections and feedback
- 📈 **Training Dashboard**: Add training data and retrain the model
- 📋 **Results Dashboard**: View and filter analysis results

## 🛠️ Tech Stack

- **Backend**: Django 5.2.4
- **Frontend**: Bootstrap 5, jQuery
- **ML Libraries**: scikit-learn, transformers, torch, tensorflow
- **Text Processing**: NLTK, TextBlob, newspaper3k
- **APIs**: News API, Google Fact Check API, Hive AI
- **Database**: SQLite (development), PostgreSQL (production)
- **Deployment**: Render (with PostgreSQL)

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- pip
- Git

### Local Development Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/fake-news-detector.git
   cd fake-news-detector
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   # On Windows
   venv\Scripts\activate
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   ```bash
   # Copy the config file
   cp news_analyzer/config.py news_analyzer/config_local.py
   # Edit config_local.py with your API keys
   ```

5. **Run migrations**
   ```bash
   python manage.py migrate
   ```

6. **Create superuser (optional)**
   ```bash
   python manage.py createsuperuser
   ```

7. **Run the development server**
   ```bash
   python manage.py runserver
   ```

8. **Access the application**
   - Open http://127.0.0.1:8000 in your browser
   - Admin panel: http://127.0.0.1:8000/admin

## 🌐 Deployment

### Deploy to Render (Recommended)

This project is pre-configured for easy deployment on Render with PostgreSQL.

1. **Fork/Clone this repository to your GitHub account**

2. **Deploy on Render:**
   - Go to [render.com](https://render.com)
   - Sign up/Login with GitHub
   - Click "New +" → "Blueprint"
   - Connect your GitHub repository
   - Render will automatically detect the `render.yaml` and deploy

3. **Environment Variables** (automatically set by Render):
   - `DATABASE_URL` - PostgreSQL connection
   - `SECRET_KEY` - Auto-generated
   - `DEBUG=False` - Production mode
   - `PYTHON_VERSION=3.11.7`

4. **After deployment:**
   - Access your app at the provided URL
   - Run migrations if needed via Render Shell

### Manual Deployment

If you prefer manual deployment:

1. **Create a new Web Service on Render**
2. **Set Build Command:** `pip install -r requirements.txt && python manage.py collectstatic --noinput`
3. **Set Start Command:** `gunicorn fake_news_detector_project.wsgi:application --bind 0.0.0.0:$PORT`
4. **Add Environment Variables:**
   ```
   SECRET_KEY = [generate with: python -c "import secrets; print(secrets.token_urlsafe(50))"]
   DEBUG = False
   ALLOWED_HOSTS = your-app-name.onrender.com
   CSRF_TRUSTED_ORIGINS = https://your-app-name.onrender.com
   ```

## ⚙️ Configuration

### API Keys Setup

1. **News API** (Already configured)
   - Get free API key from [News API](https://newsapi.org/)

2. **Google Fact Check API** (Optional)
   - Get API key from [Google Fact Check Tools](https://developers.google.com/fact-check/tools/api)
   - Add to `news_analyzer/config_local.py`:
     ```python
     GOOGLE_FACT_CHECK_API_KEY = "your_api_key_here"
     ```

3. **Hive API** (Optional)
   - Get API key from [Hive AI](https://thehive.ai/)
   - Add to `news_analyzer/config_local.py`:
     ```python
     HIVE_API_KEY = "your_api_key_here"
     ```

## 📁 Project Structure

```
fake_news_detector/
├── fake_news_detector_project/  # Django project settings
├── news_analyzer/               # Main Django app
│   ├── models.py               # Database models
│   ├── views.py                # View logic
│   ├── services.py             # Business logic
│   ├── enhanced_analysis.py    # ML and analysis functions
│   └── templates/              # HTML templates
├── data/                       # Training data (gitignored)
├── models/                     # Trained models (gitignored)
├── requirements.txt            # Python dependencies
├── render.yaml                 # Render deployment config
├── Procfile                    # Heroku deployment config
└── README.md                   # This file
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [News API](https://newsapi.org/) for news data
- [Google Fact Check Tools](https://developers.google.com/fact-check/tools/api) for fact-checking
- [Hive AI](https://thehive.ai/) for misinformation detection
- [Django](https://www.djangoproject.com/) for the web framework
- [Render](https://render.com/) for hosting

## 📞 Support

If you encounter any issues or have questions:

1. Check the [Issues](https://github.com/yourusername/fake-news-detector/issues) page
2. Create a new issue with detailed information
3. Include error messages and steps to reproduce

---

**Made with ❤️ for a more informed world**