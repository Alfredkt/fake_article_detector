# Fake News Detector

A comprehensive Django web application that analyzes news articles to detect fake news using machine learning, fact-checking APIs, and content analysis.

## Features

- **URL Analysis**: Extract and analyze articles directly from URLs
- **Enhanced Text Extraction**: Multiple extraction methods (newspaper3k, readability approach, web scraping)
- **Fact-Checking Integration**: Google Fact Check API and Hive misinformation detection
- **ML Model**: Trained machine learning model for fake news classification
- **Source Reliability**: Analysis of news source credibility
- **Content Indicators**: Detection of fake news and credible news indicators
- **User Feedback**: Allow users to provide corrections and feedback
- **Training Dashboard**: Add training data and retrain the model
- **Results Dashboard**: View and filter analysis results

## Tech Stack

- **Backend**: Django 5.2.4
- **Frontend**: Bootstrap 5, jQuery
- **ML Libraries**: scikit-learn, transformers, torch, tensorflow
- **Text Processing**: NLTK, TextBlob, newspaper3k
- **APIs**: News API, Google Fact Check API, Hive AI
- **Database**: SQLite (development), PostgreSQL (production)

## Installation

### Prerequisites

- Python 3.8+
- pip
- Git

### Setup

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

## Configuration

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

### Environment Variables

Create a `.env` file in the project root:
```env
DEBUG=True
SECRET_KEY=your-secret-key-here
DATABASE_URL=sqlite:///db.sqlite3
ALLOWED_HOSTS=localhost,127.0.0.1
```

## Usage

### Analyzing Articles

1. **URL Analysis**
   - Go to the home page
   - Enter a news article URL
   - Click "Analyze URL"
   - View results with confidence scores and explanations

2. **Manual Text Analysis**
   - Enter article title and content manually
   - Click "Analyze Article"
   - Get instant results

### Training the Model

1. **Add Training Data**
   - Go to Training Dashboard
   - Add fake and real news samples
   - Include title, content, and classification

2. **Train Model**
   - Click "Train Model" when you have sufficient data
   - View model performance metrics
   - The new model will be used for future analyses

### Viewing Results

- **Results Dashboard**: View all analyzed articles with filtering options
- **Article Details**: Click on individual articles for detailed analysis
- **Feedback**: Provide corrections to improve the system

## Deployment

### Option 1: Heroku (Recommended for beginners)

1. **Install Heroku CLI**
   ```bash
   # Download from https://devcenter.heroku.com/articles/heroku-cli
   ```

2. **Create Heroku app**
   ```bash
   heroku create your-app-name
   ```

3. **Add PostgreSQL**
   ```bash
   heroku addons:create heroku-postgresql:mini
   ```

4. **Set environment variables**
   ```bash
   heroku config:set SECRET_KEY=your-secret-key
   heroku config:set DEBUG=False
   heroku config:set ALLOWED_HOSTS=your-app-name.herokuapp.com
   ```

5. **Deploy**
   ```bash
   git add .
   git commit -m "Initial deployment"
   git push heroku main
   ```

6. **Run migrations**
   ```bash
   heroku run python manage.py migrate
   ```

### Option 2: Railway

1. **Connect GitHub repository**
   - Go to [Railway](https://railway.app/)
   - Connect your GitHub account
   - Select the repository

2. **Configure environment**
   - Add environment variables in Railway dashboard
   - Set `DATABASE_URL` to PostgreSQL connection string

3. **Deploy**
   - Railway will automatically deploy on push to main branch

### Option 3: DigitalOcean App Platform

1. **Create app**
   - Go to DigitalOcean App Platform
   - Connect GitHub repository
   - Select Python environment

2. **Configure**
   - Set build command: `pip install -r requirements.txt`
   - Set run command: `gunicorn fake_news_detector_project.wsgi:application`
   - Add environment variables

3. **Deploy**
   - DigitalOcean will handle the deployment automatically

### Option 4: VPS (Advanced)

1. **Set up server**
   ```bash
   # Install dependencies
   sudo apt update
   sudo apt install python3 python3-pip nginx postgresql
   ```

2. **Clone and setup**
   ```bash
   git clone https://github.com/yourusername/fake-news-detector.git
   cd fake-news-detector
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Configure Gunicorn**
   ```bash
   pip install gunicorn
   ```

4. **Set up Nginx**
   ```bash
   # Create nginx configuration
   sudo nano /etc/nginx/sites-available/fake-news-detector
   ```

5. **Configure systemd service**
   ```bash
   # Create service file
   sudo nano /etc/systemd/system/fake-news-detector.service
   ```

## Production Settings

Update `fake_news_detector_project/settings.py` for production:

```python
DEBUG = False
ALLOWED_HOSTS = ['your-domain.com', 'your-app.herokuapp.com']

# Use environment variables for sensitive data
SECRET_KEY = os.environ.get('SECRET_KEY')
DATABASES = {
    'default': dj_database_url.parse(os.environ.get('DATABASE_URL'))
}

# Static files
STATIC_ROOT = os.path.join(BASE_DIR, 'staticfiles')
STATICFILES_STORAGE = 'whitenoise.storage.CompressedManifestStaticFilesStorage'
```

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [News API](https://newsapi.org/) for news data
- [Google Fact Check Tools](https://developers.google.com/fact-check/tools/api) for fact-checking
- [Hive AI](https://thehive.ai/) for misinformation detection
- [Django](https://www.djangoproject.com/) for the web framework
- [Bootstrap](https://getbootstrap.com/) for the UI framework

## Support

If you encounter any issues or have questions:

1. Check the [Issues](https://github.com/yourusername/fake-news-detector/issues) page
2. Create a new issue with detailed description
3. Contact: your-email@example.com

## Roadmap

- [ ] Real-time fact-checking updates
- [ ] Multi-language support
- [ ] Mobile app
- [ ] Advanced ML models
- [ ] API endpoints for third-party integration
- [ ] Batch processing for multiple URLs
- [ ] User authentication and personalization #   f a k e _ a r t i c l e _ d e t e c t o r  
 