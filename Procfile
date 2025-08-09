web: gunicorn fake_news_detector_project.wsgi:application --log-file -
release: python manage.py migrate && python manage.py collectstatic --noinput