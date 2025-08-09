#!/usr/bin/env bash
set -o errexit

gunicorn fake_news_detector_project.wsgi:application --log-file - --bind 0.0.0.0:$PORT

