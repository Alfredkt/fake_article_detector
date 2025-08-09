#!/usr/bin/env bash
set -o errexit

pip install --upgrade pip
pip install -r requirements.txt

# Collect static files and run migrations during build step
python manage.py collectstatic --noinput
python manage.py migrate --noinput

