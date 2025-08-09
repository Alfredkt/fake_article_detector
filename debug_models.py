#!/usr/bin/env python
"""
Debug script to check available models
"""

import os
import django

# Setup Django environment
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'fake_news_detector_project.settings')
django.setup()

from news_analyzer.models import ModelFile

def debug_models():
    """Debug available models"""
    print("=== Debugging Available Models ===")
    
    # Get all model files
    model_files = ModelFile.objects.all()
    
    print(f"Total model files: {model_files.count()}")
    
    for model in model_files:
        print(f"\nModel ID: {model.id}")
        print(f"Name: {model.name}")
        print(f"Type: {model.model_type}")
        print(f"Active: {model.is_active}")
        print(f"File path: {model.file_path}")
        print(f"File exists: {os.path.exists(model.file_path) if model.file_path else False}")
        print(f"Created: {model.created_at}")
    
    # Check active models
    active_models = ModelFile.objects.filter(is_active=True)
    print(f"\nActive models: {active_models.count()}")
    
    for model in active_models:
        print(f"- {model.name} ({model.model_type})")
    
    # Check logical models specifically
    logical_models = ModelFile.objects.filter(model_type='logical_random_forest')
    print(f"\nLogical reasoning models: {logical_models.count()}")
    
    for model in logical_models:
        print(f"- {model.name} (Active: {model.is_active})")

if __name__ == '__main__':
    debug_models()

