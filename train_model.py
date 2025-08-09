#!/usr/bin/env python
"""
Script to train the fake news detection model with the imported dataset
"""

import os
import django
import pickle
from datetime import datetime

# Setup Django environment
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'fake_news_detector_project.settings')
django.setup()

from news_analyzer.models import TrainingData, ModelPerformance, ModelFile
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import numpy as np

def train_fake_news_model():
    """Train the fake news detection model"""
    print("=== Fake News Detection Model Training ===")
    
    # Get training data
    print("Loading training data from database...")
    training_data = TrainingData.objects.all()
    
    if training_data.count() < 100:
        print(f"Error: Need at least 100 training samples, found {training_data.count()}")
        return False
    
    print(f"Found {training_data.count()} training samples")
    
    # Prepare data
    print("Preparing training data...")
    texts = []
    labels = []
    
    for item in training_data:
        # Combine title and content for analysis
        combined_text = f"{item.title} {item.content}"
        texts.append(combined_text)
        labels.append(1 if item.is_fake else 0)  # 1 for fake, 0 for real
    
    print(f"Data distribution:")
    fake_count = sum(labels)
    real_count = len(labels) - fake_count
    print(f"  Fake news: {fake_count} ({fake_count/len(labels):.1%})")
    print(f"  Real news: {real_count} ({real_count/len(labels):.1%})")
    
    # Split data
    print("Splitting data into train/test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    print(f"Training set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")
    
    # Vectorize text
    print("Vectorizing text using TF-IDF...")
    vectorizer = TfidfVectorizer(
        max_features=20000,  # Increased features for better performance
        stop_words='english',
        ngram_range=(1, 3),  # Include trigrams for better context
        min_df=3,  # Ignore terms that appear in less than 3 documents
        max_df=0.8,  # Ignore terms that appear in more than 80% of documents
        sublinear_tf=True,  # Apply sublinear tf scaling
        use_idf=True  # Enable inverse document frequency reweighting
    )
    
    X_train_vectors = vectorizer.fit_transform(X_train)
    X_test_vectors = vectorizer.transform(X_test)
    
    print(f"Feature matrix shape: {X_train_vectors.shape}")
    
    # Train model with better parameters
    print("Training enhanced Logistic Regression model...")
    model = LogisticRegression(
        random_state=42,
        max_iter=2000,  # Increased iterations
        C=0.5,  # Stronger regularization
        class_weight='balanced',  # Handle class imbalance
        solver='liblinear',  # Better for text classification
        penalty='l2'  # L2 regularization
    )
    
    model.fit(X_train_vectors, y_train)
    
    # Make predictions
    print("Making predictions on test set...")
    y_pred = model.predict(X_test_vectors)
    y_pred_proba = model.predict_proba(X_test_vectors)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    print("\n=== Model Performance ===")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    
    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Real', 'Fake']))
    
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(f"True Negatives (Real->Real): {cm[0,0]}")
    print(f"False Positives (Real->Fake): {cm[0,1]}")
    print(f"False Negatives (Fake->Real): {cm[1,0]}")
    print(f"True Positives (Fake->Fake): {cm[1,1]}")
    
    # Save model performance to database
    print("\nSaving model performance to database...")
    model_name = f"LogisticRegression_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    ModelPerformance.objects.create(
        model_name=model_name,
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1_score=f1,
        training_samples=len(X_train),
        test_samples=len(X_test)
    )
    
    # Save model and vectorizer files
    print("Saving trained model and vectorizer...")
    model_dir = 'models'
    os.makedirs(model_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    model_filename = f"fake_news_model_{timestamp}.pkl"
    vectorizer_filename = f"vectorizer_{timestamp}.pkl"
    
    model_path = os.path.join(model_dir, model_filename)
    vectorizer_path = os.path.join(model_dir, vectorizer_filename)
    
    # Save model
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    # Save vectorizer
    with open(vectorizer_path, 'wb') as f:
        pickle.dump(vectorizer, f)
    
    print(f"Model saved to: {model_path}")
    print(f"Vectorizer saved to: {vectorizer_path}")
    
    # Deactivate previous models and save to database
    print("Updating model registry...")
    ModelFile.objects.update(is_active=False)  # Deactivate all previous models
    
    model_file = ModelFile.objects.create(
        name=f"Fake News Detector - {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        file_path=model_path,
        model_type='tfidf_logistic',
        is_active=True
    )
    
    print(f"Model registered in database with ID: {model_file.id}")
    
    # Test a few examples
    print("\n=== Testing Model with Sample Predictions ===")
    test_texts = [
        "Breaking: Scientists discover cure for all diseases overnight",
        "Local government announces new infrastructure development plan",
        "SHOCKING: Aliens confirmed to be living among us says expert",
        "Economic indicators show steady growth in manufacturing sector"
    ]
    
    for text in test_texts:
        text_vector = vectorizer.transform([text])
        prediction = model.predict(text_vector)[0]
        confidence = model.predict_proba(text_vector)[0].max()
        
        result = "FAKE" if prediction == 1 else "REAL"
        print(f"Text: {text[:60]}...")
        print(f"Prediction: {result} (confidence: {confidence:.3f})")
        print()
    
    print("=== Training Complete! ===")
    print(f"Model accuracy: {accuracy:.1%}")
    print("The model is now ready to detect fake news articles.")
    
    return True

if __name__ == '__main__':
    success = train_fake_news_model()
    if success:
        print("\n✓ Model training completed successfully!")
    else:
        print("\n✗ Model training failed!")