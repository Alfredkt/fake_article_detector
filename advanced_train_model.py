#!/usr/bin/env python
"""
Advanced training script with multiple algorithms and better text preprocessing
"""

import os
import django
import pickle
import re
from datetime import datetime
import numpy as np

# Setup Django environment
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'fake_news_detector_project.settings')
django.setup()

from news_analyzer.models import TrainingData, ModelPerformance, ModelFile
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

def preprocess_text(text):
    """Advanced text preprocessing"""
    # Convert to lowercase
    text = text.lower()
    
    # Remove special characters and digits
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    # Tokenize
    tokens = word_tokenize(text)
    
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    tokens = [token for token in tokens if token not in stop_words and len(token) > 2]
    
    # Stemming
    stemmer = PorterStemmer()
    tokens = [stemmer.stem(token) for token in tokens]
    
    return ' '.join(tokens)

def extract_features(texts):
    """Extract additional features from text"""
    features = []
    
    for text in texts:
        feature_dict = {}
        
        # Basic statistics
        feature_dict['length'] = len(text)
        feature_dict['word_count'] = len(text.split())
        feature_dict['avg_word_length'] = np.mean([len(word) for word in text.split()]) if text.split() else 0
        
        # Punctuation and formatting
        feature_dict['exclamation_count'] = text.count('!')
        feature_dict['question_count'] = text.count('?')
        feature_dict['uppercase_ratio'] = sum(1 for c in text if c.isupper()) / len(text) if text else 0
        
        # Suspicious patterns
        feature_dict['caps_words'] = len([word for word in text.split() if word.isupper() and len(word) > 1])
        feature_dict['has_breaking'] = 1 if 'breaking' in text.lower() else 0
        feature_dict['has_shocking'] = 1 if 'shocking' in text.lower() else 0
        feature_dict['has_urgent'] = 1 if 'urgent' in text.lower() else 0
        
        features.append(list(feature_dict.values()))
    
    return np.array(features)

def train_advanced_model():
    """Train multiple models and select the best one"""
    print("=== Advanced Fake News Detection Training ===")
    
    # Get training data
    print("Loading training data from database...")
    training_data = TrainingData.objects.all()
    
    if training_data.count() < 100:
        print(f"Error: Need at least 100 training samples, found {training_data.count()}")
        return False
    
    print(f"Found {training_data.count()} training samples")
    
    # Prepare data
    print("Preparing and preprocessing training data...")
    texts = []
    labels = []
    
    for item in training_data:
        # Combine title and content
        combined_text = f"{item.title} {item.content}"
        preprocessed_text = preprocess_text(combined_text)
        texts.append(preprocessed_text)
        labels.append(1 if item.is_fake else 0)
    
    print(f"Data distribution:")
    fake_count = sum(labels)
    real_count = len(labels) - fake_count
    print(f"  Fake news: {fake_count} ({fake_count/len(labels):.1%})")
    print(f"  Real news: {real_count} ({real_count/len(labels):.1%})")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    print(f"Training set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")
    
    # Test different vectorizers and models
    vectorizers = {
        'tfidf': TfidfVectorizer(
            max_features=15000,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=3,
            max_df=0.85,
            sublinear_tf=True
        ),
        'count': CountVectorizer(
            max_features=15000,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=3,
            max_df=0.85
        )
    }
    
    models = {
        'logistic': LogisticRegression(random_state=42, max_iter=2000, C=1.0, class_weight='balanced'),
        'random_forest': RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced'),
        'gradient_boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
        'naive_bayes': MultinomialNB(alpha=1.0),
        'svm': SVC(kernel='linear', random_state=42, class_weight='balanced', probability=True)
    }
    
    best_score = 0
    best_model = None
    best_vectorizer = None
    best_combo = None
    
    print("\nTesting different model combinations...")
    
    for vec_name, vectorizer in vectorizers.items():
        print(f"\nTesting {vec_name} vectorizer...")
        
        # Fit vectorizer
        X_train_vec = vectorizer.fit_transform(X_train)
        X_test_vec = vectorizer.transform(X_test)
        
        for model_name, model in models.items():
            print(f"  Testing {model_name}...")
            
            try:
                # Train model
                model.fit(X_train_vec, y_train)
                
                # Predict
                y_pred = model.predict(X_test_vec)
                
                # Calculate metrics
                accuracy = accuracy_score(y_test, y_pred)
                precision = precision_score(y_test, y_pred)
                recall = recall_score(y_test, y_pred)
                f1 = f1_score(y_test, y_pred)
                
                print(f"    Accuracy: {accuracy:.4f}, F1: {f1:.4f}")
                
                # Update best model
                if f1 > best_score:
                    best_score = f1
                    best_model = model
                    best_vectorizer = vectorizer
                    best_combo = f"{vec_name}_{model_name}"
                    
            except Exception as e:
                print(f"    Error with {model_name}: {e}")
    
    print(f"\nBest combination: {best_combo} with F1-score: {best_score:.4f}")
    
    # Re-train best model
    print(f"Re-training best model ({best_combo})...")
    X_train_final = best_vectorizer.fit_transform(X_train)
    X_test_final = best_vectorizer.transform(X_test)
    
    best_model.fit(X_train_final, y_train)
    y_pred_final = best_model.predict(X_test_final)
    
    # Final metrics
    accuracy = accuracy_score(y_test, y_pred_final)
    precision = precision_score(y_test, y_pred_final)
    recall = recall_score(y_test, y_pred_final)
    f1 = f1_score(y_test, y_pred_final)
    
    print("\n=== Final Model Performance ===")
    print(f"Model: {best_combo}")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    
    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred_final, target_names=['Real', 'Fake']))
    
    # Save model performance
    model_name = f"Advanced_{best_combo}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    ModelPerformance.objects.create(
        model_name=model_name,
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1_score=f1,
        training_samples=len(X_train),
        test_samples=len(X_test)
    )
    
    # Save models
    print("Saving trained model and vectorizer...")
    model_dir = 'models'
    os.makedirs(model_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    model_filename = f"advanced_model_{timestamp}.pkl"
    vectorizer_filename = f"advanced_vectorizer_{timestamp}.pkl"
    
    model_path = os.path.join(model_dir, model_filename)
    vectorizer_path = os.path.join(model_dir, vectorizer_filename)
    
    with open(model_path, 'wb') as f:
        pickle.dump(best_model, f)
    
    with open(vectorizer_path, 'wb') as f:
        pickle.dump(best_vectorizer, f)
    
    # Update database
    ModelFile.objects.update(is_active=False)
    
    model_file = ModelFile.objects.create(
        name=f"Advanced Fake News Detector - {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        file_path=model_path,
        model_type=f'advanced_{best_combo}',
        is_active=True
    )
    
    print(f"Model saved and activated: {model_file.name}")
    
    # Test examples
    print("\n=== Testing Model ===")
    test_texts = [
        "Breaking news: Scientists have made a groundbreaking discovery",
        "Local city council approves budget for next fiscal year",
        "SHOCKING: Celebrity reveals stunning secret that will amaze you",
        "Stock market shows positive trends in technology sector"
    ]
    
    for text in test_texts:
        processed_text = preprocess_text(text)
        text_vector = best_vectorizer.transform([processed_text])
        prediction = best_model.predict(text_vector)[0]
        
        if hasattr(best_model, 'predict_proba'):
            confidence = best_model.predict_proba(text_vector)[0].max()
        else:
            confidence = 0.5  # Default for models without probability
        
        result = "FAKE" if prediction == 1 else "REAL"
        print(f"Text: {text}")
        print(f"Prediction: {result} (confidence: {confidence:.3f})")
        print()
    
    print("=== Advanced Training Complete! ===")
    print(f"Best model: {best_combo}")
    print(f"Final F1-score: {f1:.4f}")
    
    return True

if __name__ == '__main__':
    success = train_advanced_model()
    if success:
        print("\n✓ Advanced model training completed successfully!")
    else:
        print("\n✗ Advanced model training failed!")