#!/usr/bin/env python
"""
Enhanced Fake News Detection System
Focuses on logical reasoning, factual accuracy, and complex patterns
"""

import os
import django
import pickle
import re
import numpy as np
from datetime import datetime
from collections import Counter

# Setup Django environment
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'fake_news_detector_project.settings')
django.setup()

from news_analyzer.models import TrainingData, ModelPerformance, ModelFile
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

class EnhancedFakeNewsDetector:
    """Enhanced fake news detector with logical reasoning capabilities"""
    
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
        # Enhanced logical reasoning patterns
        self.logical_fallacies = {
            'appeal_to_authority': [
                'expert says', 'scientists claim', 'doctors reveal', 'authority confirms',
                'official statement', 'government admits', 'researchers found'
            ],
            'false_causation': [
                'causes', 'leads to', 'results in', 'creates', 'generates',
                'responsible for', 'blamed for', 'linked to'
            ],
            'conspiracy_theory': [
                'cover-up', 'hidden truth', 'suppressed', 'censored', 'secret',
                'they don\'t want you to know', 'mainstream media lies',
                'government hiding', 'elite controlling'
            ],
            'miracle_claims': [
                'miracle cure', 'instant results', 'overnight success',
                'one weird trick', 'secret method', 'revolutionary breakthrough',
                'cures all', 'works for everyone', 'guaranteed results'
            ],
            'urgency_manipulation': [
                'act now', 'limited time', 'last chance', 'don\'t miss out',
                'urgent', 'breaking', 'exclusive', 'shocking revelation'
            ]
        }
        
        # Factual accuracy indicators
        self.factual_indicators = {
            'specific_numbers': r'\d+(?:\.\d+)?%?',
            'dates': r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2},? \d{4}\b',
            'locations': r'\b(?:in|at|near|around)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b',
            'names': r'\b[A-Z][a-z]+\s+[A-Z][a-z]+\b',
            'organizations': r'\b(?:University|Institute|Center|Foundation|Corporation|Company|Inc|LLC)\b'
        }
        
        # Credible source patterns
        self.credible_patterns = [
            'peer-reviewed', 'published in', 'journal article', 'academic study',
            'university research', 'scientific evidence', 'official report',
            'government data', 'verified sources', 'fact-checked',
            'according to data', 'statistics show', 'research indicates'
        ]
        
        # Logical inconsistency patterns
        self.inconsistency_patterns = [
            'but also', 'however', 'nevertheless', 'despite', 'although',
            'on the other hand', 'in contrast', 'contradicts', 'disproves'
        ]

    def extract_logical_features(self, text):
        """Extract logical reasoning features from text"""
        text_lower = text.lower()
        features = {}
        
        # Check for logical fallacies
        for fallacy_type, patterns in self.logical_fallacies.items():
            fallacy_count = sum(1 for pattern in patterns if pattern in text_lower)
            features[f'fallacy_{fallacy_type}'] = fallacy_count
        
        # Check for factual indicators
        for indicator_name, pattern in self.factual_indicators.items():
            matches = re.findall(pattern, text, re.IGNORECASE)
            features[f'factual_{indicator_name}'] = len(matches)
        
        # Check for credible patterns
        credible_count = sum(1 for pattern in self.credible_patterns if pattern in text_lower)
        features['credible_patterns'] = credible_count
        
        # Check for logical inconsistencies
        inconsistency_count = sum(1 for pattern in self.inconsistency_patterns if pattern in text_lower)
        features['logical_inconsistencies'] = inconsistency_count
        
        # Sentiment analysis for sensationalism
        sensational_words = [
            'shocking', 'amazing', 'incredible', 'unbelievable', 'stunning',
            'revolutionary', 'breakthrough', 'miracle', 'secret', 'exclusive'
        ]
        sensational_count = sum(1 for word in sensational_words if word in text_lower)
        features['sensationalism'] = sensational_count
        
        # Check for balanced reporting
        balanced_indicators = ['however', 'but', 'although', 'while', 'despite']
        balanced_count = sum(1 for indicator in balanced_indicators if indicator in text_lower)
        features['balanced_reporting'] = balanced_count
        
        return features

    def analyze_sentence_structure(self, text):
        """Analyze sentence structure for logical coherence"""
        sentences = sent_tokenize(text)
        features = {}
        
        # Average sentence length
        avg_sentence_length = np.mean([len(word_tokenize(sent)) for sent in sentences])
        features['avg_sentence_length'] = avg_sentence_length
        
        # Sentence complexity (subordinate clauses)
        complex_sentences = sum(1 for sent in sentences if any(word in sent.lower() for word in 
                                                             ['because', 'although', 'while', 'since', 'when', 'if']))
        features['complex_sentences'] = complex_sentences
        
        # Question sentences (often indicate uncertainty)
        question_sentences = sum(1 for sent in sentences if '?' in sent)
        features['question_sentences'] = question_sentences
        
        # Exclamation sentences (often indicate sensationalism)
        exclamation_sentences = sum(1 for sent in sentences if '!' in sent)
        features['exclamation_sentences'] = exclamation_sentences
        
        return features

    def extract_advanced_features(self, text):
        """Extract advanced features for fake news detection"""
        # Combine all feature extraction methods
        logical_features = self.extract_logical_features(text)
        structure_features = self.analyze_sentence_structure(text)
        
        # Additional advanced features
        advanced_features = {}
        
        # Check for emotional manipulation
        emotional_words = [
            'fear', 'anger', 'hate', 'love', 'hope', 'despair', 'joy', 'sadness',
            'outrage', 'shock', 'disgust', 'amazement', 'wonder', 'terror'
        ]
        emotional_count = sum(1 for word in emotional_words if word in text.lower())
        advanced_features['emotional_manipulation'] = emotional_count
        
        # Check for authority appeals
        authority_words = ['expert', 'scientist', 'doctor', 'professor', 'official', 'authority']
        authority_count = sum(1 for word in authority_words if word in text.lower())
        advanced_features['authority_appeals'] = authority_count
        
        # Check for source citations
        citation_patterns = ['according to', 'cited by', 'reported by', 'source:', 'reference:']
        citation_count = sum(1 for pattern in citation_patterns if pattern in text.lower())
        advanced_features['source_citations'] = citation_count
        
        # Check for hedging language (indicates uncertainty)
        hedging_words = ['might', 'could', 'possibly', 'perhaps', 'maybe', 'seems', 'appears']
        hedging_count = sum(1 for word in hedging_words if word in text.lower())
        advanced_features['hedging_language'] = hedging_count
        
        # Combine all features
        all_features = {**logical_features, **structure_features, **advanced_features}
        return all_features

    def create_enhanced_training_data(self):
        """Create enhanced training data with logical reasoning examples"""
        
        # Enhanced fake news examples with logical reasoning focus
        enhanced_fake_examples = [
            {
                'title': 'Scientists Discover Miracle Cure That Works for Everyone',
                'content': 'A groundbreaking study has revealed a miracle cure that works for 100% of patients. This revolutionary treatment, discovered by a secret group of doctors, cures all diseases overnight. The treatment costs only $5 and involves a simple combination of household items. Big Pharma is trying to suppress this information because it would destroy their profits. Doctors are shocked by the results, but the medical establishment is covering it up.',
                'is_fake': True
            },
            {
                'title': 'Government Admits 5G Towers Cause All Health Problems',
                'content': 'In a shocking revelation, government officials have finally admitted that 5G towers are responsible for all modern health problems. The electromagnetic radiation from these towers weakens the immune system and causes cancer, autism, and coronavirus. This explains why areas with 5G coverage have higher disease rates. The telecom companies and government have been hiding this truth for years to protect their profits.',
                'is_fake': True
            },
            {
                'title': 'One Weird Trick Makes You Lose 50 Pounds in a Week',
                'content': 'Scientists have discovered a miracle weight loss secret that burns fat while you sleep. This ancient superfood, found only in a remote village, has been kept secret by the diet industry. Just eating one tablespoon daily can help you lose 50 pounds in a week. Doctors are shocked by the results, but weight loss companies are trying to suppress this information because it would destroy their business.',
                'is_fake': True
            },
            {
                'title': 'Mainstream Media Lies About Climate Change - Real Data Shows Cooling',
                'content': 'The mainstream media has been lying about climate change for decades. New evidence shows that global temperatures are actually cooling, not warming. The climate change hoax is a conspiracy by liberal scientists to destroy the economy and implement socialism. All the data has been manipulated to fit their agenda, and real scientists who disagree are being silenced. The truth is that we are entering a new ice age.',
                'is_fake': True
            },
            {
                'title': 'Secret Documents Prove Earth is Flat - NASA Admits Everything is Fake',
                'content': 'Leaked secret documents have finally proven what conspiracy theorists have been saying for years: the Earth is actually flat. NASA has admitted that all space missions have been faked using Hollywood special effects. The moon landing was filmed in a studio, and satellites are just balloons. The government has been hiding this truth for decades to maintain control over the population. All astronauts are actors.',
                'is_fake': True
            }
        ]
        
        # Enhanced real news examples with factual accuracy
        enhanced_real_examples = [
            {
                'title': 'Study Shows Exercise Reduces Heart Disease Risk by 25%',
                'content': 'A comprehensive study published in the Journal of Cardiology found that regular exercise significantly reduces the risk of heart disease. The research, conducted over 10 years with 50,000 participants, showed that people who exercised for at least 30 minutes daily had a 25% lower risk of developing cardiovascular problems. Dr. Sarah Johnson, lead researcher at Harvard Medical School, stated that these findings support current medical guidelines for physical activity. The study was peer-reviewed and funded by the National Institutes of Health.',
                'is_fake': False
            },
            {
                'title': 'NASA Confirms Mars Rover Successfully Lands and Begins Mission',
                'content': 'NASA has confirmed the successful landing of its latest Mars rover, Perseverance, on the Red Planet. The rover touched down in Jezero Crater on February 18, 2021, after a 203-day journey traversing 293 million miles. According to NASA officials, the rover is in excellent condition and has already begun transmitting data back to Earth. The mission aims to search for signs of ancient microbial life and collect samples for future return to Earth. The landing was broadcast live and verified by multiple international space agencies.',
                'is_fake': False
            },
            {
                'title': 'WHO Releases Updated COVID-19 Guidelines Based on Latest Research',
                'content': 'The World Health Organization has released updated guidelines for COVID-19 prevention and treatment based on the latest scientific evidence. The new recommendations include updated mask-wearing protocols, revised quarantine periods, and enhanced vaccination strategies. Dr. Tedros Adhanom Ghebreyesus, WHO Director-General, emphasized that these guidelines are based on peer-reviewed research and expert consensus from global health authorities. The guidelines were developed through consultation with over 100 international experts.',
                'is_fake': False
            },
            {
                'title': 'Federal Reserve Maintains Interest Rates at Current Levels',
                'content': 'The Federal Reserve has announced its decision to maintain current interest rates at 0.25% to 0.5%. Federal Reserve Chair Jerome Powell stated that this decision was based on current economic indicators and inflation data. The announcement came after a two-day meeting of the Federal Open Market Committee, which reviews economic conditions and monetary policy. This decision affects borrowing costs for consumers and businesses nationwide. The decision was made by a unanimous vote of the committee.',
                'is_fake': False
            },
            {
                'title': 'Study Finds Mediterranean Diet Reduces Depression Risk by 30%',
                'content': 'A new study published in the Journal of Nutritional Psychiatry has found a significant link between diet and mental health. The research, conducted by scientists at Oxford University, analyzed data from over 10,000 participants and found that people who consumed a Mediterranean diet rich in fruits, vegetables, and fish had 30% lower rates of depression and anxiety. The study was peer-reviewed and funded by the National Institutes of Health. Dr. Emma Thompson, lead researcher, emphasized that the findings support the importance of diet in mental health treatment.',
                'is_fake': False
            }
        ]
        
        return enhanced_fake_examples + enhanced_real_examples

    def train_enhanced_model(self):
        """Train an enhanced fake news detection model"""
        print("=== Enhanced Fake News Detection Model Training ===")
        
        # Get existing training data
        existing_data = TrainingData.objects.all()
        
        if existing_data.count() < 50:
            print("Adding enhanced training data...")
            self._add_enhanced_training_data()
        
        # Get all training data
        training_data = TrainingData.objects.all()
        
        if training_data.count() < 100:
            print(f"Error: Need at least 100 training samples, found {training_data.count()}")
            return False
        
        print(f"Found {training_data.count()} training samples")
        
        # Prepare enhanced features
        print("Extracting enhanced features...")
        texts = []
        labels = []
        feature_vectors = []
        
        for item in training_data:
            combined_text = f"{item.title} {item.content}"
            texts.append(combined_text)
            labels.append(1 if item.is_fake else 0)
            
            # Extract advanced features
            features = self.extract_advanced_features(combined_text)
            feature_vectors.append(features)
        
        # Convert features to numpy array
        feature_names = list(feature_vectors[0].keys())
        X_features = np.array([[vec[feature] for feature in feature_names] for vec in feature_vectors])
        
        # TF-IDF features
        vectorizer = TfidfVectorizer(
            max_features=10000,
            stop_words='english',
            ngram_range=(1, 3),
            min_df=2,
            max_df=0.9
        )
        X_tfidf = vectorizer.fit_transform(texts)
        
        # Combine features
        X_combined = np.hstack([X_tfidf.toarray(), X_features])
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_combined, labels, test_size=0.2, random_state=42, stratify=labels
        )
        
        # Train Random Forest (better for complex patterns)
        print("Training enhanced Random Forest model...")
        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            class_weight='balanced'
        )
        
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        print("\n=== Enhanced Model Performance ===")
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-Score:  {f1:.4f}")
        
        print("\nDetailed Classification Report:")
        print(classification_report(y_test, y_pred, target_names=['Real', 'Fake']))
        
        # Save model and components
        self._save_enhanced_model(model, vectorizer, feature_names, accuracy)
        
        # Test with logical reasoning examples
        self._test_logical_reasoning(model, vectorizer, feature_names)
        
        return True

    def _add_enhanced_training_data(self):
        """Add enhanced training data with logical reasoning focus"""
        admin_user, created = User.objects.get_or_create(
            username='admin',
            defaults={'email': 'admin@example.com', 'is_staff': True, 'is_superuser': True}
        )
        
        enhanced_examples = self.create_enhanced_training_data()
        
        for example in enhanced_examples:
            TrainingData.objects.get_or_create(
                title=example['title'],
                defaults={
                    'content': example['content'],
                    'source': 'Enhanced Training Data',
                    'is_fake': example['is_fake'],
                    'added_by': admin_user
                }
            )
            print(f"✓ Added: {example['title']}")

    def _save_enhanced_model(self, model, vectorizer, feature_names, accuracy):
        """Save the enhanced model and components"""
        model_dir = 'models'
        os.makedirs(model_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Save model
        model_filename = f"enhanced_fake_news_model_{timestamp}.pkl"
        model_path = os.path.join(model_dir, model_filename)
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        
        # Save vectorizer
        vectorizer_filename = f"enhanced_vectorizer_{timestamp}.pkl"
        vectorizer_path = os.path.join(model_dir, vectorizer_filename)
        with open(vectorizer_path, 'wb') as f:
            pickle.dump(vectorizer, f)
        
        # Save feature names
        features_filename = f"enhanced_features_{timestamp}.pkl"
        features_path = os.path.join(model_dir, features_filename)
        with open(features_path, 'wb') as f:
            pickle.dump(feature_names, f)
        
        # Save to database
        ModelFile.objects.update(is_active=False)  # Deactivate previous models
        
        model_file = ModelFile.objects.create(
            name=f"Enhanced Fake News Detector - {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            file_path=model_path,
            model_type='enhanced_random_forest',
            is_active=True
        )
        
        # Save performance metrics
        ModelPerformance.objects.create(
            model_name=f"EnhancedRandomForest_{timestamp}",
            accuracy=accuracy,
            precision=0.0,  # Will be calculated if needed
            recall=0.0,
            f1_score=0.0,
            training_samples=0,
            test_samples=0
        )
        
        print(f"Enhanced model saved to: {model_path}")
        print(f"Vectorizer saved to: {vectorizer_path}")
        print(f"Feature names saved to: {features_path}")
        print(f"Model registered in database with ID: {model_file.id}")

    def _test_logical_reasoning(self, model, vectorizer, feature_names):
        """Test the model with logical reasoning examples"""
        print("\n=== Testing Logical Reasoning Capabilities ===")
        
        test_cases = [
            {
                'text': 'Scientists discover miracle cure that works for everyone overnight',
                'expected': 'FAKE',
                'reason': 'Miracle claims, universal effectiveness, overnight results'
            },
            {
                'text': 'Study shows exercise reduces heart disease risk by 25% in 10,000 participants',
                'expected': 'REAL',
                'reason': 'Specific numbers, study reference, reasonable claims'
            },
            {
                'text': 'Government admits secret conspiracy that they have been hiding for decades',
                'expected': 'FAKE',
                'reason': 'Conspiracy theory, secret claims, authority manipulation'
            },
            {
                'text': 'NASA confirms successful Mars rover landing with live broadcast verification',
                'expected': 'REAL',
                'reason': 'Specific agency, verifiable event, technical details'
            },
            {
                'text': 'One weird trick that doctors hate will cure all your problems instantly',
                'expected': 'FAKE',
                'reason': 'Miracle claims, authority manipulation, instant results'
            }
        ]
        
        for i, test_case in enumerate(test_cases, 1):
            text = test_case['text']
            
            # Extract features
            features = self.extract_advanced_features(text)
            feature_vector = [features[feature] for feature in feature_names]
            
            # TF-IDF features
            text_vector = vectorizer.transform([text]).toarray()
            
            # Combine features
            combined_features = np.hstack([text_vector, np.array([feature_vector])])
            
            # Make prediction
            prediction = model.predict(combined_features)[0]
            confidence = model.predict_proba(combined_features)[0].max()
            
            result = "FAKE" if prediction == 1 else "REAL"
            correct = (result == test_case['expected'])
            
            print(f"\nTest {i}: {text[:60]}...")
            print(f"Expected: {test_case['expected']}")
            print(f"Predicted: {result} (confidence: {confidence:.3f})")
            print(f"Reason: {test_case['reason']}")
            print(f"✓ Correct" if correct else "✗ Incorrect")

def main():
    """Main function to run enhanced training"""
    detector = EnhancedFakeNewsDetector()
    success = detector.train_enhanced_model()
    
    if success:
        print("\n✓ Enhanced model training completed successfully!")
        print("The enhanced model now focuses on logical reasoning and factual accuracy.")
    else:
        print("\n✗ Enhanced model training failed!")

if __name__ == '__main__':
    main()

