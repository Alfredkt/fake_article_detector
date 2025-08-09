#!/usr/bin/env python
"""
Logical Reasoning Training for Fake News Detection
Focuses specifically on logical reasoning and factual accuracy patterns
"""

import os
import django
import pickle
import re
import numpy as np
from datetime import datetime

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

class LogicalReasoningTrainer:
    """Trainer focused on logical reasoning for fake news detection"""
    
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))

    def create_logical_training_data(self):
        """Create training data focused on logical reasoning patterns"""
        
        # Clear existing training data to focus on logical reasoning
        TrainingData.objects.all().delete()
        
        # Get or create admin user
        from django.contrib.auth.models import User
        admin_user, created = User.objects.get_or_create(
            username='admin',
            defaults={'email': 'admin@example.com', 'is_staff': True, 'is_superuser': True}
        )
        
        # Logical reasoning fake news examples
        logical_fake_examples = [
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
            },
            {
                'title': 'Doctors Hate This One Weird Trick That Cures Cancer',
                'content': 'A revolutionary new treatment discovered by a secret group of doctors has been hidden from the public. This one weird trick cures all types of cancer in just 3 days. Big Pharma doesn\'t want you to know about this miracle cure that costs only $5. The treatment involves a combination of apple cider vinegar and baking soda, which doctors have been using for centuries but modern medicine has suppressed.',
                'is_fake': True
            },
            {
                'title': 'Shocking Conspiracy: NASA Admits Earth is Flat',
                'content': 'In a stunning revelation, NASA scientists have finally admitted what conspiracy theorists have been saying for years: the Earth is actually flat. According to leaked documents, all space missions have been faked using Hollywood special effects. The moon landing was filmed in a studio, and satellites are just balloons. The government has been hiding this truth for decades to maintain control over the population.',
                'is_fake': True
            },
            {
                'title': 'They Don\'t Want You to Know: 5G Causes Coronavirus',
                'content': 'New research reveals that 5G technology is directly responsible for the spread of coronavirus. The electromagnetic radiation from 5G towers weakens the immune system and creates the perfect environment for the virus to thrive. This is why areas with 5G coverage have higher infection rates. The government and telecom companies are covering this up to protect their profits.',
                'is_fake': True
            },
            {
                'title': 'Miracle Weight Loss Secret: Eat This One Food',
                'content': 'Scientists have discovered a miracle food that burns fat while you sleep. This ancient superfood, found only in a remote village, has been kept secret by the diet industry. Just eating one tablespoon of this magical substance daily can help you lose 20 pounds in a week. Doctors are shocked by the results, but weight loss companies are trying to suppress this information.',
                'is_fake': True
            },
            {
                'title': 'Mainstream Media Lies About Climate Change',
                'content': 'The mainstream media has been lying to you about climate change for decades. New evidence shows that global temperatures are actually cooling, not warming. The climate change hoax is a conspiracy by liberal scientists to destroy the economy and implement socialism. All the data has been manipulated to fit their agenda, and real scientists who disagree are being silenced.',
                'is_fake': True
            }
        ]
        
        # Logical reasoning real news examples
        logical_real_examples = [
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
            },
            {
                'title': 'Research Shows Regular Exercise Improves Mental Health',
                'content': 'A study published in the Journal of Sports Medicine found that regular exercise significantly improves mental health outcomes. The research, conducted with 2,000 participants over 5 years, showed that people who exercised at least 3 times per week had 40% lower rates of depression and anxiety. Dr. Michael Chen, lead researcher at Stanford University, stated that the findings support the importance of physical activity in mental health treatment. The study was funded by the National Institute of Mental Health.',
                'is_fake': False
            },
            {
                'title': 'CDC Releases Updated Vaccination Guidelines',
                'content': 'The Centers for Disease Control and Prevention has released updated vaccination guidelines based on the latest scientific research. The new recommendations include updated schedules for children and adults, with specific guidance for immunocompromised individuals. Dr. Rochelle Walensky, CDC Director, emphasized that these guidelines are based on peer-reviewed research and expert consensus. The guidelines were developed through consultation with over 50 medical experts and public health officials.',
                'is_fake': False
            },
            {
                'title': 'Study Finds Link Between Sleep and Memory',
                'content': 'A comprehensive study published in Nature Neuroscience has found a strong link between sleep quality and memory retention. The research, conducted at the University of California, Berkeley, with 1,500 participants, showed that people who slept 7-9 hours per night had 25% better memory performance. Dr. Jennifer Smith, lead researcher, stated that the findings support current sleep recommendations. The study was peer-reviewed and funded by the National Science Foundation.',
                'is_fake': False
            },
            {
                'title': 'EPA Announces New Environmental Protection Standards',
                'content': 'The Environmental Protection Agency has announced new standards for air and water quality based on the latest scientific research. The new regulations, developed over 3 years with input from over 200 scientists, aim to reduce pollution and protect public health. EPA Administrator Michael Regan stated that these standards are based on peer-reviewed research and will save thousands of lives annually. The standards were approved by a bipartisan committee.',
                'is_fake': False
            },
            {
                'title': 'Study Shows Benefits of Mediterranean Diet',
                'content': 'A new study published in the Journal of Nutrition has found significant health benefits from following a Mediterranean diet. The research, conducted with 3,000 participants over 8 years, showed that people who followed the diet had 35% lower risk of heart disease and 20% lower risk of diabetes. Dr. Maria Rodriguez, lead researcher at the University of Barcelona, stated that the findings support current dietary guidelines. The study was peer-reviewed and funded by the European Union.',
                'is_fake': False
            }
        ]
        
        # Add logical fake examples
        print("Adding logical reasoning fake news examples...")
        for example in logical_fake_examples:
            TrainingData.objects.create(
                title=example['title'],
                content=example['content'],
                source='Logical Training Data',
                is_fake=example['is_fake'],
                added_by=admin_user
            )
            print(f"✓ Added: {example['title']}")
        
        # Add logical real examples
        print("\nAdding logical reasoning real news examples...")
        for example in logical_real_examples:
            TrainingData.objects.create(
                title=example['title'],
                content=example['content'],
                source='Logical Training Data',
                is_fake=example['is_fake'],
                added_by=admin_user
            )
            print(f"✓ Added: {example['title']}")
        
        # Print summary
        total_fake = TrainingData.objects.filter(is_fake=True).count()
        total_real = TrainingData.objects.filter(is_fake=False).count()
        total_samples = TrainingData.objects.count()
        
        print(f"\n=== Logical Training Data Summary ===")
        print(f"Total samples: {total_samples}")
        print(f"Fake news samples: {total_fake}")
        print(f"Real news samples: {total_real}")
        print(f"Ready for logical reasoning model training!")

    def extract_logical_features(self, text):
        """Extract logical reasoning features from text"""
        text_lower = text.lower()
        features = {}
        
        # Logical fallacies
        logical_fallacies = {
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
        
        for fallacy_type, patterns in logical_fallacies.items():
            fallacy_count = sum(1 for pattern in patterns if pattern in text_lower)
            features[f'fallacy_{fallacy_type}'] = fallacy_count
        
        # Factual indicators
        factual_indicators = {
            'specific_numbers': r'\d+(?:\.\d+)?%?',
            'dates': r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2},? \d{4}\b',
            'locations': r'\b(?:in|at|near|around)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b',
            'names': r'\b[A-Z][a-z]+\s+[A-Z][a-z]+\b',
            'organizations': r'\b(?:University|Institute|Center|Foundation|Corporation|Company|Inc|LLC)\b'
        }
        
        for indicator_name, pattern in factual_indicators.items():
            matches = re.findall(pattern, text, re.IGNORECASE)
            features[f'factual_{indicator_name}'] = len(matches)
        
        # Credible patterns
        credible_patterns = [
            'peer-reviewed', 'published in', 'journal article', 'academic study',
            'university research', 'scientific evidence', 'official report',
            'government data', 'verified sources', 'fact-checked',
            'according to data', 'statistics show', 'research indicates'
        ]
        
        credible_count = sum(1 for pattern in credible_patterns if pattern in text_lower)
        features['credible_patterns'] = credible_count
        
        # Sensationalism
        sensational_words = [
            'shocking', 'amazing', 'incredible', 'unbelievable', 'stunning',
            'revolutionary', 'breakthrough', 'miracle', 'secret', 'exclusive'
        ]
        sensational_count = sum(1 for word in sensational_words if word in text_lower)
        features['sensationalism'] = sensational_count
        
        return features

    def train_logical_model(self):
        """Train a model focused on logical reasoning"""
        print("=== Logical Reasoning Fake News Detection Training ===")
        
        # Create focused training data
        self.create_logical_training_data()
        
        # Get training data
        training_data = TrainingData.objects.all()
        
        if training_data.count() < 20:
            print(f"Error: Need at least 20 training samples, found {training_data.count()}")
            return False
        
        print(f"Found {training_data.count()} training samples")
        
        # Prepare enhanced features
        print("Extracting logical reasoning features...")
        texts = []
        labels = []
        feature_vectors = []
        
        for item in training_data:
            combined_text = f"{item.title} {item.content}"
            texts.append(combined_text)
            labels.append(1 if item.is_fake else 0)
            
            # Extract logical features
            features = self.extract_logical_features(combined_text)
            feature_vectors.append(features)
        
        # Convert features to numpy array
        feature_names = list(feature_vectors[0].keys())
        X_features = np.array([[vec[feature] for feature in feature_names] for vec in feature_vectors])
        
        # TF-IDF features
        vectorizer = TfidfVectorizer(
            max_features=5000,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=1,
            max_df=0.9
        )
        X_tfidf = vectorizer.fit_transform(texts)
        
        # Combine features
        X_combined = np.hstack([X_tfidf.toarray(), X_features])
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_combined, labels, test_size=0.3, random_state=42, stratify=labels
        )
        
        # Train Random Forest with focus on logical reasoning
        print("Training logical reasoning Random Forest model...")
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=2,
            min_samples_leaf=1,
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
        
        print("\n=== Logical Model Performance ===")
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-Score:  {f1:.4f}")
        
        print("\nDetailed Classification Report:")
        print(classification_report(y_test, y_pred, target_names=['Real', 'Fake']))
        
        # Save model and components
        self._save_logical_model(model, vectorizer, feature_names, accuracy, precision, recall, f1, X_train, X_test)
        
        # Test with logical reasoning examples
        self._test_logical_reasoning(model, vectorizer, feature_names)
        
        return True

    def _save_logical_model(self, model, vectorizer, feature_names, accuracy, precision, recall, f1, X_train, X_test):
        """Save the logical reasoning model"""
        model_dir = 'models'
        os.makedirs(model_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Save model
        model_filename = f"logical_fake_news_model_{timestamp}.pkl"
        model_path = os.path.join(model_dir, model_filename)
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        
        # Save vectorizer
        vectorizer_filename = f"logical_vectorizer_{timestamp}.pkl"
        vectorizer_path = os.path.join(model_dir, vectorizer_filename)
        with open(vectorizer_path, 'wb') as f:
            pickle.dump(vectorizer, f)
        
        # Save feature names
        features_filename = f"logical_features_{timestamp}.pkl"
        features_path = os.path.join(model_dir, features_filename)
        with open(features_path, 'wb') as f:
            pickle.dump(feature_names, f)
        
        # Save to database
        ModelFile.objects.update(is_active=False)  # Deactivate previous models
        
        model_file = ModelFile.objects.create(
            name=f"Logical Reasoning Fake News Detector - {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            file_path=model_path,
            model_type='logical_random_forest',
            is_active=True
        )
        
        # Save performance metrics
        ModelPerformance.objects.create(
            model_name=f"LogicalRandomForest_{timestamp}",
            accuracy=accuracy,
            precision=precision,
            recall=recall,
            f1_score=f1,
            training_samples=len(X_train),
            test_samples=len(X_test)
        )
        
        print(f"Logical model saved to: {model_path}")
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
            features = self.extract_logical_features(text)
            feature_vector = [features.get(feature, 0) for feature in feature_names]
            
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
    """Main function to run logical reasoning training"""
    trainer = LogicalReasoningTrainer()
    success = trainer.train_logical_model()
    
    if success:
        print("\n✓ Logical reasoning model training completed successfully!")
        print("The model now focuses on logical reasoning and factual accuracy patterns.")
    else:
        print("\n✗ Logical reasoning model training failed!")

if __name__ == '__main__':
    main()
