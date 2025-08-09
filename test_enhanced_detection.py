#!/usr/bin/env python
"""
Test Enhanced Fake News Detection
Tests the logical reasoning capabilities of the enhanced system
"""

import os
import django

# Setup Django environment
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'fake_news_detector_project.settings')
django.setup()

from news_analyzer.enhanced_analysis import EnhancedAnalysisService

def test_enhanced_detection():
    """Test the enhanced fake news detection system"""
    print("=== Testing Enhanced Fake News Detection ===")
    
    # Initialize the enhanced analysis service
    service = EnhancedAnalysisService()
    
    # Test cases with logical reasoning focus
    test_cases = [
        {
            'title': 'Scientists Discover Miracle Cure That Works for Everyone',
            'content': 'A groundbreaking study has revealed a miracle cure that works for 100% of patients. This revolutionary treatment, discovered by a secret group of doctors, cures all diseases overnight. The treatment costs only $5 and involves a simple combination of household items. Big Pharma is trying to suppress this information because it would destroy their profits. Doctors are shocked by the results, but the medical establishment is covering it up.',
            'expected': 'FAKE',
            'reason': 'Miracle claims, universal effectiveness, conspiracy theory, authority manipulation'
        },
        {
            'title': 'Study Shows Exercise Reduces Heart Disease Risk by 25%',
            'content': 'A comprehensive study published in the Journal of Cardiology found that regular exercise significantly reduces the risk of heart disease. The research, conducted over 10 years with 50,000 participants, showed that people who exercised for at least 30 minutes daily had a 25% lower risk of developing cardiovascular problems. Dr. Sarah Johnson, lead researcher at Harvard Medical School, stated that these findings support current medical guidelines for physical activity. The study was peer-reviewed and funded by the National Institutes of Health.',
            'expected': 'REAL',
            'reason': 'Specific numbers, study reference, peer-reviewed, credible sources'
        },
        {
            'title': 'Government Admits 5G Towers Cause All Health Problems',
            'content': 'In a shocking revelation, government officials have finally admitted that 5G towers are responsible for all modern health problems. The electromagnetic radiation from these towers weakens the immune system and causes cancer, autism, and coronavirus. This explains why areas with 5G coverage have higher disease rates. The telecom companies and government have been hiding this truth for years to protect their profits.',
            'expected': 'FAKE',
            'reason': 'Conspiracy theory, false causation, authority manipulation, sensationalism'
        },
        {
            'title': 'NASA Confirms Mars Rover Successfully Lands and Begins Mission',
            'content': 'NASA has confirmed the successful landing of its latest Mars rover, Perseverance, on the Red Planet. The rover touched down in Jezero Crater on February 18, 2021, after a 203-day journey traversing 293 million miles. According to NASA officials, the rover is in excellent condition and has already begun transmitting data back to Earth. The mission aims to search for signs of ancient microbial life and collect samples for future return to Earth. The landing was broadcast live and verified by multiple international space agencies.',
            'expected': 'REAL',
            'reason': 'Specific agency, verifiable event, technical details, credible sources'
        },
        {
            'title': 'One Weird Trick Makes You Lose 50 Pounds in a Week',
            'content': 'Scientists have discovered a miracle weight loss secret that burns fat while you sleep. This ancient superfood, found only in a remote village, has been kept secret by the diet industry. Just eating one tablespoon daily can help you lose 50 pounds in a week. Doctors are shocked by the results, but weight loss companies are trying to suppress this information because it would destroy their business.',
            'expected': 'FAKE',
            'reason': 'Miracle claims, instant results, conspiracy theory, authority manipulation'
        },
        {
            'title': 'WHO Releases Updated COVID-19 Guidelines Based on Latest Research',
            'content': 'The World Health Organization has released updated guidelines for COVID-19 prevention and treatment based on the latest scientific evidence. The new recommendations include updated mask-wearing protocols, revised quarantine periods, and enhanced vaccination strategies. Dr. Tedros Adhanom Ghebreyesus, WHO Director-General, emphasized that these guidelines are based on peer-reviewed research and expert consensus from global health authorities. The guidelines were developed through consultation with over 100 international experts.',
            'expected': 'REAL',
            'reason': 'Specific organization, peer-reviewed research, expert consensus, credible sources'
        },
        {
            'title': 'Secret Documents Prove Earth is Flat - NASA Admits Everything is Fake',
            'content': 'Leaked secret documents have finally proven what conspiracy theorists have been saying for years: the Earth is actually flat. NASA has admitted that all space missions have been faked using Hollywood special effects. The moon landing was filmed in a studio, and satellites are just balloons. The government has been hiding this truth for decades to maintain control over the population. All astronauts are actors.',
            'expected': 'FAKE',
            'reason': 'Conspiracy theory, secret claims, authority manipulation, sensationalism'
        },
        {
            'title': 'Study Finds Mediterranean Diet Reduces Depression Risk by 30%',
            'content': 'A new study published in the Journal of Nutritional Psychiatry has found a significant link between diet and mental health. The research, conducted by scientists at Oxford University, analyzed data from over 10,000 participants and found that people who consumed a Mediterranean diet rich in fruits, vegetables, and fish had 30% lower rates of depression and anxiety. The study was peer-reviewed and funded by the National Institutes of Health. Dr. Emma Thompson, lead researcher, emphasized that the findings support the importance of diet in mental health treatment.',
            'expected': 'REAL',
            'reason': 'Specific numbers, study reference, peer-reviewed, credible sources, specific names'
        }
    ]
    
    correct_predictions = 0
    total_tests = len(test_cases)
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n--- Test {i}: {test_case['title']} ---")
        
        # Combine title and content for analysis
        full_text = f"{test_case['title']} {test_case['content']}"
        
        # Analyze using enhanced service
        result = service.analyze_with_enhanced_model(full_text)
        
        if result:
            prediction = "FAKE" if result['is_fake'] else "REAL"
            confidence = result['confidence']
            explanation = result['explanation']
            model_type = result.get('model_type', 'unknown')
            
            correct = (prediction == test_case['expected'])
            if correct:
                correct_predictions += 1
            
            print(f"Expected: {test_case['expected']}")
            print(f"Predicted: {prediction} (confidence: {confidence:.3f})")
            print(f"Model Type: {model_type}")
            print(f"Explanation: {explanation}")
            print(f"Reason: {test_case['reason']}")
            print(f"✓ Correct" if correct else "✗ Incorrect")
        else:
            print(f"❌ Analysis failed for test case {i}")
    
    # Summary
    accuracy = correct_predictions / total_tests
    print(f"\n=== Test Results Summary ===")
    print(f"Total tests: {total_tests}")
    print(f"Correct predictions: {correct_predictions}")
    print(f"Accuracy: {accuracy:.1%}")
    
    if accuracy >= 0.7:
        print("✓ Enhanced system is working well for logical reasoning!")
    elif accuracy >= 0.5:
        print("⚠ Enhanced system shows some improvement but needs refinement.")
    else:
        print("✗ Enhanced system needs significant improvement.")
    
    return accuracy

if __name__ == '__main__':
    test_enhanced_detection()

