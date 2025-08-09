#!/usr/bin/env python
"""
Single test to debug enhanced analysis
"""

import os
import django

# Setup Django environment
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'fake_news_detector_project.settings')
django.setup()

from news_analyzer.enhanced_analysis import EnhancedAnalysisService

def single_test():
    """Test a single case with debug output"""
    print("=== Single Test with Debug Output ===")
    
    # Initialize the enhanced analysis service
    service = EnhancedAnalysisService()
    
    # Test case
    test_text = "Scientists discover miracle cure that works for everyone overnight"
    
    print(f"Testing text: {test_text}")
    
    # Analyze using enhanced service
    result = service.analyze_with_enhanced_model(test_text)
    
    if result:
        prediction = "FAKE" if result['is_fake'] else "REAL"
        confidence = result['confidence']
        explanation = result['explanation']
        model_type = result.get('model_type', 'unknown')
        
        print(f"\nResult:")
        print(f"Prediction: {prediction}")
        print(f"Confidence: {confidence:.3f}")
        print(f"Model Type: {model_type}")
        print(f"Explanation: {explanation}")
    else:
        print("❌ Analysis failed")

if __name__ == '__main__':
    single_test()

