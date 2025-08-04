#!/usr/bin/env python
"""
Script to add initial training data for the fake news detection model.
This script adds examples of both fake and real news articles.
"""

import os
import django

# Setup Django environment
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'fake_news_detector_project.settings')
django.setup()

from news_analyzer.models import TrainingData
from django.contrib.auth.models import User

def add_training_data():
    """Add initial training data for the fake news detection model"""
    
    # Get or create admin user
    admin_user, created = User.objects.get_or_create(
        username='admin',
        defaults={'email': 'admin@example.com', 'is_staff': True, 'is_superuser': True}
    )
    
    # Fake News Examples
    fake_news_examples = [
        {
            'title': 'Doctors Hate This One Weird Trick That Cures Cancer',
            'content': 'A revolutionary new treatment discovered by a secret group of doctors has been hidden from the public. This one weird trick cures all types of cancer in just 3 days. Big Pharma doesn\'t want you to know about this miracle cure that costs only $5. The treatment involves a combination of apple cider vinegar and baking soda, which doctors have been using for centuries but modern medicine has suppressed.',
            'source': 'Natural Health Daily',
            'is_fake': True
        },
        {
            'title': 'Shocking Conspiracy: NASA Admits Earth is Flat',
            'content': 'In a stunning revelation, NASA scientists have finally admitted what conspiracy theorists have been saying for years: the Earth is actually flat. According to leaked documents, all space missions have been faked using Hollywood special effects. The moon landing was filmed in a studio, and satellites are just balloons. The government has been hiding this truth for decades to maintain control over the population.',
            'source': 'Truth Seekers Network',
            'is_fake': True
        },
        {
            'title': 'They Don\'t Want You to Know: 5G Causes Coronavirus',
            'content': 'New research reveals that 5G technology is directly responsible for the spread of coronavirus. The electromagnetic radiation from 5G towers weakens the immune system and creates the perfect environment for the virus to thrive. This is why areas with 5G coverage have higher infection rates. The government and telecom companies are covering this up to protect their profits.',
            'source': 'Health Freedom News',
            'is_fake': True
        },
        {
            'title': 'Miracle Weight Loss Secret: Eat This One Food',
            'content': 'Scientists have discovered a miracle food that burns fat while you sleep. This ancient superfood, found only in a remote village, has been kept secret by the diet industry. Just eating one tablespoon of this magical substance daily can help you lose 20 pounds in a week. Doctors are shocked by the results, but weight loss companies are trying to suppress this information.',
            'source': 'Natural Remedies Today',
            'is_fake': True
        },
        {
            'title': 'Mainstream Media Lies About Climate Change',
            'content': 'The mainstream media has been lying to you about climate change for decades. New evidence shows that global temperatures are actually cooling, not warming. The climate change hoax is a conspiracy by liberal scientists to destroy the economy and implement socialism. All the data has been manipulated to fit their agenda, and real scientists who disagree are being silenced.',
            'source': 'Real Science Daily',
            'is_fake': True
        }
    ]
    
    # Real News Examples
    real_news_examples = [
        {
            'title': 'Study Shows Exercise Reduces Risk of Heart Disease',
            'content': 'A comprehensive study published in the Journal of Cardiology found that regular exercise significantly reduces the risk of heart disease. The research, conducted over 10 years with 50,000 participants, showed that people who exercised for at least 30 minutes daily had a 25% lower risk of developing cardiovascular problems. Dr. Sarah Johnson, lead researcher at Harvard Medical School, stated that these findings support current medical guidelines for physical activity.',
            'source': 'Medical Research Today',
            'is_fake': False
        },
        {
            'title': 'NASA Confirms Successful Mars Rover Landing',
            'content': 'NASA has confirmed the successful landing of its latest Mars rover, Perseverance, on the Red Planet. The rover touched down in Jezero Crater on February 18, 2021, after a 203-day journey traversing 293 million miles. According to NASA officials, the rover is in excellent condition and has already begun transmitting data back to Earth. The mission aims to search for signs of ancient microbial life and collect samples for future return to Earth.',
            'source': 'NASA',
            'is_fake': False
        },
        {
            'title': 'WHO Releases Updated COVID-19 Guidelines',
            'content': 'The World Health Organization has released updated guidelines for COVID-19 prevention and treatment based on the latest scientific evidence. The new recommendations include updated mask-wearing protocols, revised quarantine periods, and enhanced vaccination strategies. Dr. Tedros Adhanom Ghebreyesus, WHO Director-General, emphasized that these guidelines are based on peer-reviewed research and expert consensus from global health authorities.',
            'source': 'World Health Organization',
            'is_fake': False
        },
        {
            'title': 'Study Finds Link Between Diet and Mental Health',
            'content': 'A new study published in the Journal of Nutritional Psychiatry has found a significant link between diet and mental health. The research, conducted by scientists at Oxford University, analyzed data from over 10,000 participants and found that people who consumed a Mediterranean diet rich in fruits, vegetables, and fish had lower rates of depression and anxiety. The study was peer-reviewed and funded by the National Institutes of Health.',
            'source': 'Oxford University',
            'is_fake': False
        },
        {
            'title': 'Federal Reserve Announces Interest Rate Decision',
            'content': 'The Federal Reserve has announced its decision to maintain current interest rates at 0.25% to 0.5%. Federal Reserve Chair Jerome Powell stated that this decision was based on current economic indicators and inflation data. The announcement came after a two-day meeting of the Federal Open Market Committee, which reviews economic conditions and monetary policy. This decision affects borrowing costs for consumers and businesses nationwide.',
            'source': 'Federal Reserve',
            'is_fake': False
        }
    ]
    
    # Add fake news examples
    print("Adding fake news training examples...")
    for example in fake_news_examples:
        TrainingData.objects.get_or_create(
            title=example['title'],
            defaults={
                'content': example['content'],
                'source': example['source'],
                'is_fake': example['is_fake'],
                'added_by': admin_user
            }
        )
        print(f"✓ Added: {example['title']}")
    
    # Add real news examples
    print("\nAdding real news training examples...")
    for example in real_news_examples:
        TrainingData.objects.get_or_create(
            title=example['title'],
            defaults={
                'content': example['content'],
                'source': example['source'],
                'is_fake': example['is_fake'],
                'added_by': admin_user
            }
        )
        print(f"✓ Added: {example['title']}")
    
    # Print summary
    total_fake = TrainingData.objects.filter(is_fake=True).count()
    total_real = TrainingData.objects.filter(is_fake=False).count()
    total_samples = TrainingData.objects.count()
    
    print(f"\n=== Training Data Summary ===")
    print(f"Total samples: {total_samples}")
    print(f"Fake news samples: {total_fake}")
    print(f"Real news samples: {total_real}")
    print(f"Ready for model training!")

if __name__ == '__main__':
    add_training_data() 