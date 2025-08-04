# CSV Training Data Import Guide

This guide explains how to import your CSV dataset into the fake news detection model.

## Step 1: Prepare Your CSV File

Your CSV file should contain the following columns (column names can vary):

- **Title/Headline**: The article title
- **Content/Text/Body**: The article content
- **Label/Class**: Binary classification (0/1, fake/real, etc.)
- **Source** (optional): The news source

### Example CSV Structure:
```csv
title,content,label,source
"Article Title 1","Article content here...",1,"CNN"
"Article Title 2","Another article content...",0,"BBC"
```

## Step 2: Place Your CSV File

1. Create a `data/` directory in your project root (if it doesn't exist)
2. Place your CSV file in the `data/` directory
3. Update the filename in `import_csv_data.py`:

```python
csv_filename = "your_dataset.csv"  # Change this to your filename
```

## Step 3: Run the Import Script

```bash
python import_csv_data.py
```

The script will:
1. Automatically detect column names
2. Ask you to confirm column mappings
3. Ask you to specify which values represent fake/real news
4. Import the data into the database

## Step 4: Train the Model

After importing your data:

1. Start the Django server:
   ```bash
   python manage.py runserver
   ```

2. Go to the training dashboard:
   ```
   http://127.0.0.1:8000/training/
   ```

3. Click "Train Model" to train with your imported data

## Supported CSV Formats

The script supports various CSV formats:

### Format 1: Binary Labels (0/1)
```csv
title,text,label
"Title 1","Content 1",1
"Title 2","Content 2",0
```

### Format 2: Text Labels (fake/real)
```csv
headline,body,class,source
"Title 1","Content 1","fake","Source 1"
"Title 2","Content 2","real","Source 2"
```

### Format 3: Different Column Names
```csv
article_title,article_text,is_fake,news_source
"Title 1","Content 1",1,"CNN"
"Title 2","Content 2",0,"BBC"
```

## Troubleshooting

### Common Issues:

1. **File not found**: Make sure your CSV file is in the `data/` directory
2. **Column detection fails**: The script will ask you to manually specify column names
3. **Label mapping issues**: Specify which values represent fake vs real news
4. **Empty content**: Rows with empty titles or content will be skipped

### Example Usage:

```bash
# 1. Place your CSV file
cp your_dataset.csv data/

# 2. Update the filename in import_csv_data.py
# Change: csv_filename = "fake_news_dataset.csv"
# To: csv_filename = "your_dataset.csv"

# 3. Run the import
python import_csv_data.py

# 4. Start the server and train
python manage.py runserver
```

## Data Requirements

- **Minimum samples**: At least 10 samples (5 fake, 5 real)
- **Recommended**: 100+ samples for better model performance
- **Content length**: Articles should have meaningful content (not just titles)
- **Label balance**: Try to have roughly equal numbers of fake and real samples

## Next Steps

After importing your data:

1. Visit the training dashboard
2. Review your imported data
3. Train the model
4. Test the model with new articles
5. Add more training data as needed

The model will improve with more diverse and high-quality training data! 