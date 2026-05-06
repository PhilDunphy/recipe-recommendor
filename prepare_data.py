import pandas as pd
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import nltk
import re
import os

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('wordnet')

def clean_ingredients(ingredients_str):
    lemmatizer = WordNetLemmatizer()
    cleaned = []

    if pd.isna(ingredients_str):
        return []

    # Ingredients are comma separated
    ingredients = [i.strip() for i in ingredients_str.split(',')]

    for ingredient in ingredients:
        # Remove measurements like "1 teaspoon", "2 cups" etc
        ingredient = re.sub(r'[\d¼½¾⅓⅔⅛⅜⅝⅞\/\-]+[^a-zA-Z]*', '', ingredient)
        ingredient = re.sub(r'\b(teaspoon|tablespoon|cup|cups|grams|gram|kg|ml|sprig|bunch)\b', '', ingredient)
        tokens = word_tokenize(ingredient.lower())
        lemmatized = [lemmatizer.lemmatize(token) for token in tokens]
        filtered = [word for word in lemmatized if len(word) > 2 and word not in ['and', 'or', 'of', 'to', 'as', 'per', 'taste']]
        if filtered:
            cleaned.append(' '.join(filtered))

    return cleaned

def prepare_dataset():
    data_path = os.path.join('data', 'IndianFoodDatasetCSV.csv')
    print(f"Loading data from {os.path.abspath(data_path)}")

    df = pd.read_csv(data_path)
    print(f"Total recipes loaded: {len(df)}")

    # Use translated (English) columns only
    df = df[[
        'TranslatedRecipeName',
        'TranslatedIngredients',
        'TranslatedInstructions',
        'CookTimeInMins'
    ]].copy()

    df = df.rename(columns={
        'TranslatedRecipeName': 'name',
        'TranslatedIngredients': 'ingredients',
        'TranslatedInstructions': 'steps',
        'CookTimeInMins': 'minutes'
    })

    # Drop rows with missing values
    df = df.dropna(subset=['name', 'ingredients', 'steps'])

    # Clean ingredients
    print("Cleaning ingredients...")
    df['cleaned_ingredients'] = df['ingredients'].apply(clean_ingredients)

    # Remove recipes where cleaning resulted in empty ingredients
    df = df[df['cleaned_ingredients'].apply(len) > 0]

    # Save
    output_path = os.path.join('data', 'processed_recipes.csv')
    df[['name', 'minutes', 'cleaned_ingredients', 'steps']].to_csv(output_path, index=False)
    print(f"Done! Saved {len(df)} recipes to {output_path}")

if __name__ == "__main__":
    prepare_dataset()