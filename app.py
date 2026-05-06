import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import ast
import re
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import nltk

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('wordnet', quiet=True)

st.markdown("""
<style>
    .stTextInput>div>div>input {
        font-size: 18px;
        padding: 12px;
    }
    .recipe-card {
        border-left: 4px solid #4CAF50;
        padding: 1rem;
        margin: 1rem 0;
        background-color: #f9f9f9;
        border-radius: 0.25rem;
        color: #1a1a1a;
    }
    .recipe-card h3 {
        color: #1a1a1a;
    }
    .also-grab { color: #FF9800; }
    .match-score { font-weight: bold; color: #4CAF50; }
    .time { color: #2196F3; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_data():
    df = pd.read_csv('data/processed_recipes.csv')
    df['cleaned_ingredients'] = df['cleaned_ingredients'].apply(ast.literal_eval)
    df['ingredients_str'] = df['cleaned_ingredients'].apply(lambda x: ' '.join(x))
    return df

@st.cache_resource
def initialize_model(df):
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(df['ingredients_str'])
    return vectorizer, tfidf_matrix

def clean_user_input(ingredients):
    lemmatizer = WordNetLemmatizer()
    cleaned = []
    for ingredient in ingredients:
        ingredient = re.sub(r'[\d¼½¾⅓⅔⅛⅜⅝⅞\/\-]+[^a-zA-Z]*', '', ingredient)
        tokens = word_tokenize(ingredient.lower())
        lemmatized = [lemmatizer.lemmatize(token) for token in tokens]
        filtered = [word for word in lemmatized if len(word) > 2 and word not in ['and', 'or', 'of']]
        cleaned.append(' '.join(filtered))
    return cleaned

def find_also_grab(recipe_ingredients, user_ingredients):
    return [ing for ing in recipe_ingredients if ing not in user_ingredients]

def main():
    st.title("🍛 AI Indian Recipe Recommender")
    st.markdown("Find Indian recipes based on ingredients you have at home!")

    df = load_data()
    vectorizer, tfidf_matrix = initialize_model(df)

    ingredients_input = st.text_input(
        "Enter ingredients you have (comma separated):",
        placeholder="e.g., onion, tomato, paneer, garam masala"
    )

    if ingredients_input:
        user_ingredients = [x.strip() for x in ingredients_input.split(',')]
        cleaned_input = clean_user_input(user_ingredients)
        processed_input = ' '.join(cleaned_input)

        input_vector = vectorizer.transform([processed_input])
        cosine_similarities = cosine_similarity(input_vector, tfidf_matrix).flatten()
        df['similarity'] = cosine_similarities

        recommendations = df.sort_values('similarity', ascending=False).head(5)

        st.subheader("Recommended Recipes")

        for idx, row in recommendations.iterrows():
            also_grab = find_also_grab(row['cleaned_ingredients'], cleaned_input)

            with st.container():
                st.markdown(f"""
                <div class="recipe-card">
                    <h3>{row['name']}</h3>
                    <p>
                        <span class="match-score">Match: {row['similarity']*100:.1f}%</span> |
                        <span class="time">⏱ Ready in: {int(row['minutes'])} minutes</span>
                    </p>
                    {f'<p class="also-grab">🛒 Also Grab: {", ".join(also_grab)}</p>' if also_grab else '<p>✅ You have all ingredients!</p>'}
                </div>
                """, unsafe_allow_html=True)

                with st.expander("View Recipe Instructions"):
                    st.markdown("**Ingredients:**")
                    st.write(", ".join(row['cleaned_ingredients']))
                    st.markdown("**Instructions:**")
                    steps = row['steps']
                    if isinstance(steps, str):
                        for i, step in enumerate(steps.split('.'), 1):
                            if step.strip():
                                st.write(f"{i}. {step.strip()}")

if __name__ == "__main__":
    main()