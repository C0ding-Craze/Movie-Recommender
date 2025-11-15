import pandas as pd
import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.neighbors import NearestNeighbors
import difflib 
import sys

def load_and_clean_data(csv_path):
    try:
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False, encoding='utf-8')
    except FileNotFoundError:
        print(f"\n\033[91m[ERROR]:\033[0m File not found: {csv_path}")
        sys.exit()
    except Exception as e:
        print(f"\n\033[91m[ERROR]:\033[0m {e}")
        sys.exit()

    if 'Genre' not in df.columns:
        df['Genre'] = ''
    df['Genre'] = df['Genre'].fillna('').replace(r'\\N', '', regex=True)

    def _parse_genres(g):
        if not isinstance(g, str) or g.strip() == '':
            return []
        return [x.strip() for x in g.split(',') if x.strip()]
    df['Genre_List'] = df['Genre'].apply(_parse_genres)

    if 'Rating' not in df.columns:
        df['Rating'] = None
    df['Rating'] = pd.to_numeric(df['Rating'].replace(r'\\N', '', regex=True), errors='coerce')

    if 'Title' not in df.columns:
        df['Title'] = ''
    df['Title'] = df['Title'].fillna('').astype(str)

    return df

def encode_genres(df):
    mlb = MultiLabelBinarizer()
    genre_features = mlb.fit_transform(df['Genre_List'])
    genre_features = np.asarray(genre_features)
    genre_df = pd.DataFrame(genre_features, columns=mlb.classes_, index=df.index)
    return genre_df, mlb

def train_model(genre_features):
    nn = NearestNeighbors(metric='cosine', algorithm='brute')
    nn.fit(genre_features)
    return nn

def recommend_movies(title, df, genre_features, nn, top_n, rating_weight):
    titles = df['Title'].astype(str).tolist()
    lowered_titles = [t.lower() for t in titles]
    query = str(title).strip()
    if query == "":
        print("\n\033[91m[ERROR]:\033[0m Add a valid title Please!.")
        return pd.DataFrame()
    
    if query in titles:
        idx = titles.index(query)
    else:
        lowered_query = query.lower()
        if lowered_query in lowered_titles:
            idx = lowered_titles.index(lowered_query)
        else:
            substring_match_indxes = [indx for indx, title in enumerate(lowered_titles) if lowered_query in title]
            if len(substring_match_indxes) == 1:
                idx = substring_match_indxes[0]
            elif len(substring_match_indxes) > 1:
                print(f"\nMultiple titles contain '{query}':\n") 
                for i, match_index in enumerate(substring_match_indxes[:20], start=1):
                    print(f" {i}. {titles[match_index]}")
                choice = input("\nEnter number of the intended title (or press Enter to cancel): ").strip()
                try:
                    if choice == '':
                        print("\033[33mOperation cancelled\033[0m") 
                        return pd.DataFrame()
                    c = int(choice)
                    if 1 <= c <= len(substring_match_indxes[:20]):
                        idx = substring_match_indxes[c - 1]
                    else:
                        print("\033[91m[ERROR]:\033[0m Invalid selection.")
                        return pd.DataFrame()
                except ValueError:
                    print("\033[91m[ERROR]:\033[0m Invalid input.")
                    return pd.DataFrame() 
            else:
                close = difflib.get_close_matches(lowered_query, lowered_titles, n=3, cutoff=0.5)
                if not close:
                    print(f"\nNo match found of '{query}'.") 
                    return pd.DataFrame()
                
                suggested = close[0]
                idx = lowered_titles.index(suggested)

    if not df.at[idx, 'Genre_List']:
        print(f"\n'{df.at[idx, 'Title']}' has no genre data.")
        return pd.DataFrame()

    if hasattr(genre_features, 'iloc'):
        query_vec = genre_features.iloc[idx].values.reshape(1, -1)
    else:
        query_vec = np.asarray(genre_features)[idx].reshape(1, -1)

    distances, indices = nn.kneighbors(query_vec, n_neighbors=top_n + 1)
    distances, indices = distances.flatten(), indices.flatten() 
    mask = indices != idx
    indices, distances = indices[mask][:top_n], distances[mask][:top_n]
    
    recommendations = df.loc[indices, ['Title', 'Year', 'Rating', 'Genre']].copy()
    recommendations['similarity'] = 1 - distances

    ratings_all = df['Rating']
    r_min = float(ratings_all.min()) if ratings_all.notna().any() else 0.0
    r_max = float(ratings_all.max()) if ratings_all.notna().any() else 0.0
    if r_max > r_min:
        recommendations['rating_normal'] = (recommendations['Rating'].astype(float) - r_min) / (r_max - r_min)
    else:
        recommendations['rating_normal'] = 0.0

    recommendations['combined_score'] = (
        (1 - rating_weight) * recommendations['similarity'] +
        rating_weight * recommendations['rating_normal']
        )

    recommendations = recommendations.sort_values('combined_score', ascending=False)
    print(f"\nRecommendations similar to '{df.at[idx, 'Title']}':\n")
    return recommendations.reset_index(drop=True)

if __name__ == "__main__":
    df = load_and_clean_data("Data.csv") 
    genre_df, mlb = encode_genres(df)
    nn_model = train_model(genre_df.values)
    movie = input("\nEnter the title of the movie: ")
    recs = recommend_movies(movie, df, genre_df.values, nn_model, top_n=5, rating_weight=0.5)
    if not recs.empty:
        print(recs[['Title', 'Year', 'Rating']].to_string(index=False))
        print("") 