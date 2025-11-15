# 🎬 Movie Recommender 

A Python-based **content-based movie recommendation system** that suggests similar movies based on **genres** and **ratings**.  
This project leverages **multi-hot genre encoding** and the **k-Nearest Neighbors (k-NN)** algorithm with **cosine similarity** for accurate, interpretable recommendations.

---

## Features

- Computes recommendations for a given movie title
- Uses **cosine similarity** on multi-hot encoded genres to find similar movies
- Ranks recommendations by **combined score** (genre similarity + normalized rating)
- Robust title matching: exact, case-insensitive, substring search, and fuzzy fallback
- Simple **interactive command-line interface**
- Fast neighbor queries using scikit-learn NearestNeighbors

---

## Usage

The program will prompt you to enter a movie title. It uses the following matching strategy:
1. **Exact match** (case-sensitive)
2. **Exact match** (case-insensitive)
3. **Substring match** (case-insensitive) — if multiple hits, you select from a list
4. **Fuzzy fallback** (difflib) — for typos or close matches

### Example Session

**Input:**
```
Enter a movie title: The Matrix Resurrections
```

**Output:**
```
Top recommendations for: The Matrix Resurrections

           Title                    Year   Rating  
        Dark Fusion                 2024     8.6             
        Plissken                    2021     8.2              
        Wingman: An X-Wing Story    2023     7.8             
        Neon Girls                  2024     7.5              
        UI                          2024     6.7          
```

---

## Customization

You can tune the recommendation behavior by modifying parameters in `main.py`:

- **`top_n`**: Number of recommendations to return (default: 5)
- **`rating_weight`**: Balance between genre similarity and rating (0.0–1.0; default: 0.5)
  - Higher values favor rating; lower values favor genre similarity
- **`n_neighbors`**: Number of neighbors to query from the model (default: 10)

---

## Limitations & Future Enhancements

### Current Limitations

- Uses only genre metadata; plot/overview text could improve recommendations
- No collaborative filtering (user ratings/preferences)
- No caching; every run re-encodes genres and builds the model

### Planned Enhancements

- Cache model state to disk for faster startup
- Add collaborative filtering or hybrid approaches
