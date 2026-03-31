from movies import movies
import openai 
import numpy as np
import math
from collections import Counter
import re

from dotenv import load_dotenv
import os

load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")

# functions for semantic
def get_embedding (text):
    response = openai.embeddings.create(
        model = "text-embedding-3-small",
        input = text
    )
    return response.data[0].embedding

def coisine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def euclidian_distance(a, b):
    return np.linalg.norm(a, b)

#final list sorted by semantic
def compute_semantic_results(query, movies):
    # get vectors for each movie 
    for movie in movies:
        movie["embedding"] = get_embedding(f"{movie['title']} {movie['description']} {movie['genre']}")

    # vector for query
    query_embedding = get_embedding(query)

    # compute distances to query
    for movie in movies:
        movie["similarity"] = coisine_similarity(query_embedding, movie["embedding"])

    # sort by this and return it 
    sorted_movies = sorted(movies, key=lambda x: x["similarity"], reverse=True)

    return sorted_movies

# functions for keyword search bm25
def tokenize(text):
    # split into lowercase words
    return re.findall(r'\w+', text.lower())

def document_frequency(documents):
    #calculates the appearance of a word in all documents
    doc_freq = {}
    for doc in documents:
        unique_words = set(doc)
        for word in unique_words:
            doc_freq[word] = doc_freq.get(word,0)+1
    return doc_freq

def inverted_df(documents, query_words, doc_freq):
    # IDF = log(N-df+0.5)/(df+0.5)
    N = len(documents)
    idf = {}
    for word in query_words:
        df = doc_freq.get(word, 0)
        idf[word] = math.log((N - df + 0.5) / (df + 0.5) + 1)

    return idf

def bm25(documents, query_words, avg_doc_length, k, b, idf):
    # calculate bm25 for each document
    results = []
    for i, doc in enumerate(documents):
        score = 0
        doc_length = len(doc)
        word_counts = Counter(doc)
        for word in query_words:
            if word in word_counts:
                # Term frequency in this document
                tf = word_counts[word]

                #bm 25 formula 
                # score += IDF * (tf * (k + 1)) / (tf + k * (1 - b + b * (doc_length / avg_doc_length)))
                numerator = tf * (k+1)
                denominator = tf + k * (1-b + b * (doc_length/avg_doc_length))  
                score += idf[word] * (numerator/denominator)    

        movie_copy = movies[i].copy()
        movie_copy['bm25_score'] = score
        results.append(movie_copy)

    results.sort(key = lambda x: x['bm25_score'], reverse=True)
    return results

# final list sorted by keywords
def compute_bm25_scores(query, movies, k=1.5, b=0.75):
    #Parameters:
    #- k: term frequency saturation parameter (default 1.5)
    #- b: length normalization parameter (default 0.75)

    query_words = tokenize(query)   

    # prepare documents (title+description)
    documents = []
    for movie in movies:
        doc_text = f"{movie['title']} {movie['description']} {movie['genre']}"
        documents.append(tokenize(doc_text))

    # Calculate average document length
    avg_doc_length = sum(len(doc) for doc in documents) / len(documents)
    
    doc_freq = document_frequency(documents)

    idf = inverted_df(documents, query_words, doc_freq)

    results = bm25(documents, query_words, avg_doc_length, k, b, idf)

    return results

# meta filter
def meta_filter(movies, preferences):
    """
    preferences = {
        "genre": ["drama", "action"],
        "min_year": 2000,
        "max_year": 2020,
        "min_rating": 8.0,
    }
    """
    if preferences == {}:
        return movies
    
    filtered = []
    
    for movie in movies:
        keep = True
        
        for key, condition in preferences.items():
            if key == "genre":
                print(f"Checking {movie['title']} ({movie['year']}) against genre {condition}")

                if not any(g in movie["genre"] for g in condition):
                    keep = False
                    break
            
            elif key == "director":  
                print("in director if")
                if movie["director"].lower() != condition.lower():
                    keep = False
                    break
            
            elif key == "min_year":
                print(f"Checking {movie['title']} ({movie['year']}) against min_year {condition}")
                if movie["year"] < condition:
                    keep = False
                    break
            
            elif key == "max_year":
                print(f"Checking {movie['title']} ({movie['year']}) against max_year {condition}")
                if movie["year"] > condition:
                    print("excluded")
                    keep = False
                    break
            
            elif key == "min_rating":
                if movie["rating"] < condition:
                    keep = False
                    break
        
        if keep:
            filtered.append(movie)
    
    return filtered

# apply meta filter and combine both lists 
def combine_lists(movies, preferences, query, k=1.5, b=0.75, beta=0.7, top_k=3):
    # compute results and apply metafilter
    results_semantic = compute_semantic_results(query, movies)
    print("scematic results")

    results_bm25 = compute_bm25_scores(query, movies, k, b)
    print("keyword results")
    #print(results_bm25)

    results_semantic = meta_filter(results_semantic, preferences)
    print("metafilter on semantic")
    #print(results_semantic)
    results_bm25 = meta_filter(results_bm25, preferences)
    print("meta filter on keyword results")
    #print(results_bm25)

    # ranking in each result list
    semantic_ranks = {movie["id"]: rank + 1 for rank, movie in enumerate(results_semantic)}
    bm25_ranks = {movie["id"]: rank + 1 for rank, movie in enumerate(results_bm25)}  
    print("ranked")  

    # Get all movie IDs that passed the filter
    filtered_movie_ids = set()
    for movie in results_semantic:
        filtered_movie_ids.add(movie["id"])
    for movie in results_bm25:
        filtered_movie_ids.add(movie["id"])

    final_results = []
    # doc scores points based on 1/ranking, balance with beta 
    for movie in movies:
        movie_id = movie["id"]
        
        # Skip if movie didn't pass the filter
        if movie_id not in filtered_movie_ids:
            continue

        sem_score = 1/ semantic_ranks.get(movie_id, 1000)
        bm25_score = 1/ bm25_ranks.get(movie_id, 1000)

        # Combine with beta weighting
        movie_copy = movie.copy()
        movie_copy["final_score"] = beta * sem_score + (1 - beta) * bm25_score
        final_results.append(movie_copy)
    
    # Sort by final score
    final_results.sort(key=lambda x: x["final_score"], reverse=True)
    top_k_movies = final_results[:top_k]
    print("top k movies")
    #print(top_k_movies)

    # return top k documents
    return top_k_movies

# prompt with this
def response(query, movies, preferences):
    top_k_movies = combine_lists(movies, preferences, query, k=1.5, b=0.75, beta=0.7, top_k=3)
    
    context = "\n".join([
        f"Movie {i+1}: {m['title']} ({m['year']}) - {', '.join(m['genre'])} - Rating: {m['rating']}\n{m['description']}" 
        for i, m in enumerate(top_k_movies)
    ])
    prompt = f"Context:\n{context}\n\nQuestion: {query}\n\n Answer:"
    print(prompt)

    response = openai.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "system", "content": "You are a movie recommendation assistant. Only recommend movies from the provided context. Never suggest movies not in the list."},
        {"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

query = "action movie with great story"
preferences = {
    "genre":["action", "drama"],
    "min_year": 2000,
    "max_year": 2010
}
print(response(query, movies, preferences))
