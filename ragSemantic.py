import openai 
import numpy as np

from dotenv import load_dotenv
import os

load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")

houses = [
    {
        "id": 1,
        "description": "3 bedroom house in downtown with modern kitchen, 2000 sqft, $450k"
    },
    {
        "id": 2,
        "description": "2 bedroom condo near the beach with ocean view, 1200 sqft, $380k"
    },
    {
        "id": 3,
        "description": "4 bedroom suburban house with large backyard and pool, 2800 sqft, $520k"
    }
]

# creates a vector out of the text so similar meanings can be discovered 
# tokenize text, processes many layers of transformers, outputs a fixed-sized vector
def get_embedding(text):
    response = openai.embeddings.create(
        model = "text-embedding-3-small",
        input = text
    )
    return response.data[0].embedding

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# RAG function
def ask_about_houses(question):
    #embed house description and question
    for house in houses:
        house["embedding"] = get_embedding(house["description"])
    print("house embeddings done")

    question_embedding = get_embedding(question)

    # find house with the highest similarity
    for house in houses:
        house["similarity"] = cosine_similarity(question_embedding, house["embedding"])

    sorted_houses = sorted(houses, key=lambda x: x["similarity"], reverse=True)
    top_2_houses = sorted_houses[:2]
    print("houses sorted")

    context = "\n".join([f"House {h['id']}: {h['description']}" for h in top_2_houses])
    prompt = f"Context:\n{context}\n\nQuestion: {question}\n\n Answer:"
    print(prompt)

    response = openai.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

#use
print(ask_about_houses("I want a house with a pool"))