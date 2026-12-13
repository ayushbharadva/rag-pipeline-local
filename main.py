import glob
import os

import chromadb
from chromadb.utils import embedding_functions

MODEL_NAME = "BAAI/bge-small-en-v1.5"


def get_embedding_function(model_name: str = MODEL_NAME) -> embedding_functions.EmbeddingFunction:
    """
    Returns an embedding function using the specified model name.
    """
    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=model_name,
        device="cpu",
        normalize_embeddings=True,
    )


embedding_function = get_embedding_function()

if __name__ == "__main__":
    vectors = embedding_function(["Hello, world!", "This is a test sentence."])
    print('Number of Vectors:', len(vectors), 'Vector dimension:', len(vectors[0]))
