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


def chunk_text(text, min_chunk_length=30):

    # chunks = []
    # for chunk in text.split("/n/n"):
    #     if chunk.strip():
    #         chunks.append(chunk.strip())

    chunks = [chunk.strip() for chunk in text.split("\n\n") if chunk.strip()]
    chunks = [chunk for chunk in chunks if len(chunk) >= min_chunk_length]

    return chunks

def ingest_documents():

    document_files = glob.glob("docs/*.md")

    for filepath in document_files:

        filename = os.path.basename(filepath)
        slug = filename.replace(".md", "")

        with open(filepath, "r") as file:
            content = file.read()

        lines = content.split("\n")
        title = lines[0].replace("#", "").strip()
        body = "\n\n".join(lines[1:]).strip()

        chunks = chunk_text(body)

        for i, chunk in enumerate(chunks):
            chunk_id = f"{title}-{i}"

            collection.upsert(
                ids=[chunk_id],
                documents=[chunk],
                metadatas=[{
                    "slug": slug,
                    "title": title,
                }]
            )
    print(f"Done! {len(document_files)} ingested successfully.")

embedding_function = get_embedding_function()
chromadb_client = chromadb.PersistentClient(path="./chroma_db")
collection = chromadb_client.get_or_create_collection(name="pc_emporium", embedding_function=embedding_function)


# Testing that chunking is working
if __name__ == "__main__":

    print("Starting ingestion.")
    ingest_documents()
    total = collection.count()
    print(f"Total chunks in ChromaDB: {total}")
