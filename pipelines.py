import chromadb
from llama_index.core.node_parser import SentenceSplitter, HTMLNodeParser
from llama_index.core.ingestion import IngestionPipeline
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.openai import OpenAIEmbedding, OpenAIEmbeddingModelType

def get_vector_store(db_name: str) -> ChromaVectorStore:
    db = chromadb.PersistentClient(path=f"./db/{db_name}_chroma_db")
    chroma_collection = db.get_or_create_collection(db_name)
    return ChromaVectorStore(chroma_collection=chroma_collection)

def get_string_pipeline(vector_store: ChromaVectorStore) -> IngestionPipeline:
    # create the pipeline with transformations
    pipeline = IngestionPipeline(
        transformations=[
            SentenceSplitter(
                chunk_size=1500,
                chunk_overlap=150
            ),
            OpenAIEmbedding(model=OpenAIEmbeddingModelType.TEXT_EMBED_3_SMALL),
        ],
        vector_store=vector_store
    )
    return pipeline

def get_html_pipeline(vector_store: ChromaVectorStore) -> IngestionPipeline:
    # create the pipeline with transformations
    pipeline = IngestionPipeline(
        transformations=[
            HTMLNodeParser(),
            SentenceSplitter(
                chunk_size=1500,
                chunk_overlap=150
            ),
            OpenAIEmbedding(model=OpenAIEmbeddingModelType.TEXT_EMBED_3_SMALL),
        ],
        vector_store=vector_store
    )
    return pipeline
