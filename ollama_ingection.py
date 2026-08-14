
import os


from dotenv import load_dotenv
from langchain_pinecone import PineconeVectorStore
from langchain_unstructured import UnstructuredLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_ollama import OllamaEmbeddings


load_dotenv()


if __name__ == '__main__':
    print('---Injecting ... ')
    # project directory
    project_dir = os.path.dirname(os.path.abspath(__file__))
    # text file path
    text_file_path = f'{project_dir}/data/medium-blogs-vector-db.txt'

    # document load -> text file -> ./data/medium-blogs-vector-db.txt
    loader = UnstructuredLoader(file_path=text_file_path,chunking_strategy='basic',max_charaters=1000000)
    document = loader.load()

    # splitting

    text_splitters = CharacterTextSplitter(chunk_size=1000,chunk_overlap=0)
    text_chunks = text_splitters.split_documents(document)
    print(f"created {len(text_chunks)} chunks")

    # embeddings


    ollama_embeddings = OllamaEmbeddings(model='nomic-embed-text:latest')
    print('Embedding Done!')

    # vector storeinjection.py

    PineconeVectorStore.from_documents(
        text_chunks,ollama_embeddings,index_name=os.environ['INDEX_NAME_1536']
    )

    print('Finished!!!')
