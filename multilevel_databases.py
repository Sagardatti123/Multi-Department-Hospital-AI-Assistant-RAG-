import langchain
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv
load_dotenv()
os.environ['GROQ_API_KEY']=os.getenv('GROQ_API_KEY')

embed_obj=OllamaEmbeddings(model='nomic-embed-text-v2-moe')
groq_llm_model=ChatGroq(model='openai/gpt-oss-120b')

for i in os.listdir('./All_Data/'):
    d=TextLoader('./All_Data/'+i)
    print(f'data collected successfully from {i}:file')

    chunk_obj=RecursiveCharacterTextSplitter(chunk_size=300,chunk_overlap=100)
    all_chunks=chunk_obj.split_documents(d.load())
    print(f'no of chunks of {i} is {len(all_chunks)}')

    chroma_db=Chroma.from_documents(all_chunks,embed_obj,persist_directory='./Databases/'+i+'database')
    print(f'Data base created successfully')

print(f'All Databases are created')