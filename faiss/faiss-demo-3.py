import os

import faiss
from dotenv import load_dotenv
from langchain_community.docstore import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

load_dotenv()
# 1️⃣ 初始化 Embedding 模型
embeddings = OllamaEmbeddings(model=os.getenv("OLLAMA_QWEN3_0.6B_EMBEDDING_MODEL"))

# 保存向量数据库
vector_store = FAISS.load_local("./faiss_db", embeddings= embeddings, allow_dangerous_deserialization= True)

# results = vector_store.similarity_search("今天的投资新闻", k=2)
# results = vector_store.similarity_search_with_score("天气", k=2)

results = vector_store.similarity_search_with_score("天气", k=2, filter={"source": "news"})


for res, score in results:
    print(f"{res.page_content} [{res.metadata['source']}] [score: {score:3f}]")

