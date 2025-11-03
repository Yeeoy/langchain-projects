import os

from dotenv import load_dotenv
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain.docstore.document import Document
from langchain_openai import ChatOpenAI

load_dotenv()
# 1️⃣ 初始化 Embedding 模型
embeddings = OllamaEmbeddings(model=os.getenv("OLLAMA_QWEN3_0.6B_EMBEDDING_MODEL"))

# 2️⃣ 创建一些示例文档
docs = [
    Document(page_content="卧龙岗大学是一所位于澳大利亚的研究型大学。"),
    Document(page_content="阿里巴巴推出了通义千问系列大模型。"),
    Document(page_content="悉尼是澳大利亚最大的城市之一。")
]

# 3️⃣ 拆分并构建向量数据库
text_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
split_docs = text_splitter.split_documents(docs)

vectorstore = Chroma.from_documents(split_docs, embedding=embeddings)

# 4️⃣ 初始化 LLM（可选，使用 qwen 生成回答）
llm = ChatOpenAI(model=os.getenv("OPENAI_DEFAULT_MODEL"))

# 5️⃣ 创建检索问答链
qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever(),
    chain_type="stuff",
)

# 6️⃣ 运行查询
query = "哪所大学位于澳大利亚？"
result = qa.invoke({"query": query})

print("🔍 问题：", query)
print("💬 回答：", result["result"])
