import os
import uuid

import bs4
from dotenv import load_dotenv
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.history_aware_retriever import create_history_aware_retriever
from langchain.chains.retrieval import create_retrieval_chain
from langchain_community.chat_message_histories import SQLChatMessageHistory
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableWithMessageHistory
from langchain_ollama import OllamaEmbeddings
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()
embeddings = OllamaEmbeddings(model=os.getenv("OLLAMA_QWEN3_0.6B_EMBEDDING_MODEL"))

# 构建向量数据库
vector_store = Chroma(
    collection_name="t_agent_blog",
    embedding_function=embeddings,
    persist_directory="./chroma_db",
)

def create_dense_db():
    loader = WebBaseLoader(
        web_path=("https://lilianweng.github.io/posts/2023-06-23-agent/",),
        bs_kwargs=dict(
            parse_only = bs4.SoupStrainer(
                class_=("post-content","post-title","post-header")
            )
        )
    )

    docs_list = loader.load()

    # 切割
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs_list)

    print(f"{len(docs_list)} docs -> {len(splits)} splits")

    vector_store.add_documents(documents=splits)

# create_dense_db()

### 问题上下文化 ###
# 系统提示词：用于将带有聊天历史的问题转化为独立问题
contextualize_q_system_prompt = (
    "给定聊天历史和最新的用户问题（可能引用聊天历史中的上下文），"
    "将其重新表述为一个独立的问题（不需要聊天历史也能理解）。"
    "不要回答问题，只需在需要时重新表述问题，否则保持原样。"
)

# 创建聊天提示模板
contextualize_q_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", contextualize_q_system_prompt),  # 系统角色提示
        MessagesPlaceholder("chat_history"),  # 聊天历史占位符
        ("human", "{input}"),  # 用户输入占位符
    ]
)


retriever = vector_store.as_retriever(search_kwargs={"k": 2 })

llm =ChatOpenAI(
    model= os.getenv("OPENAI_DEFAULT_MODEL")
)

history_aware_retriever = create_history_aware_retriever(
    llm, retriever, contextualize_q_prompt
)

### 回答问题 ###
# 系统提示词：定义助手的行为和回答规范
system_prompt = (
    "你是一个问答任务助手。"
    "使用以下检索到的上下文来回答问题。"
    "如果不知道答案，就说你不知道。"
    "回答最多三句话，保持简洁。"
    "\n\n"
    "{context}"  # 从向量数据库中检索出来的doc
)

# 创建问答提示模板
qa_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),  # 系统角色提示
        MessagesPlaceholder("chat_history"),  # 聊天历史占位符
        ("human", "{input}"),  # 用户输入占位符
    ]
)

question_chain = create_stuff_documents_chain(llm, qa_prompt)

rag_chain = create_retrieval_chain(history_aware_retriever, question_chain)


def get_session_history(session_id: str):
    """从关系型数据库的历史消息列表中 获取当前会话 的所有历史消息"""
    return SQLChatMessageHistory(
        session_id=session_id,
        connection_string='sqlite:///history.db',
    )

conversational_rag_chain = RunnableWithMessageHistory(
    rag_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
    output_messages_key="answer"
)

config = {"configurable": {"session_id": str(uuid.uuid4())}}

question1 = "What is Task Decomposition?"

response1 = conversational_rag_chain.invoke(
    {"input":question1}, config=config
)

print(response1["answer"])

question2 = "What are common ways of doing it?"

response2 = conversational_rag_chain.invoke(
    {"input": question2}, config=config
)

print(response2["answer"])