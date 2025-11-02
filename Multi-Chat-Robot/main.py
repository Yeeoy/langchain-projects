# 导入操作系统相关模块，用于读取环境变量路径等
import os

# 从dotenv库导入load_dotenv，用于加载.env文件中的环境变量（如API密钥）
from dotenv import load_dotenv
# 从langchain社区模块导入SQLChatMessageHistory，用于将聊天历史存储到关系型数据库
from langchain_community.chat_message_histories import SQLChatMessageHistory
# 从langchain核心模块导入聊天历史基类（此处未直接使用，保留作为参考）
# 导入提示词模板和消息占位符，用于构建带历史消息的对话提示
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
# 导入带消息历史的可运行组件，用于实现多轮对话记忆功能
from langchain_core.runnables import RunnableWithMessageHistory, RunnablePassthrough
# 导入OpenAI的聊天模型
from langchain_openai import ChatOpenAI

# 加载.env文件中的环境变量（如OPENAI_API_KEY、模型名称等）
load_dotenv()

# 构建聊天提示词模板
prompt = ChatPromptTemplate.from_messages([
    # 系统消息：定义助手的角色和行为准则
    ("system", "你是一个乐于助人的助手. 尽可能回答所有问题, 提供的聊天历史包含与你对话的相关信息"),
    # 消息占位符：用于动态插入历史对话记录（变量名与后续参数对应）
    MessagesPlaceholder(variable_name="history"),
    # 人类消息：接收用户输入（变量名与后续输入键对应）
    ("human", "{input}")
])

# 初始化OpenAI聊天模型
llm = ChatOpenAI(
    model=os.getenv("OPENAI_DEFAULT_MODEL"),  # 从环境变量获取模型名称（如gpt-3.5-turbo）
    temperature=0  # 温度参数设为0，使输出更确定、更一致
)

# 构建基础链：将提示词模板与LLM串联（先处理提示词，再传给模型生成回复）
chain = prompt | llm


def get_session_history(session_id):
    """
    根据会话ID（session_id）从数据库中获取或创建对应的聊天历史记录

    参数:
        session_id: 会话唯一标识（用于区分不同用户/不同对话）

    返回:
        SQLChatMessageHistory实例：封装了该会话的数据库读写操作，
        内部会自动创建/连接SQLite数据库（文件路径：当前目录下的history.db）
    """
    return SQLChatMessageHistory(
        session_id=session_id,  # 关联的会话ID
        connection_string="sqlite:///history.db"  # 数据库连接字符串（SQLite数据库路径）
    )


# 剪辑和摘要上下文, 历史记录 : 保留最近2条消息 把之前的所有消息形成摘要
def summarize_messages(current_input):
    session_id = current_input['config']['configurable']['session_id']
    if not session_id:
        raise ValueError("必须通过config参数提供session_id")

    # 获取当前会话的所有聊天历史记录
    chat_history = get_session_history(session_id)
    stored_messages = chat_history.messages

    if len(stored_messages) <= 2:
        return {
            "original_messages": stored_messages,
            "summary": None,
        }
    # 剪辑消息列表
    else:
        last_two_messages = stored_messages[-2:]
        messages_to_summarize = stored_messages[:-2]

        summarization_prompt = ChatPromptTemplate.from_messages([
            ("system", "{{system_message}}"),  # 动态注入系统消息
            MessagesPlaceholder(variable_name="history"),
            ("human", "请生成包含上述对话核心内容的摘要,保留重要事实和决策")
        ])

        summarization_chain = summarization_prompt | llm
        # 生成摘要
        summary_message = summarization_chain.invoke({
            "history": messages_to_summarize
        })

        return {
            "original_messages": last_two_messages,
            "summary": summary_message,
        }


# 构建带有消息历史的链：在基础链的基础上增加对话记忆功能
chain_with_message_history = RunnableWithMessageHistory(
    runnable=chain,  # 基础链（核心处理逻辑）
    get_session_history=get_session_history,  # 用于获取会话历史的函数
    input_messages_key="input",  # 输入字典中，用户新消息对应的键（需与prompt中的{input}对应）
    history_messages_key="history"  # 输入字典中，历史消息对应的键（需与prompt中的history占位符对应）
)

# final_chain = (RunnablePassthrough.assign(messages_summarized = summarize_messages) | chain_with_message_history)
# 请将以下对话的历史记录压缩为一条保留关键信息的摘要信息

final_chain = (RunnablePassthrough.assign(messages_summarized=summarize_messages) | RunnablePassthrough.assign(
    input=lambda x: x["input"],
    chat_history=lambda x: x["messages_summarized"]["original_messages"],
    system_message=lambda
        x: f"你是一个乐于助人的助手,尽你所能回答所有问题. 摘要为：{x['messages_summarized']['summary'].content}" if x["messages_summarized"]["summary"] else "无摘要"
) | chain_with_message_history)


response = final_chain.invoke(
    {"input": "我最近和你说了啥呀", "config":{"configurable": {"session_id": "123"}}},  # 用户当前输入
    config={"configurable": {"session_id": "123"}}
)
print(response.content)  # 打印助手回复（应正确回忆起第一轮的"你好, 我叫小智"）
