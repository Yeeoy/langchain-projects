import ast
import os

from dotenv import load_dotenv
import pandas as pd
from langchain_ollama import OllamaEmbeddings
import numpy as np
load_dotenv()


def text_2_embedding(text):
    resp = OllamaEmbeddings(model=os.getenv("OLLAMA_QWEN3_0.6B_EMBEDDING_MODEL")).embed_documents([ text])
    return resp[0]


def embedding_2_file(source_file, output_file):
    df = pd.read_csv(source_file, index_col=0)
    df = df[["Time", "ProductId", "UserId", "Score", "Summary", "Text"]]

    print(df.head(2))

    # 清洗数据 合并数据
    df['text_content'] = 'Summary: ' + df['Summary'] + ' Text: ' + df['Text']

    print(df.head(2))

    # 向量化, 存到一个新的文件
    df['embedding'] = df.text_content.apply(lambda x: text_2_embedding(x))

    # 保存
    df.to_csv(output_file)

def cosine_distance(a,b):
    return np.dot(a,b) / (np.linalg.norm(a) * np.linalg.norm(b))

def search_text(input, embedding_file, top_n = 3):
    df_data = pd.read_csv(embedding_file, index_col=0)
    # 把字符串变成向量, 保存到新字段
    df_data["embedding_vector"] = df_data["embedding"].apply(ast.literal_eval)

    input_vector = text_2_embedding(input)
    df_data['similarity'] = df_data.embedding_vector.apply(lambda x: cosine_distance(x, input_vector))

    res = (
        df_data.sort_values("similarity", ascending=False)
        .head(top_n)
        .text_content.str.replace("Summary: ", "")
        .str.replace("Text: ", "")
    )

    for r in res:
        print(r)
        print("-"*30)


# embedding_2_file("./datas/fine_food_reviews_1k.csv", "./datas/output_fine_food_review_1k.csv")
if __name__ == "__main__":
    search_text("good an all-in-one Chai Tea", "./datas/output_fine_food_review_1k.csv")