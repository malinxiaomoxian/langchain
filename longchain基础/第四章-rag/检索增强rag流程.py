from pathlib import Path
from sys import thread_info
from typing import Literal
from urllib import response

from langchain.agents.middleware import dynamic_prompt, ModelRequest
from pydantic import BaseModel, Field
from langchain_core.tools import tool
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
import os
from langgraph.checkpoint.memory import InMemorySaver
from mineru import MinerU
import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter,MarkdownHeaderTextSplitter
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore

load_dotenv(Path(__file__).resolve().parents[2] / ".env")


model=ChatOpenAI(model=os.getenv("QWEN_VL_MODEL"),api_key=os.getenv("Base_API_Key"),base_url=os.getenv("Base_URL"))
with open("data/extracted/full.md", "r", encoding="utf-8") as f:
    text = f.read()

text_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[
        ("#", "Header 1"),
        ("##", "Header 2"),
        ("###", "Header 3"),
    ],
    strip_headers=False
)
rag_text=text_splitter.split_text(text)
for i,chunk in enumerate(rag_text,start=1):
    chunk.id=f"chunk_{i}"
    print(chunk.model_dump_json(indent=2))
embed=DashScopeEmbeddings(model="qwen3.7-text-embedding-flash")
vectorstore = InMemoryVectorStore(embed)
vectorstore.add_documents(rag_text)





# @dynamic_prompt
# def create_prompt(request:ModelRequest):
#     message=request.state["messages"][-1].text
# 
#     similar_docs = vectorstore.similarity_search(message, k=1)
# 
#     context="\n\n".join(doc.page_content for doc in similar_docs)
# 
#     return (f"回答问题先查找提供的上下文。"
#             f"context:{context}")
# 


@tool
def rag_tool(query: str,k:int) -> str:
    """
    根据问题查找相应文档，返回文档内容
    Args:
        query (str): 用户问题
        k (int): 返回文档数量
    Returns:
        str: 相关文档内容
    """
    similar_doc=vectorstore.similarity_search(query, k=k)
    context="\n\n".join(doc.page_content for doc in similar_doc)
    return context
agent = create_agent(
    model=model,
    tools=[rag_tool],
    system_prompt="你是一个智能助手，智能回答用户的问题，当用户输入的该论文问题时，从提供的上下文中查找相关答案。",
    checkpointer=InMemorySaver(),
)
while True:
    message=input("输入问题：")
    response=agent.invoke({"messages": [HumanMessage(content=message)]},{
        "configurable":{ "thread_id": "thread_1"}
    })
    for chunk in response["messages"]:
        chunk.pretty_print()



