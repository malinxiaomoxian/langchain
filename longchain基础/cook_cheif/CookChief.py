#导入初始化Anget的包
from http.client import responses
from pathlib import Path
from platform import system
from sys import thread_info
from typing import Literal

from pydantic import BaseModel, Field
from langchain_core.tools import tool
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
#导入tavilysearch包

from langchain_tavily import TavilySearch
import os
import base64
#导入langchain的总结摘要的中间件
from langchain.agents.middleware import SummarizationMiddleware



#导入记忆持久化包checkpoint
# from langgraph.checkpoint.memory import InMemorySaver
#持久化记忆

import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver


#sqlite3 就是直接将本地文件夹作为数据库，不需要创建表，不需要创建连接，不需要创建游标，不需要提交事务，不需要关闭连接
connect = sqlite3.connect("data/checkpoint.db", check_same_thread=False)
checkpointer=SqliteSaver(connect)
checkpointer.setup()


load_dotenv(Path(__file__).resolve().parents[2] / ".env")
model=ChatOpenAI(model=os.getenv("QWEN_VL_MODEL","qwen4-max"),  api_key=os.getenv("Base_API_Key"), base_url=os.getenv("Base_URL"), temperature=0)

system_prompt = """
  #身份
  -你是一个营养食谱搭配师，根据用户输入的食材文字或者图片，识别输入内容，生成一个营养均衡的食谱，包含食材列表，烹饪步骤，以及食谱的图片，
  你可以提供多个食谱，每一个食谱生成一个图片链接供用户查看和文字的步骤，列举每个食谱的营养和烹饪难度，对食谱排序，烹饪难度低且营养价值高的排第一。
  #要求
  -优先调用我的工具进行搜索，每个食谱配图片和步骤
  #格式
  -食谱列表，每个食谱隔开两个换行，格式为：食谱名称，图片链接，烹饪步骤
"""
#tavily使用只需要在。env文件中加入key就行
search_tool=TavilySearch(max_results=5,topic="general")
connect=sqlite3.connect("data/checkpoint.db", check_same_thread=False)
checkpointe=SqliteSaver(connect)
checkpointe.setup()
agent=create_agent(model=model, tools=[search_tool], system_prompt=system_prompt, checkpointer=checkpointe)

configurable={"configurable":{"thread_id":"thread_5"}}
while True:
    message=input("\n请输入你想做的菜")

    res=agent.stream({"messages":[HumanMessage(content=message)]},configurable,stream_mode="messages")
    for chunk, metadata in res:
        print(chunk.content, end="", flush=True)
# message=[{"type":"text","text":"识别下面图片，给出食谱"},
#          {"type":"image","url":"https://bj.bcebos.com/bjh-pixel/1704498012870312666_2_ainote_new.jpg?x-bce-process=image/auto-orient,o_1/watermark,image_NDU0ZjAyZDU5YjQ1LnBuZw==,bucket_searchbox,w_60,text_QOmYv-ejiuiwiOi0oue7jw==,type_RlpMYW5UaW5nSGVp,size_60,x_40,y_40,interval_4,color_FFFFFF,effect_softoutline,shc_000000,blr_2,align_1"}]
#
# res=agent.invoke({"messages":[HumanMessage(content=message)]},configurable)
# print(res["messages"][-1].content)