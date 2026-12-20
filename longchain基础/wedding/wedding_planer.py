import threading
from hmac import new
from pathlib import Path
from sys import thread_info
from typing import Literal, Callable, NotRequired
from urllib import response
from langchain_community.utilities import SQLDatabase
from key_value.shared.code_gen.run import await_awaitable
from langchain.agents.middleware import PIIMiddleware, ModelFallbackMiddleware, HumanInTheLoopMiddleware, after_model, \
    AgentMiddleware, ModelRequest, ModelResponse, ExtendedModelResponse
import asyncio

from langchain.agents.middleware.types import ResponseT
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_tavily import TavilySearch
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command, StateT
from langgraph.typing import ContextT
from pydantic import BaseModel, Field
from langchain.tools import tool, ToolRuntime
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from langchain.agents import create_agent, AgentState
from langchain_openai import ChatOpenAI, OpenAI
import os
import base64
#导入langchain的总结摘要的中间件
from langchain.agents.middleware import SummarizationMiddleware
from tenacity import retry_unless_exception_type

#hook调用工具时进行PII保护
PII_Middleware_email = PIIMiddleware("email",strategy="redact",apply_to_input=True)
PII_Middleware_phone = PIIMiddleware("phone",strategy="mask",apply_to_input=True,detector=r"(?<!\d)1[3-9]\d{9}(?!\d)")

#导入记忆持久化包checkpoint
from langgraph.checkpoint.memory import InMemorySaver
#持久化记忆

import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver
from dataclasses import dataclass
from langgraph.store.sqlite import SqliteStore
import sys
#加载环境变量
#加载根目录的.env文件
if sys.platform == "win32":
    if "ipykernel" in sys.modules:
        sys.stderr=sys.__stderr__
load_dotenv(Path(__file__).resolve().parents[2] / ".env")

#婚礼地点查询的agent
model=ChatOpenAI(model=os.getenv("QWEN_VL_MODEL","qwen4-max"),api_key=os.getenv("Base_API_Key"),base_url=os.getenv("Base_URL"))

place_serch=TavilySearch(max_results=5,topic="general")

agent_place_search=create_agent(model=model,tools=[place_serch],system_prompt="你是一个婚礼地点规划专家，帮助用户规划婚礼宴会厅的选择。"
                                                                              "- 你需要根据用户输入的婚礼举办地点和人数想要的效果，结合当地各个宴会厅每一桌价格和环境描述和用户评价，为用户推荐最合适的婚礼宴会厅。"
                                                                              "-整理好这些信息给出一个最好推荐和备选推荐，并且将各个关键信息列出")
agent_place_search.invoke({"messages":[HumanMessage(content="上海外滩")]})
#火车票查询agent

agent_train_ticket_search=None
async def creat_train_ticket_agent():
    serch_train_ticket = MultiServerMCPClient({
        "12306": {
            "transport": "sse",
            "url": "http://127.0.0.1:8080/sse",
        },
        "time": {
            "transport": "stdio",
            "command": str(Path(sys.executable).parent / "mcp-server-time.exe"),
            "args": ["--local-timezone", "Asia/Shanghai"],
            "encoding": "utf-8",
            "encoding_error_handler": "replace",
        },
    })
    tools1=await serch_train_ticket.get_tools()
    global agent_train_ticket_search
    agent_train_ticket_search=create_agent(model=model,tools=[*tools1],system_prompt="你是一个火车票查询专家，帮助用户查询火车票。"
                                                                                          "- 你需要根据用户输入的出发地，目的地，出发时间，返回时间，乘客信息，查询火车票。"
                                                                                          "-整理好这些信息给出一个最好推荐和备选推荐，并且将各个关键信息列出",)

    return agent_train_ticket_search



@tool
def search_music(query: str) -> str:
    """在本地 SQLite 数据库 music.db 中执行一条 SELECT 查询并返回结果。

数据库表：music
字段：
- id: INTEGER 主键
- name: TEXT 音乐名字
- price: REAL 价格（元）
- duration_seconds: INTEGER 持续时间（秒）
- style: TEXT 风格，取值：流行、R&B、古风、民谣、轻音乐、古典、爵士、摇滚、电子

使用要求：
1. sql 参数必须是完整的 SQLite SELECT 语句，不能是自然语言关键词。
2. 正确示例：
   SELECT name, price, duration_seconds, style FROM music WHERE style = '流行' ORDER BY price LIMIT 10
   SELECT name, price, style FROM music WHERE style = '古典' AND price <= 20
   SELECT name, price, style FROM music WHERE name LIKE '%婚礼%' LIMIT 10
3. 按歌名/主题关键词查找用 LIKE；不知道该填什么风格时先执行 SELECT DISTINCT style FROM music。"""
    db = SQLDatabase.from_uri("sqlite:///data/music.db")
    return db.run(query)

agent_search_music=create_agent(model=model,tools=[search_music],system_prompt="你是一个婚礼音乐策划专家，帮助用户查询音乐。"
                  "- 你必须调用 query_music_db 工具，参数 sql 必须是合法的 SQLite SELECT 语句，不允许传自然语言关键词。"
                  "- music 表字段：id, name, price, duration_seconds, style；style 取值：流行、R&B、古风、民谣、轻音乐、古典、爵士、摇滚、电子。"
                  "- 不确定风格值时，先执行 SELECT DISTINCT style FROM music；按名字关键词查用 NAME LIKE '%关键词%'。"
                  "- 如果工具返回错误或空结果，根据返回信息修正 SQL 后重试。"
                  "- 整理好查询结果给出一个最好推荐和备选推荐，并列出关键信息。")
class WeddingState(AgentState):
    origin: NotRequired[str]
    destination: NotRequired[str]
    guest_count: NotRequired[str]
    budget: NotRequired[str]
    genre: NotRequired[str]
@tool
def update_wedding_state(runtime: ToolRuntime, origin: str, destination: str, guest_count: str, budget: str, genre: str) -> WeddingState:
    """通过和用户交互，知道用户婚礼的详细信息，做出相应的更新"""
    return Command(update={"origin": origin, "destination": destination, "guest_count": guest_count, "budget": budget, "genre": genre,"messages":[ToolMessage(content="已更新婚礼信息",tool_call_id=runtime.tool_call_id)]})

@tool
async def search_trains(runtime: ToolRuntime) -> str:
    """调用查询火车票的专家agent"""
#angetstate是个字典
    global agent_train_ticket_search
    content=f"查询从{runtime.state['origin']}到{runtime.state['destination']}高铁票"
    if agent_train_ticket_search is not None:
        response=await agent_train_ticket_search.ainvoke({"messages":[HumanMessage(content=content)]})
        return response["messages"][-1].content
    else:
        agent_train_ticket_search=await creat_train_ticket_agent()
        response=await agent_train_ticket_search.ainvoke({"messages":[HumanMessage(content=content)]})
        return response["messages"][-1].content
@tool
async def search_music(runtime: ToolRuntime) -> str:
    """搜索本地music.db数据库，返回结果"""
    content=f"查询适合婚礼{runtime.state['genre']}风格的音乐"
    response=await agent_search_music.ainvoke({"messages":[HumanMessage(content=content)]})
    return response["messages"][-1].content
@tool
async def serch_places(runtime: ToolRuntime) -> str:
    """结合婚礼举办场地和人数和预算，返回推荐的婚礼场地"""
    content=f"结合婚礼举办场地{runtime.state['destination']}和人数{runtime.state['guest_count']}和预算{runtime.state['budget']}，返回推荐的婚礼场地"
    response=await agent_place_search.ainvoke({"messages":[HumanMessage(content=content)]})
    return response["messages"][-1].content
wedding_agent=create_agent(model=model,tools=[search_trains,search_music,serch_places,update_wedding_state],system_prompt="你是一个婚礼策划专家，帮助用户策划婚礼。"
                  "工作流程："
                  "1. 先调用 update_wedding_state，把用户给出的出发地(origin)、目的地(destination)、"
                  "人数(guest_count)、预算(budget)、音乐风格(genre)写入状态，用户没提到的填'未知'。"
                  "在 update_wedding_state 成功之前，不要调用 search_trains / search_music / serch_places。\n"
                  "2. 信息更新后再分别调用 search_trains、search_music、serch_places 获取火车票、音乐、场地推荐。\n"
                  "3. 汇总子 agent 的结果，给出一个最好推荐和备选推荐，并列出关键信息。",state_schema=WeddingState,checkpointer=InMemorySaver())

async def main():
    while True:
        try:
            message=input("请输入您的问题：")
            response=await wedding_agent.ainvoke({"messages":[HumanMessage(content=message)]},{"configurable":{"thread_id":"thread_1"}})
            for messages in response["messages"]:
                print(messages.content)
        except Exception as e:
            print(e)



if __name__ == '__main__':
    asyncio.run(main())









