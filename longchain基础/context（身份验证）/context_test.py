from pathlib import Path
from sys import thread_info
from typing import Literal

from langgraph.types import Command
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


#导入记忆持久化包checkpoint
from langgraph.checkpoint.memory import InMemorySaver
#持久化记忆

import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver
from dataclasses import dataclass

USER={
    "school_1":{"user1":{"name":"li","course":"math"},"user2":{"name":"zhang","course":"science"}},
    "school_2":{"user3":{"name":"wang","course":"history"},"user4":{"name":"li","course":"art"}}
}

@dataclass(frozen=True)
class UserContext:
    user_id: str
    school_id: str
class CustomState(AgentState):
    call_count: int

@tool
def get_user_context(runtime: ToolRuntime[UserContext]):
    """
    根据用户ID和学校ID获取用户信息
    """
    text=runtime.context
    user = USER.get(text.school_id).get(text.user_id)
    return (f"姓名:{user['name']}, 学科:{user['course']}")

@tool
def update_call_count(runtime: ToolRuntime[CustomState,UserContext]):
    """
    统计调用模型次数
    """
    count=runtime.state.get("call_count", 0)
    update={
        "call_count": count + 1,
        "messages":[
            ToolMessage(
                content="已经更新调用次数",
                tool_call_id=runtime.tool_call_id
            )
        ]
    }
    return Command(update=update)



load_dotenv(Path(__file__).resolve().parents[2] / ".env")
model=ChatOpenAI(model=os.getenv("QWEN_VL_MODEL","qwen4-max"),api_key=os.getenv("Base_API_Key"),base_url=os.getenv("Base_URL"))
agent = create_agent(
    model=model,
    tools=[get_user_context, update_call_count],
    context_schema=UserContext,
    system_prompt="你是一个工具助手帮我查询个人课程信息,每次对话调用内部工具计算调用次数",
    state_schema=CustomState,
    checkpointer=InMemorySaver()

)

response = agent.invoke({"messages":HumanMessage(content="what is my name and course?")},{"configurable":{"thread_id":"1"}}, context=UserContext(school_id="school_2",user_id="user4"))

for message in response["messages"]:
    message.pretty_print()
