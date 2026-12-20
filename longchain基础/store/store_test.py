import threading
from hmac import new
from pathlib import Path
from sys import thread_info
from typing import Literal, Callable
from langchain.agents.middleware import PIIMiddleware, ModelFallbackMiddleware, HumanInTheLoopMiddleware, after_model, \
    AgentMiddleware, ModelRequest, ModelResponse, ExtendedModelResponse
import asyncio

from langchain.agents.middleware.types import ResponseT
from langchain_mcp_adapters.client import MultiServerMCPClient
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
MCP_SQLITE_EXE = Path(sys.executable).parent / "mcp-server-sqlite.exe"
USER={
    "school_1":{"user1":{"name":"li","course":"math","thinking":True},"user2":{"name":"zhang","course":"science","thinking":True}},
    "school_2":{"user3":{"name":"wang","course":"history","thinking":False},"user4":{"name":"li","course":"art","thinking":False}}
}
client=MultiServerMCPClient({
    "12306": {
        "transport": "sse",
        "url": "http://127.0.0.1:8080/sse",
    },
    "sqlite_store": {
        "transport": "stdio",
        "command": str(MCP_SQLITE_EXE),
        "encoding": "utf-8",
        "encoding_error_handler": "replace",
        "args": [
            "--db-path",
            r"D:\pycharm_workspace\longchain学习\longchain基础\store\data\store.db",
        ],
    },
    "sqlite_checkpoint": {
        "transport": "stdio",
        "command": str(MCP_SQLITE_EXE),
        "encoding": "utf-8",
        "encoding_error_handler": "replace",
        "args": [
            "--db-path",
            r"D:\pycharm_workspace\longchain学习\longchain基础\data\checkpoint.db",
        ],
    },
    "fun_tool": {
        "transport": "stdio",
        "command": "python",
        "args": [
            "mcps/fun_tool.py"
        ],
    },

})

connect=sqlite3.connect("data/store.db", check_same_thread=False, isolation_level=None)
store=SqliteStore(connect)
store.setup()
store_lock=threading.Lock()
key="learning_preferences"

email=[
    {
        "subject": "邀请",
        "content": "这是一封邀请函，想邀请你吃晚饭",
        "sender": "sha",
        "status": "unread"
    },
    {
        "subject": "邀请",
        "content": "这是一封邀请函，想邀请你吃晚饭",
        "sender": "ma",
        "status": "unread"
    }

]
@tool
def read_email():
    """
    读取邮件
    """
    return email
@tool
def send_email(to:str,content:str,subject:str):
    """
    发送邮件
    参数：
        to: 收件人
        content: 邮件内容
        subject: 邮件主题
    """
    return f"已发送邮件给{to},内容是{content},主题是{subject}"
human_in_loop = HumanInTheLoopMiddleware(interrupt_on={
    "send_email":{
        "description": "请确认邮件",
        "allowed_decisions": ["approve", "reject"]
    }
})

@dataclass(frozen=True)
class UserContext:
    user_id: str
    school_id: str
class CustomState(AgentState):
    call_count: int

def preference_namespace(ctx:UserContext):
    """
    获取用户偏好命名空间
    """
    return (ctx.user_id, ctx.school_id)


@tool
def put_learning_preferences(runtime: ToolRuntime[UserContext], preferences_name: str,preferences_value: str):
    """
    保存用户偏好
    """
    namespace = preference_namespace(runtime.context)
    with store_lock:
        preference_dic=runtime.store.get(namespace, key)
        value=preference_dic.value if preference_dic else {}

        value[preferences_name]=preferences_value

        runtime.store.put(namespace, key, value)

    return f"已经更新你的偏好：{preferences_name}={preferences_value}"
@tool
def get_learning_preferences(runtime: ToolRuntime[UserContext],):
    """
    获取用户偏好
    """
    namespace = preference_namespace(runtime.context)
    with store_lock:
        preference_dic=runtime.store.get(namespace, key)
        if not preference_dic:
            return "你还没有设置偏好"

        else:
            return f"你的偏好有：{preference_dic.value}"
class CreateMiddleware(AgentMiddleware):
    def _model_settings(self, request):
        # for i in range(3):
        #     print(i)
        #     try :
        #         return handler(request)
        #     except Exception as e:
        #         print(f"已经连接 {i+1}次，但是仍然失败")
        #         if i==2:
        #             raise
        # return None
        ctx=request.runtime.context
        user=USER.get(ctx.school_id).get(ctx.user_id)
        if  user["thinking"]:
            thinking="enabled"
        else:
            thinking="disabled"
        model_setting={"extra_body": {"thinking":{"type":thinking}}}
        return model_setting
    def wrap_model_call(
        self,
        request: ModelRequest[ContextT],
        handler: Callable[[ModelRequest[ContextT]], ModelResponse[ResponseT]],
    ) -> ModelResponse[ResponseT] | AIMessage | ExtendedModelResponse[ResponseT]:
        return handler(request.override(model_settings=self._model_settings(request)))


    async def awrap_model_call(self, request, handler):
        return await handler(request.override(model_settings=self._model_settings(request)))




@tool
def get_user_information(runtime: ToolRuntime[ContextT]):
    """
    直接查询用户信息
    """
    text=runtime.context
    user = USER.get(text.school_id).get(text.user_id)
    return (f"姓名:{user['name']}, 学科:{user['course']}")

@after_model(can_jump_to=["end"])
def update_call_count(state,runtime)->dict[str, int]:
    """
    当模型超过五次调用就结束
    """
    count=state.get("call_count", 0)
    count += 1
    if count >= 35:
        return {
            "jump_to": "end",
            "messages":[AIMessage("已经超过调用次数")],
            "call_count": count
        }
    return {"call_count": count}



load_dotenv(Path(__file__).resolve().parents[2] / ".env")
model=ChatOpenAI(model=os.getenv("QWEN_VL_MODEL","qwen4-max"),api_key=os.getenv("Base_API_Key"),base_url=os.getenv("Base_URL"))

async def main():
    tools = await client.get_tools()
    agent = create_agent(
        model=model,
        tools=[get_user_information, put_learning_preferences, get_learning_preferences, send_email, read_email, *tools],
        context_schema=UserContext,
        system_prompt="你是一个工具助手帮我查询个人课程信息,每次对话调用内部工具计算调用次数,用户需要保存代码问题偏好时，要调用工具，获取用户偏好时调用工具",
        state_schema=CustomState,
        checkpointer=InMemorySaver(),
        store=store,
        middleware=[PII_Middleware_email, PII_Middleware_phone, human_in_loop, update_call_count, CreateMiddleware()],
    )



    while True:
        message = input("请输入你的问题：")
        response = await agent.ainvoke({"messages":[HumanMessage(content=message)]},{"configurable":{"thread_id":"1"}}, context=UserContext(school_id="school_1",user_id="user1"))
        print(response["call_count"])
        if "__interrupt__" in response:
            if response["__interrupt__"][0].value:

                print(response["__interrupt__"][0].value)
                affirm =  input("请确认(approve=批准 / reject=拒绝):").strip().lower()
                response = await agent.ainvoke(Command(resume={
                    "decisions":[
                        {
                            "type":f"{affirm}"
                        }
                    ]
                }),{"configurable":{"thread_id":"1"}}, context=UserContext(school_id="school_1",user_id="user1"))
                print(response["messages"][-1].content)
        else:
            print(response["messages"][-1].content)
asyncio.run(main())