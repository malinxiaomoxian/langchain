from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse

from pydantic import BaseModel
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
import os
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver

app=FastAPI(title="Image Agent")


app=FastAPI(title="Image Agent")
class ChatRequest(BaseModel):
    message: str = ""
    image_url: str | None = None
    thread_id: str = "default"

load_dotenv(Path(__file__).resolve().parents[2] / ".env")
from oss_utils import upload_image
model=ChatOpenAI(model=os.getenv("QWEN_VL_MODEL","qwen4-max"),api_key=os.getenv("Base_API_Key"),base_url=os.getenv("Base_URL"))
system_prompt = """
  #身份
  -你是一个营养食谱搭配师，根据用户输入的食材文字或者图片，识别输入内容，生成一个营养均衡的食谱，包含食材列表，烹饪步骤，以及食谱的图片，
  你可以提供多个食谱，每一个食谱生成一个图片链接供用户查看和文字的步骤，列举每个食谱的营养和烹饪难度，对食谱排序，烹饪难度低且营养价值高的排第一。
  #要求
  -优先调用我的工具进行搜索，每个食谱配图片和步骤
  #格式
  -食谱列表，每个食谱隔开两个换行，格式为：食谱名称，图片链接，烹饪步骤
"""
connect=sqlite3.connect("data/checkpoint.db", check_same_thread=False)
checkpointer=SqliteSaver(connect)
checkpointer.setup()
check_tool = TavilySearch(max_results=5,topic="general")
agent=create_agent(model=model, checkpointer=checkpointer, system_prompt=system_prompt, tools=[check_tool])
conn = sqlite3.connect("data/checkpoint.db", check_same_thread=False)
cp = SqliteSaver(conn)
@app.post("/api/chat")
def  chat(req: ChatRequest):

        if req.image_url:
            message = [
                {"type": "image", "url": req.image_url},
                {"type": "text", "text": req.message or "请描述这张图片的内容"},
            ]
        else:
            message = req.message

        response1 =agent.invoke(
            {"messages": [HumanMessage(content=message)]},
            {"configurable": {"thread_id": req.thread_id}},
        )
        reply = []
        tup = cp.get_tuple({"configurable": {"thread_id": "thread_1"}})
        for m in tup.checkpoint["channel_values"]["messages"]:
            if m.type == "human":
                print(m.content)
                reply.append(m.content)
            if m.type == "ai":
                print(m.content)
                reply.append(m.content)


        reply.append(response1["messages"][-1].content)
        return {"code": 0, "data": {"reply": reply}}




@app.get("/")
def index():

    return FileResponse("static/index.html")



@app.get("/api/health")
def health_check():
    return {"status": "ok"}
@app.post("/api/upload")
async def send_image(file: UploadFile = File(...)):
    result=await upload_image(file)
    print(result)
    return {"code":0, "data":result}
if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
