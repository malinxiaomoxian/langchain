from mineru import MinerU
import os
from pathlib import Path
from dotenv import load_dotenv
import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter,MarkdownHeaderTextSplitter
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
load_dotenv(Path(__file__).resolve().parents[2] / ".env")

client=MinerU(token=os.getenv("MINERU_API_Key"))

doc=client.extract("data/李健杰-Say Less, Mean Better.pdf")
doc.save_all("data/extracted")

test_text="""
Abstract
Large language models (LLMs) often generate responses longer than necessary, increasing inference latency and computational cost. While prompting can encourage conciseness, con trolling output length without compromising response completeness remains challenging. Aggressive early stopping can reduce generation costs but risks terminating responses prematurely. We introduce MinimalLM, a training-free framework for reliable verbosity control that combines uncertainty-aware, length-dependent stop-token adjustment with structural completeness guardrails. MinimalLM separates the decision of when to stop from whether stopping is structurally appropriate, coordinating response-level instructions, decoding-time intervention, and completion checks without modifying model parameters or requiring auxiliary models. We evaluate MinimalLM across three open-source LLMs and 330 questions, producing 5,940 responses across baseline and ablation configurations. MinimalLM reduces generated tokens by 47.6%, accelerates indi vidual responses by 19–68%, and eliminates structurally truncated outputs in the primary evaluation. Despite substantial token savings, it achieves an average quality score of 8.04/10, compared with 8.42/10 for unmodified models and 6.46/10. for. length-matched. truncation Evaluations across diverse subject domains (such as healthcare, programming, law, and science) demonstrate robust efficiency gains, while ablations establish the complementary roles of decoding control and completeness constraints. Our findings highlight that efficient generation requires more than producing fewer tokens: it requires controlling when generation ends while preserving response integrity. MinimalLM offers a lightweight, training-free approach toward this goal.


1 Introduction
Large language models (LLMs) often generate responses longer than necessary, increasing inference latency and computational cost. Since autoregressive generation produces one token at a time, longer responses require additional decoding steps. This challenge is amplified by instruction tuning and preference optimization, which can favor verbose responses (Singhal et al., 2023; Saito et al., 2023). Reducing unnecessary generation therefore offers a direct opportunity to improve efficiency. However, shorter responses are only useful when they preserve the information needed to address the user’s request.

Existing inference optimization methods primarily focus on reducing the computational cost of generation. Speculative decoding accelerates token generation (Leviathan et al., 2023), while prompttoken pruning and sparse computation reduce processing overhead (Fu et al., 2024; Long et al., 2025; Federici et al., 2025). These approaches do not directly control the number of tokens in the final response. Other methods, such as TokenSkip (Xia et al., 2025), reduce generated tokens through model adaptation, requiring additional training. Training-free alternatives offer a lightweight solution, but introduce a fundamental challenge: controlling when generation should stop without prematurely terminating the response.

This challenge exposes an important distinction between reducing output length and controlling verbosity reliably. Length-constrained prompting can encourage concise responses, but provides limited control over the final token budget. Conversely, decoding-time stopping can enforce earlier termination without ensuring that the response ends at an appropriate boundary. A response may therefore achieve substantial token savings while remaining structurally incomplete. Reliable verbosity control requires coordinating the decision to stop with constraints on where stopping is permitted.

In this paper, we introduce MinimalLM, a training-free framework for reliable verbosity control in autoregressive language models. The central idea is to separate when stopping becomes desirable from whether stopping is structurally appropriate. MinimalLM combines a length-dependent, uncertainty-aware stop-token adjustment with a completeness gate that restricts termination to valid response boundaries. A lightweight instruction encourages the model to plan concise, complete responses, while a final check handles outputs that reach the generation limit. The framework operates at inference time without modifying model parameters or requiring auxiliary models.
"""

# splitter1=CharacterTextSplitter(
#     chunk_size=200,
#     chunk_overlap=40,
#     separator=""
# )
# splitter3=CharacterTextSplitter.from_tiktoken_encoder(
#     chunk_size=200,
#     chunk_overlap=40,
#     encoding_name="cl100k_base"
# )
#
# splitter2=RecursiveCharacterTextSplitter(
#     chunk_size=200,
#     chunk_overlap=40,
#     separators=["\n\n", "\n",".",","]
# )
#
# for i, chunk in enumerate(splitter1.split_text(test_text),start=1):
#     print(f"splitter1Chunk {i}: 长度 {len(chunk)}\n")
#     print(chunk)
#
# for j, chunk in enumerate(splitter2.split_text(test_text),start=1):
#     print(f"splitter2Chunk {j}: 长度 {len(chunk)}\n")
#     print(chunk)
#
# for k, chunk in enumerate(splitter3.split_text(test_text),start=1):
#     print(f"splitter3Chunk {k}: 长度 {len(chunk)}\n")
#     print(chunk)
embeds=DashScopeEmbeddings(model="qwen3.7-text-embedding-flash")
with open("data/extracted/full.md", "r", encoding="utf-8") as f:
    text = f.read()

splitter4=MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#","Header1"),
                         ("##","Header2"),
                         ("###","Header3"),
                         ("####","Header4")],
    strip_headers=False
)
documents=splitter4.split_text(text)
for i, chunk in enumerate(documents,start=1):
    chunk.id=f"doc_{i}"
    print(chunk.model_dump_json(indent=2))
store_vec=InMemoryVectorStore(embeds)

store_vec.add_documents(documents)
store_vec.delete(["doc_1","doc_2"])
#with score（document,score）
for doc,score in store_vec.similarity_search_with_score("an inference-time framework that combines uncertainty-aware stopping with structural completeness constraints", k=2):
    print(f"Result {score}:")
    print(doc.model_dump_json(indent=2))



# def calc_similarity(vecs_a: list[float] | list[list[float]], vecs_b: list[float] | list[list[float]]) -> float:
#     """计算两组已向量化数据的整体余弦相似度，返回 float。
#
#     参数支持单个向量（list[float]）或多个向量（list[list[float]]）的任意组合，
#     返回所有向量对余弦相似度的平均值。
#     """
#     if len(vecs_a) == 0 or len(vecs_b) == 0:
#         raise ValueError("vecs_a 和 vecs_b 都不能为空")
#
#     mat_a = np.asarray(vecs_a, dtype=np.float64)
#     mat_b = np.asarray(vecs_b, dtype=np.float64)
#     if mat_a.ndim == 1:
#         mat_a = mat_a.reshape(1, -1)
#     if mat_b.ndim == 1:
#         mat_b = mat_b.reshape(1, -1)
#
#     mat_a = mat_a / np.clip(np.linalg.norm(mat_a, axis=1, keepdims=True), 1e-12, None)
#     mat_b = mat_b / np.clip(np.linalg.norm(mat_b, axis=1, keepdims=True), 1e-12, None)
#
#     return float((mat_a @ mat_b.T).mean())

# res=embeds.embed_documents(["我讨厌上班", "我喜欢上班","我不想上班"])
# print(len(res), res[0])
#
# res_query=embeds.embed_query("我爱上班")
# print(len(res_query), res_query)
#
# for i, res_i in enumerate(res):
#     similarity = calc_similarity(res_query, res_i)
#     print(f"Similarity {i}: {similarity}")











