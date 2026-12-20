from langchain_text_splitters import MarkdownHeaderTextSplitter
from pymilvus import connections, FieldSchema, CollectionSchema, DataType, Collection, MilvusClient, Function, \
    FunctionType

client=MilvusClient(url="http://localhost:19530")

collection_name = "test_collection"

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

def create_collection(collection_name):
    schema=client.create_schema(
        auto_id=True,
        enable_dynamic_field=False,
    )
    schema.add_field(field_name="id", datatype=DataType.INT64, is_primary=True, auto_id=True)
    schema.add_field(field_name="h2", datatype=DataType.VARCHAR, max_length=200)
    schema.add_field(field_name="content", datatype=DataType.VARCHAR, max_length=2048,enable_analyzer=True,analyzer_params={"tokenizer": "jieba"})
    schema.add_field(field_name="dense", datatype=DataType.FLOAT_VECTOR, dim=1024)
    schema.add_field(field_name="sparse", datatype=DataType.SPARSE_FLOAT_VECTOR)

    bm25_function=Function(name="bm25f",input_field_names=["content"],output_field_names=["sparse"],function_type=FunctionType.BM25)
    schema.add_function(bm25_function)
    dense_function=Function(name="densef",input_field_names=["content"],output_field_names=["dense"],function_type=FunctionType.TEXTEMBEDDING,params={
            "provider": "openai",
            "model_name": "text-embedding-v3",
            "api_key": "sk-ws-H.XPHEYRP.lIyN.MEUCIQCzAb6HeYuPjEMh4Y_ZxUl79_6_wmQZdgaVveMhcylW6wIgDy7WDRY13HIwd2iF1o0Ezd-5MLY1qUpW9yBD8xmeuSM",
            "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
            "dimensions": 1024,
        })
    schema.add_function(dense_function)
    index_params = client.prepare_index_params()
    index_params.add_index(field_name="dense", index_type="AUTOINDEX", metric_type="COSINE")
    index_params.add_index(field_name="sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")


    client.create_collection(collection_name=collection_name, schema=schema, index_params=index_params)



print(client.list_collections())
