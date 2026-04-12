import os
import pandas as pd
from sqlalchemy import create_engine, text
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings          # 仍然使用这个类（兼容模式）
from langchain_postgres import PGVector
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEndpointEmbeddings

load_dotenv()

# ================== Configuration ==================
# 修改为你的 Aurora 连接字符串
DB_CONNECTION = "postgresql+psycopg2://postgres:carrec7940@car-recommendation-rag-instance-1.cjig2a2aosi7.ap-east-1.rds.amazonaws.com:5432/postgres"

# ================== Qwen3-Embedding-8B 在线 API 配置 ==================
embeddings = HuggingFaceEndpointEmbeddings(
    repo_id="Qwen/Qwen3-Embedding-8B",  # 替换为您想使用的具体模型 ID
    task="feature-extraction",
    huggingfacehub_api_token=os.getenv("HF_TOKEN"),
    # model_kwargs={"wait_for_model": True} # 可选：如果遇到 503 错误，可以尝试开启此选项
)

# text = "This is a test document."
# query_result = embeddings.embed_query(text)
# print(f"Embedding for query '{text}': {query_result[:5]}...")  # 打印前5维以验证

# Initialize PGVector
vectorstore = PGVector(
    embeddings=embeddings,
    collection_name="car_knowledge",
    connection=DB_CONNECTION,
    use_jsonb=True,
    pre_delete_collection=False,  # 不删除现有集合
    distance_strategy="cosine",  # 使用余弦相似度
)

# ================== Load data from car_specs table ==================
engine = create_engine(DB_CONNECTION)

query = """
SELECT id, brand, model, year, variant_name, trim, segment, body_type, doors, seats,
       fuel_type, engine_type, drive_type, price, accel_0_100, range_km,
       feature1, feature2, feature3
FROM car.car_specs
"""

df = pd.read_sql(query, engine)

# ================== Convert each row into natural language text ==================
def row_to_text(row):
    parts = []
    parts.append(f"Model: {row['brand']} {row['model']} {row.get('year', '')} {row.get('trim', '')}")
    
    if pd.notna(row.get('variant_na')):
        parts.append(f"Variant: {row['variant_na']}")
    if pd.notna(row.get('segment')):
        parts.append(f"Segment: {row['segment']}")
    if pd.notna(row.get('body_type')):
        parts.append(f"Body Type: {row['body_type']}")
    if pd.notna(row.get('doors')):
        parts.append(f"Doors: {row['doors']}")
    if pd.notna(row.get('seats')):
        parts.append(f"Seats: {row['seats']}")
    if pd.notna(row.get('fuel_type')):
        parts.append(f"Fuel Type: {row['fuel_type']}")
    if pd.notna(row.get('range_km')):
        parts.append(f"Range: {row['range_km']} km")
    if pd.notna(row.get('accel_0_100')):
        parts.append(f"0-100 km/h Acceleration: {row['accel_0_100']} seconds")
    if pd.notna(row.get('price')):
        parts.append(f"Price: {row['price']}")
    if pd.notna(row.get('drive_type')):
        parts.append(f"Drive Type: {row['drive_type']}")
    
    features = []
    for f in ['feature1', 'feature2', 'feature3']:
        if pd.notna(row.get(f)) and str(row[f]).strip():
            features.append(str(row[f]))
    if features:
        parts.append(f"Key Features: {', '.join(features)}")
    
    return "\n".join(parts)

# ================== Create Document objects ==================
documents = []
for _, row in df.iterrows():
    content = row_to_text(row)
    
    metadata = {
        "car_spec_id": int(row["id"]),
        "brand": row["brand"],
        "model": row["model"],
        "year": row.get("year"),
        "fuel_type": row.get("fuel_type"),
        "available_in_China": True,
        "region": "China"
    }
    
    doc = Document(page_content=content, metadata=metadata)
    documents.append(doc)

print(f"Generated {len(documents)} car knowledge chunks.")


# ================== Insert into vector table (will call Qwen3-Embedding-8B API) ==================
try:
    result = vectorstore.add_documents(documents)
    print(f"Successfully inserted {len(result)} documents into vector store.")
    # print(f"Total documents in collection: {vectorstore._collection.count()}")
except Exception as e:
    print(f"Error inserting documents into vector store: {str(e)}")
    raise

print("✅ Successfully inserted all embeddings using Qwen3-Embedding-8B via online API!")