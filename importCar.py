import pandas as pd
from sqlalchemy import create_engine, text

engine = create_engine("postgresql+psycopg2://postgres:carrec7940@car-recommendation-rag-instance-1.cjig2a2aosi7.ap-east-1.rds.amazonaws.com:5432/postgres")

df = pd.read_csv("carDataset.csv")

# #测试数据库连接
# with engine.connect() as connection:
#     result = connection.execute(text("SELECT * FROM car.car_specs LIMIT 1"))
#     print(result.fetchone())

# 列名映射（如果需要）
df = df.rename(columns={
    "0-100km": "accel_0_100",
    "range": "range_km"
})
# 将数据写入数据库
df.to_sql('car_specs', engine, schema='car', if_exists='append', index=False)