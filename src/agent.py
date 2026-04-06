import sys
import os
from dotenv import load_dotenv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

load_dotenv()

from langchain_openai import ChatOpenAI
from langchain.agents import create_react_agent


from retriever import knowledge_base_tool
from rule_engine import rule_engine_tool

# 定义 LLM
llm = ChatOpenAI(
    model="hunyuan-turbo",
    base_url="https://api.hunyuan.cloud.tencent.com/v1",
    api_key=os.getenv("HUNYUAN_API_KEY"),
    temperature=0
)

# 工具列表
tools = [knowledge_base_tool, rule_engine_tool]

# 创建 Agent
agent_executor = create_react_agent(
    llm,
    tools,
    system_prompt="你是一名能源行业告警分析专家。请先用规则引擎判断等级，再查询知识库获取处置建议，最后综合输出JSON格式，包含：severity、suggestion、evidence 三个字段。"
)

# Agent 
import json
import pandas as pd
from cleaner import run_cleaning
from rule_engine import apply_rules

# 读取并清洗数据
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
df = run_cleaning(os.path.join(base_dir, "data", "alarm_input.csv"))
df = apply_rules(df)

# 逐条处理
results = []
for _, row in df.iterrows():

    # 把这条告警的关键信息拼成一个字符串，交给 Agent
    value_str    = str(row["value"])    if pd.notna(row["value"])    else "nan"
    setpoint_str = str(row["setpoint"]) if pd.notna(row["setpoint"]) else "nan"

    input_text = f"""
请分析以下告警：
告警文本：{row['alarm_text']}
规则引擎输入：{row['alarm_text']} | {value_str} | {setpoint_str} | {row['status']}
"""

    # Agent 执行
    response = agent_executor.invoke({"input": input_text})
    print(response["output"])

    results.append({
        "alarm_text": row["alarm_text"],
        "output":     response["output"]
    })

# 保存结果
output_path = os.path.join(base_dir, "output", "agent_result.json")
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(f"\n完成！共处理 {len(results)} 条告警，结果保存到 {output_path}")
