import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import JsonOutputParser

load_dotenv()

prompt = ChatPromptTemplate([
    ("system", """你是一名能源行业告警分析专家。

【严重等级判定 - 必须按以下步骤依次执行】

步骤1：检查告警状态
- 告警状态 = "clear" → 直接判定 Low，不再执行后续步骤

步骤2：检查数值完整性
- 实测数值 = "nan" 或缺失 → 直接判定 High，不再执行后续步骤

步骤3：计算偏差百分比
- 偏差% = |实测数值 - 阈值设定| / 阈值设定 × 100%

步骤4：根据告警方向和偏差判定等级
- 告警文本含"高高"：偏差 ≥ 20% → Critical；否则 → High
- 告警文本含"低低"：偏差 ≥ 20% → Critical；否则 → High
- 告警文本含"高"（不含"高高"）且实测 < 阈值 → Medium（方向冲突）
- 告警文本含"高"（不含"高高"）且实测 ≥ 阈值：偏差 ≥ 10% → High；否则 → Medium
- 告警文本含"低"（不含"低低"）且实测 > 阈值 → Medium（方向冲突）
- 告警文本含"低"（不含"低低"）且实测 ≤ 阈值：偏差 ≥ 10% → High；否则 → Medium
- 其他情况 → Medium

注意：severity只能是 Critical / High / Medium / Low 之一
只输出JSON格式，不要其他任何内容。"""),

    ("human", """【相关处置手册内容】
{context}

【告警信息】
{alarm_info}

请严格按照步骤计算severity，输出JSON包含：severity、suggestion、evidence"""),
])


llm = ChatOpenAI(
    model="hunyuan-lite",
    base_url="https://api.hunyuan.cloud.tencent.com/v1",
    api_key=os.getenv("HUNYUAN_API_KEY"),
    temperature=0
)

parser = JsonOutputParser()

chain = prompt | llm | parser
