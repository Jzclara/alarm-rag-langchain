import pandas as pd

# 输入告警文本，通过关键词匹配判断告警方向，返回 high_high/low_low/high/low/unknown
def get_alarm_direction(alarm_text):
    text = str(alarm_text)
    # 先匹配最具体的"高高"/"HH"
    if "高高" in text or "HH" in text:
        return "high_high"
    # 再匹配"低低"/"LL"/"缺水"
    if "低低" in text or "LL" in text or "缺水" in text:
        return "low_low"
    # 再匹配"高"
    if "高" in text:
        return "high"
    # 再匹配"低"
    if "低" in text:
        return "low"
    # 都匹配不上
    return "unknown"
        
# 输入一条告警数据（一行），
# 根据status、value、setpoint、alarm_text判断严重等级，返回 Critical/High/Medium/Low
def predict_severity(row):
    if row["status"] == "clear":
        return "Low"
    if pd.isna(row["value"]) or pd.isna(row["setpoint"]):
        return "High"

    direction = get_alarm_direction(row["alarm_text"])

    # 新增：文本方向和数值方向冲突时，降级为 Medium
    if direction in ["high_high", "high"] and row["value"] < row["setpoint"]:
        return "Medium"
    elif direction in ["low_low", "low"] and row["value"] > row["setpoint"]:
        return "Medium"

    if direction == "high_high":
        if row["value"] >= row["setpoint"] * 1.2:
            return "Critical"
        return "High"
    elif direction == "low_low":
        if row["value"] <= row["setpoint"] * 0.8:
            return "Critical"
        return "High"
    elif direction == "high":
        if row["value"] >= row["setpoint"] * 1.1:
            return "High"
        elif row["value"] >= row["setpoint"]:
            return "Medium"
        return "Low"
    elif direction == "low":
        if row["value"] <= row["setpoint"] * 0.9:
            return "High"
        elif row["value"] <= row["setpoint"]:
            return "Medium"
        return "Low"
    return "Medium"

# 输入一条告警数据（一行），根据alarm_text关键词和告警方向判断告警类型
# 返回 process_deviation/safety_related/equipment_fault/instrument_fault/communication_fault
def predict_alarm_type(row):
    text = str(row["alarm_text"])
    direction = get_alarm_direction(text)

    if "信号丢失" in text or "变送器" in text or "传感器" in text:
        return "instrument_fault"
    elif "通信中断" in text or "网络中断" in text:
        return "communication_fault"
    elif "卡涩" in text or "故障" in text or "跳闸" in text or "异常已恢复" in text:
        return "equipment_fault"
    elif direction == "low_low" or "缺水" in text:
        return "safety_related"
    else:
        return "process_deviation"

def apply_rules(df):
    df = df.copy()
    df['severity_pred'] = df.apply(predict_severity, axis=1)
    df['alarm_type_pred'] = df.apply(predict_alarm_type, axis=1)
    return df

from langchain_core.tools import tool

@tool
def rule_engine_tool(alarm_info: str) -> str:
    """
    根据告警文本用规则引擎判断告警类型和严重等级。
    输入格式：'告警文本 | 实测数值 | 阈值 | 状态'
    """
    parts = alarm_info.split("|")
    alarm_text = parts[0].strip()
    value      = float(parts[1].strip()) if parts[1].strip() != "nan" else None
    setpoint   = float(parts[2].strip()) if parts[2].strip() != "nan" else None
    status     = parts[3].strip()

    row = {
        "alarm_text": alarm_text,
        "value":      value,
        "setpoint":   setpoint,
        "status":     status,
    }

    severity   = predict_severity(row)
    alarm_type = predict_alarm_type(row)
    return f"告警类型：{alarm_type}，严重等级：{severity}"