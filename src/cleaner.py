import pandas as pd

def load_alarms(filepath):   #读取
    df = pd.read_csv(filepath)
    return df

REQUIRED_FIELDS = [
    'alarm_id',               # 告警唯一编号
    'timestamp',              # 告警发生时间
    'device',                 # 触发告警的设备名
    'alarm_text',             # 原始告警文本
    'value',                  # 实测数值（可为空）
    'unit',                   # 数值单位（可为空）
    'setpoint',               # 规则阈值/设定值
    'status',                 # 告警状态 active/clear
    'alarm_type_expected',    # 人工标注告警类型真值
    'severity_expected',      # 人工标注严重等级真值
]

def check_fields(df):
    for field in REQUIRED_FIELDS:
        if field not in df.columns:
            raise ValueError(f"缺少字段: {field}")
    return True

def clean_basic(df):
    # 复制一份，避免修改原始数据
    df = df.copy()
    
    # 统一缺失值写法：将"NA"、"null"、空字符串等统一替换为NaN
    df = df.replace(['NA', 'null', 'NULL', ''], pd.NA)
    
    # 将value和setpoint从字符串转为float，转换失败（如空值）自动变为NaN
    # errors='coerce'遇到转不了的（比如空值），不报错，直接变成 NaN
    df['value'] = pd.to_numeric(df['value'], errors='coerce')
    df['setpoint'] = pd.to_numeric(df['setpoint'], errors='coerce')

    #将timestamp转换成真正时间类型
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
 
    # status统一小写并去除首尾空格，确保"active"/"clear"能稳定匹配
    df['status'] = df['status'].str.strip().str.lower()
    
    # alarm_text和device去除首尾空格，防止关键词匹配时出现误差
    df['alarm_text'] = df['alarm_text'].str.strip()
    df['device'] = df['device'].str.strip()
    
    return df


def run_cleaning(filepath):
    df = load_alarms(filepath)
    check_fields(df)
    df_clean = clean_basic(df)
    return df_clean

