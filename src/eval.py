import sys
import os
import json
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cleaner import run_cleaning
from rule_engine import apply_rules
from retriever import retriever
from generator import chain

# Step 1 - Clean and apply rules
df = run_cleaning("../data/alarm_input.csv")
df = apply_rules(df)

# Step 2 - Loop through each alarm
results = []
for _, row in df.iterrows():
    alarm_text         = row["alarm_text"]
    severity_expected  = row["severity_expected"]
    alarm_type_expected = row["alarm_type_expected"]
    category           = row["alarm_type_pred"]
    priority           = row["severity_pred"]

    # 预计算偏差，不让LLM自己做数学
    import math
    if pd.notna(row['value']) and pd.notna(row['setpoint']) and row['setpoint'] != 0:
        deviation = abs(row['value'] - row['setpoint']) / row['setpoint'] * 100
        deviation_str = f"{deviation:.1f}%"
    else:
        deviation_str = "数值缺失"

    # 构建完整告警信息
    alarm_info = f"""
        告警文本：{row['alarm_text']}
        实测数值：{row['value']}
        阈值设定：{row['setpoint']}
        偏差百分比（已算好，直接使用）：{deviation_str}
        单位：{row['unit']}
        告警状态：{row['status']}
        """

    # Retrieve relevant chunks
    retrieved_docs = retriever.invoke(alarm_text)
    context = "\n\n".join([doc.page_content for doc in retrieved_docs])

    # Run the chain
    llm_result = chain.invoke({
        "alarm_info": alarm_info,
        "context": context
    })

    results.append({
        "alarm_text":           alarm_text,
        "severity_expected":    severity_expected,
        "alarm_type_expected":  alarm_type_expected,
        "rule_severity":        priority,
        "rule_alarm_type":      category,
        "llm_severity":         llm_result["severity"],
        "llm_suggestion":       llm_result["suggestion"],
        "llm_evidence":         llm_result["evidence"],
    })

# Step 3 - Print accuracy comparison
print("\n===== Evaluation Results =====")
print(f"{'alarm_text':<20} {'expected':<12} {'rule':<12} {'llm':<12}")
print("-" * 60)

rule_correct = 0
llm_correct  = 0

for r in results:
    rule_match = "✅" if r["rule_severity"] == r["severity_expected"] else "❌"
    llm_match  = "✅" if r["llm_severity"]  == r["severity_expected"] else "❌"

    if r["rule_severity"] == r["severity_expected"]:
        rule_correct += 1
    if r["llm_severity"] == r["severity_expected"]:
        llm_correct += 1

    print(f"{r['alarm_text'][:20]:<20} {r['severity_expected']:<12} {r['rule_severity']+rule_match:<12} {r['llm_severity']+llm_match:<12}")

total = len(results)
print("-" * 60)
print(f"Rule Engine Accuracy : {rule_correct}/{total}")
print(f"LLM (RAG) Accuracy   : {llm_correct}/{total}")

# Step 4 - Save full results
output_path = "../output/eval_result.json"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print(f"\nFull results saved to {output_path}")
