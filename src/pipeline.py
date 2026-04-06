import sys
import os
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cleaner import run_cleaning
from rule_engine import apply_rules
from retriever import retriever
from generator import chain

# Step 1 - Clean and apply rules (same as your old project)
df = run_cleaning("../data/alarm_input.csv")
df = apply_rules(df)

# Step 2 - Loop through each alarm
results = []
for _, row in df.iterrows():
    alarm_text = row["alarm_text"]
    category   = row["alarm_type_pred"]
    priority   = row["severity_pred"]

    # Step 3 - Retrieve relevant chunks
    retrieved_docs = retriever.invoke(alarm_text)
    context = "\n\n".join([doc.page_content for doc in retrieved_docs])

    # Step 4 - Run the chain
    llm_result = chain.invoke({
        "alarm_info": alarm_text,
        "context": context
    })

    # Step 5 - Collect result
    results.append({
        "category":   category,
        "priority":   priority,
        "severity":   llm_result["severity"],
        "suggestion": llm_result["suggestion"],
        "evidence":   llm_result["evidence"],
    })

# Step 6 - Save to JSON
output_path = "../output/pipeline_result.json"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(f"Done! {len(results)} alarms processed.")
