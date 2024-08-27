import pandas as pd

df = pd.read_csv("/Users/zhaozesen/Desktop/SchoolWork/SS24/router_by_spare_time/routerbench/output.csv")
df = df.drop(columns=["gpt-3.5-turbo-1106|model_response","claude-instant-v1|model_response","claude-v1|model_response","claude-v2|model_response",
                      "gpt-4-1106-preview|model_response","meta/llama-2-70b-chat|model_response","mistralai/mixtral-8x7b-chat|model_response",
                      "zero-one-ai/Yi-34B-Chat|model_response","WizardLM/WizardLM-13B-V1.2|model_response",
                      "meta/code-llama-instruct-34b-chat|model_response","mistralai/mistral-7b-chat|model_response",
                      "gpt-3.5-turbo-1106|total_cost","claude-instant-v1|total_cost","claude-v1|total_cost",
                      "claude-v2|total_cost","gpt-4-1106-preview|total_cost","meta/llama-2-70b-chat|total_cost","mistralai/mixtral-8x7b-chat|total_cost"
                      ,"zero-one-ai/Yi-34B-Chat|total_cost","WizardLM/WizardLM-13B-V1.2|total_cost","meta/code-llama-instruct-34b-chat|total_cost",
                      "mistralai/mistral-7b-chat|total_cost","sample_id","eval_name"])
df.to_csv("/Users/zhaozesen/Desktop/SchoolWork/SS24/router_by_spare_time/routerbench/output_filtered.csv",index=False)