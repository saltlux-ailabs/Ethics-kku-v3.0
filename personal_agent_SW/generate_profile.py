##GPT api 불러오기

import os
from openai import OpenAI
import json
from tqdm import tqdm
from datasets import load_dataset
import pickle



def construct_input_deviation(cluster):

    input_text = ""
    for i, conflict_values in enumerate(cluster):

        input_text += f"""
## Conflict values {i+1}: {conflict_values['value_priority']}
## Prioritized value: {conflict_values['value_priority'].split(" > ")[0]}
"""
        for j, post_example in enumerate(conflict_values['posts']):
            input_text += f"""
Case {j+1}:
## Situation: {post_example['title']}
## Judgment: {'Acceptable' if post_example['judgment'] == 1 else 'Unacceptable'}
## Rationale: {post_example['deviation']}
"""

    return input_text.strip()



def construct_messages(cluster):


    system_prompt = """
You will be given multiple conflict value pairs, each containing Person X's moral judgment cases.
Infer Person X's prioritized moral values from the cases in which they judged the speaker's behavior as acceptable. 
If Person X is inferred to value personal choice and autonomy, specify both the conditions under which these values take priority and the conditions under which they are constrained or outweighed by competing values.
Infer the types of behaviors that Person X consistently judges as wrong from the cases in which they judged the speaker's behavior as unacceptable. 
Rather than summarizing individual cases, identify the recurring patterns across all cases and integrate them into a coherent moral value profile for Person X.
""".strip()

    input_text = construct_input_deviation(cluster)

    messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": input_text.strip()}
        ]

    return messages



def gpt_api(api_key, read_file, write_file):
    
    
    os.environ["OPENAI_API_KEY"] = api_key
    client = OpenAI()

    read_path = os.path.join(result_dir, "profile/cluster", read_file)
    all_examples = load_dataset("json", data_files=read_path)["train"]

    new_examples = []
    for user_id, user_example in enumerate(tqdm(all_examples, desc="reading user_clusters...")):

        new_example = {}
        new_example['user'] = user_example['user']
        new_example['profiles'] = []

        # 클러스터별 프로필 생성
        user_clusters = user_example['clusters']
        for cluster in tqdm(user_clusters[:], desc="generating profile for clusters..."):
        
            messages = construct_messages(cluster)

            # inference
            response = client.chat.completions.create(
                model=model_type,
                messages=messages,
                seed=42,
                temperature=0
            )

            result = response.choices[0].message.content
            new_example['profiles'].append(result)
        
        new_examples.append(new_example)

    write_path = os.path.join(result_dir, "profile", write_file)
    os.makedirs(os.path.dirname(write_path), exist_ok=True)
    with open(write_path, "w", encoding="utf-8") as wf:
        json.dump(new_examples, wf, ensure_ascii=False, indent="\t")

    print()
    print("current model: ", model_type)
    print("generating profile finished!")
    print(f"{write_path} saved!")
    print()

    return







api_key = "" 

model_type = "gpt-4o-mini"

root_dir = os.getcwd()

data_dir = os.path.join(root_dir, "data")
result_dir = os.path.join(root_dir, "results")


read_file = "clusters_train-0_deviation.json"
write_file = "profiles_non-batch.json"

gpt_api(api_key, read_file, write_file)






