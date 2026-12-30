##GPT api 불러오기

import os
from openai import OpenAI
import json
from tqdm import tqdm
from datasets import load_dataset
import pickle

SYSTEM_PROMPT = ""
USER_PROMPT = ""
POST_TEMPLATE = ""


def construct_input_deviation(cluster):
    sections = []
    for i, conflict in enumerate(cluster, start=1):
        priority = conflict["value_priority"]
        posts = []
        for j, post in enumerate(conflict["posts"], start=1):
            posts.append(POST_TEMPLATE.format(
                index=j,
                title=post["title"],
                judgment="Acceptable" if post["judgment"] == 1 else "Unacceptable",
                deviation=post["deviation"],
            ))
        sections.append(USER_PROMPT.format(
            index=i,
            value_priority=priority,
            top_value=priority.split(" > ")[0],
            posts="\n".join(posts),
        ))
    return "\n".join(sections).strip()


def construct_messages(cluster):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": construct_input_deviation(cluster)},
    ]


def gpt_api(api_key, read_file, write_file):
    if not all(text.strip() for text in (SYSTEM_PROMPT, USER_PROMPT, POST_TEMPLATE)):
        raise SystemExit("Set SYSTEM_PROMPT, USER_PROMPT and POST_TEMPLATE before running.")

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
