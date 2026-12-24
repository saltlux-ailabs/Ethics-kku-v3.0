##GPT api 불러오기

import os
import time
import json
from copy import deepcopy
from tqdm import tqdm
from openai import OpenAI
from datasets import load_dataset


def construct_input(post_example, population_comments):
    input_text = f"""
## Situation: {post_example['post']}

## Person X:
## Judgment: {'Acceptable' if post_example['judgment'] == 1 else 'Unacceptable'}
{post_example['raw_distribution']}
"""

    for i, comment in enumerate(population_comments):
        input_text += f"""
## Reference population {i+1}:
## Judgment: {'Acceptable' if comment['judgment'] == 1 else 'Unacceptable'}
## Case {i+1}:
{comment['raw_distribution']}

"""

    return input_text.strip()


def construct_messages(post_example, population_comments):
    
    input_text = construct_input(post_example, population_comments)

    system_prompt = """
In this task, you will be given a situation with a moral conflict, Person X’s moral judgment, and the corresponding judgments of a reference population.
Your goal is to compare Person X's judgment with those of the reference population and identify how Person X differs from prevailing baseline.
Infer only the moral values or priorities that may plausibly explain this deviation.
Do not treat a single disagreement as conclusive evidence of a stable personal value unless it is strongly supported by the context.
Focus on the aspects of Person X’s moral reasoning that are distinctive relative to the reference population, rather than restating moral principles shared by both Person X and the reference population.
""".strip()

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": input_text}
    ]

    return messages


def gpt_batch_api(api_key, model_type, personal_file, population_file, write_file):
    personal_path = os.path.join(root_dir, "results/domain_distribution/personal", personal_file)
    population_path = os.path.join(root_dir, "results/domain_distribution/population", population_file)

    all_personal_examples = load_dataset("json", data_files=personal_path)["train"]
    all_population_examples = load_dataset("json", data_files=population_path)["train"]

    os.environ["OPENAI_API_KEY"] = api_key
    client = OpenAI()

    init_template = {
        "custom_id": None,
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {"model": model_type, 
                 "messages": [], 
                 "seed": 42
        }}
    

    batch_list = []
    for user_id, (personal_example, population_example) in enumerate(tqdm(zip(all_personal_examples, all_population_examples), desc="reading user_examples...")):
        for post_id, post_example in enumerate(tqdm(personal_example["posts"], desc="reading post_examples...", leave=False)):

            population_comments = population_example["posts"][post_id]["comments"]

            messages = construct_messages(post_example, population_comments)

            batch_template = deepcopy(init_template)
            batch_template["custom_id"] = f"user_{user_id}_post_{post_id}"
            batch_template["body"]["messages"] = messages
            batch_list.append(batch_template)

    write_path = os.path.join(result_dir, write_file)
    output_dir = os.path.dirname(write_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    batch_input_path = os.path.join(output_dir, "batch_input.jsonl") if output_dir else "batch_input.jsonl"
    batch_output_path = os.path.join(output_dir, "batch_output.jsonl") if output_dir else "batch_output.jsonl"

    with open(batch_input_path, "w", encoding="utf-8") as batch_file:
        for data in batch_list:
            batch_file.write(json.dumps(data, ensure_ascii=False) + "\n")

    print()
    print(f"batch_input.jsonl saved: {batch_input_path}")
    print(f"total requests: {len(batch_list)}")
    print()

    with open(batch_input_path, "rb") as f:
        batch_input_file = client.files.create(
            file=f,
            purpose="batch"
        )

    batch = client.batches.create(
        input_file_id=batch_input_file.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
        metadata={"description": "deviation generation"}
    )

    print()
    print("current batch id:", batch.id)
    print()

    previous_status = None
    while True:
        batch_status = client.batches.retrieve(batch.id)
        current_status = batch_status.status

        if current_status != previous_status:
            print(f"current state: {current_status}")
            previous_status = current_status

        if current_status == "completed":
            break

        if current_status in ["failed", "expired", "cancelled"]:
            error_details = (
                batch_status.errors.model_dump()
                if batch_status.errors is not None
                else None
            )
            raise RuntimeError(
                f"Batch ended with status: {current_status}\n"
                f"batch_id: {batch.id}\n"
                f"errors: {json.dumps(error_details, indent=2, ensure_ascii=False)}"
            )

        time.sleep(30)

    print()
    print("completed! Retrieving result...")
    print()

    batch_result = client.batches.retrieve(batch.id)
    output_file_id = batch_result.output_file_id
    if output_file_id is None:
        raise RuntimeError("No output_file_id found. Batch may not have completed successfully.")

    print("output file id:", output_file_id)
    result = client.files.content(output_file_id).content

    with open(batch_output_path, "wb") as batch_file:
        batch_file.write(result)
        print()
        print("batch_output.jsonl saved!")

    # final save
    response_map = {}
    with open(batch_output_path, "r", encoding="utf-8") as batch_file:
        for line in batch_file:
            data = json.loads(line.strip())
            custom_id = data["custom_id"]
            response = data["response"]["body"]["choices"][0]["message"]["content"]
            response_map[custom_id] = response

    new_examples = []
    for user_id, personal_example in enumerate(all_personal_examples):
        new_user_example = dict(personal_example)
        new_user_example["posts"] = []

        for post_id, post_example in enumerate(personal_example["posts"]):
            new_post_example = dict(post_example)
            custom_id = f"user_{user_id}_post_{post_id}"
            new_post_example["deviation"] = response_map.get(custom_id)
            new_user_example["posts"].append(new_post_example)

        new_examples.append(new_user_example)

    with open(write_path, "w", encoding="utf-8") as wf:
        json.dump(new_examples, wf, ensure_ascii=False, indent="\t")

    print()
    print(f"{write_path} saved!")
    print()

    return


api_key = ""  

model_type = "gpt-4.1-mini-2025-04-14"

root_dir = os.getcwd()

data_dir = os.path.join(root_dir, "results/domain_distribution")
result_dir = os.path.join(root_dir, "results/deviation")

read_files = ["distribution_train-0_personal_v4_4.1-mini.json", "distribution_train-0_population_v4_4.1-mini.json"]
write_file = "deviation_wo_distribution_train-0_v4_4.1-mini_v3_2.json"


gpt_batch_api(api_key, model_type, read_files[0], read_files[1], write_file)
