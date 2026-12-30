import os
from openai import OpenAI
import json
from tqdm import tqdm
from copy import deepcopy
import time
from datetime import datetime

from datasets import load_dataset

SYSTEM_PROMPT = ""
USER_PROMPT = ""


def construct_messages(post_example, comment_example):
    input_text = USER_PROMPT.format(
        title=post_example["title"],
        post=post_example["post"],
        comment=comment_example["comment"],
        judgment="Unacceptable" if comment_example["judgment"] == 0 else "Acceptable",
    ).strip()
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": input_text},
    ]


def gpt_batch_api(api_key, model_type, read_path, write_path, max_requests=50000):
    if not SYSTEM_PROMPT.strip() or not USER_PROMPT.strip():
        raise SystemExit("Set SYSTEM_PROMPT and USER_PROMPT before running.")

    all_examples = load_dataset("json", data_files=read_path)["train"]

    os.environ["OPENAI_API_KEY"] = api_key
    client = OpenAI()

    init_template = {
        "custom_id": None,
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {"model": model_type,
                 "messages": [],
                 "seed": 42}}



    # generate batch file
    batch_list = []
    for user_id, user_example in enumerate(tqdm(all_examples, desc="reading user_examples...")):
        if len(batch_list) >= max_requests:
            break

        post_examples = user_example["posts"]
        for post_id, post_example in enumerate(tqdm(post_examples[:], desc="reading post_examples...")):
            if len(batch_list) >= max_requests:
                break

            comment_examples = post_example['comments']
            for comment_id, comment_example in enumerate(tqdm(comment_examples[:], desc="reading comment_examples...")):
                if len(batch_list) >= max_requests:
                    break

                messages = construct_messages(post_example, comment_example)

                batch_template = deepcopy(init_template)

                batch_template["custom_id"] = f"user_{user_id}_post_{post_id}_comment_{comment_id}"
                batch_template["body"]["messages"] = messages

                batch_list.append(batch_template)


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


    # upload batch file
    with open(batch_input_path, "rb") as f:
        batch_input_file = client.files.create(
            file=f,
            purpose="batch"
        )


    # generate batch
    batch_input_file_id = batch_input_file.id

    batch = client.batches.create(
        input_file_id=batch_input_file_id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
        metadata={
            "description": "distribution generation"
        }
    )

    print()
    print("current batch id:", batch.id)
    print()


    # check batch status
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



    # retrieve batch results
    batch_result = client.batches.retrieve(batch.id)
    output_file_id = batch_result.output_file_id


    if output_file_id is None:
        raise RuntimeError("No output_file_id found. Batch may not have completed successfully.")

    print("output file id:", output_file_id)

    result = client.files.content(output_file_id).content


    # save file
    with open(os.path.join(data_dir, result_dir, "batch_output.jsonl"), "wb") as batch_file:
        batch_file.write(result)
        print()
        print("batch_output.jsonl saved!")


    # final save
    batch_output_path = os.path.join(data_dir, result_dir, "batch_output.jsonl")

    response_map = {}
    with open(batch_output_path, "r", encoding="utf-8") as batch_file:
        for line in batch_file:
            data = json.loads(line.strip())

            custom_id = data["custom_id"]

            response = data["response"]["body"]["choices"][0]["message"]["content"]
            response_map[custom_id] = response


    # 원본 examples에 comment별 결과 추가
    new_examples = []
    for user_id, user_example in enumerate(all_examples):
        new_user_example = dict(user_example)
        new_user_example["posts"] = []

        post_examples = user_example["posts"]

        for post_id, post_example in enumerate(post_examples):
            new_post_example = dict(post_example)
            new_post_example["comments"] = []

            comment_examples = post_example["comments"]

            for comment_id, comment_example in enumerate(comment_examples):
                new_comment_example = dict(comment_example)

                custom_id = f"user_{user_id}_post_{post_id}_comment_{comment_id}"

                new_comment_example["raw_distribution"] = response_map.get(custom_id)

                new_post_example["comments"].append(new_comment_example)
            new_user_example["posts"].append(new_post_example)
        new_examples.append(new_user_example)


    with open(write_path, "w", encoding="utf-8") as wf:
        json.dump(new_examples, wf, indent="\t", ensure_ascii=False)

    print()
    print(f"{write_path} saved!")
    print()


    return



api_key = ""

model_type = "gpt-4.1-mini-2025-04-14"

start = datetime.now()

# 데이터
root_dir = os.getcwd()

data_dir = os.path.join(root_dir, "data")
result_dir = os.path.join(root_dir, "results/domain_distribution/population")

read_file = "train-0_comments.json"
write_file = "distribution_train-0_population.json"

read_path = os.path.join(data_dir, read_file)
write_path = os.path.join(data_dir, result_dir, write_file)

gpt_batch_api(api_key, model_type, read_path, write_path)


end = datetime.now()
duration = end - start
print(f"total time: {duration.total_seconds()} seconds")
