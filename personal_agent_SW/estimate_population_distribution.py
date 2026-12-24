import os
from openai import OpenAI
import json
from tqdm import tqdm
from copy import deepcopy
import time 
from datetime import datetime

from datasets import load_dataset


def construct_messages(post_example, comment_example):

    judgment = comment_example['judgment']
    judgment_label = "Acceptable"

    if judgment == 0:
        judgment_label = "Unacceptable"

    system_prompt = """
You are a research assistant analyzing the reasons Person X gives for a judgment. \
Given a post, Person X's comment, and a judgment label, estimate the social domain distribution of the reasons supporting that judgment. The label evaluates the post author's behavior.

## Domain Criteria:
- Moral: Harm, welfare, fairness, rights, or responsibilities grounded in these concerns.
- Social-conventional: Customs, etiquette, role expectations, authority, or institutional rules.
- Personal: Preferences, tastes, or treating the matter as the individual's own decision.

Classify by the justification, not keywords. Social relationships do not by themselves imply social-conventional reasoning, nor do personal experiences or feelings imply personal reasoning. Distinguish obligations grounded in harm, fairness, or rights from customary role expectations, and personal choice from objections grounded in rights violations.

## Instructions
- Briefly summarize the conflict surrounding the target behavior: who disagrees with whom, about what, and what the post author did or proposes to do. Use only information stated in the post; do not infer motives or frame the conflict as a clash between domains. Treat this summary as context, not as evidence of Person X's reasons.
- Identify the specific post-author behavior being evaluated. Preserve who did what to whom, including negation and whether actions occurred or were only planned. Keep the provided judgment label unchanged.
- Read the whole comment and summarize its distinct core justifications before selecting quotes. Merge passages expressing the same justification. Retain multiple reasons only when they make distinct, central contributions; do not create a separate reason for every quote.
- Use only justifications Person X adopts. The post provides context, not missing reasons. Include implicit support or criticism of others only when its connection to the target judgment is supported by the comment in context. Do not invent that connection or include unrelated advice and rejected reasons.
- Assign each core justification a domain and briefly explain how it supports the target judgment. Attach exact, continuous quotes as evidence; keep separate passages separate. Several quotes may support one reason.
- Estimate one final score per domain over the selected core justifications. When estimable, scores must range from 0 to 1 and sum to 1. Weight contributions, not quote counts, length, or confidence. Give domains without a selected core reason 0.
- Do not double-count reasons or split scores merely to express classification uncertainty. If the target or justifications are too unclear, the comment clearly contradicts the label, or domain classification is not meaningful, set all scores to null and explain why. Preserve the label and identifiable evidence.
- Record circumstances explicitly stated in the comment that qualify when the judgment applies or changes. Do not infer reversed judgments or long-term value priorities.
""".strip()


    input_text = f"""
## Title: {post_example['title']}
## Post: {post_example['post']}

## Comment: {comment_example['comment']} 

## Judgment: {judgment_label}
""".strip()
    
    
    messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": input_text}
        ]

    return messages


def gpt_batch_api(api_key, model_type, read_path, write_path, max_requests=50000):

    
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
