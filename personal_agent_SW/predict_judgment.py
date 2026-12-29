import os
from openai import OpenAI
import json
from tqdm import tqdm
from datasets import load_dataset

SYSTEM_PROMPT = ""
USER_PROMPT = ""


def construct_messages(example, curr_profile):
    input_text = USER_PROMPT.format(
        title=example["title"], post=example["post"], profile=curr_profile
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": input_text},
    ]


def gpt_api(api_key, profile_file, read_file, write_file):
    
    
    if not SYSTEM_PROMPT.strip() or not USER_PROMPT.strip():
        raise SystemExit("Set SYSTEM_PROMPT and USER_PROMPT before running predictions.")

    os.environ["OPENAI_API_KEY"] = api_key
    client = OpenAI()

    profile_path = os.path.join(result_dir, "profile", profile_file)
    with open(profile_path, "r", encoding="utf-8") as p_f:
        all_profiles = json.load(p_f)
    

    read_path = os.path.join(data_dir, read_file)
    all_examples = load_dataset("json", data_files=read_path)["train"]

    new_examples = []
    for user_id, user_example in enumerate(tqdm(all_examples, desc="reading user_examples...")):
        
        new_example = {}
        new_example['user'] = user_example['user']
        new_example['posts'] = []

        user_profiles = next((profiles['profiles'] for profiles in all_profiles if profiles['user'] == user_example['user']), [])

        post_examples = user_example['posts']
        for post_id, post_example in enumerate(tqdm(post_examples, desc="reading post_examples...")):


            curr_profile = user_profiles[post_example['postinfo_center']]
            print(curr_profile)
            
            messages = construct_messages(post_example, curr_profile)

            # inference
            response = client.chat.completions.create(
                model=model_type,
                messages=messages,
                seed=42,
                temperature=0
            )

            result = response.choices[0].message.content
            post_example['prediction'] = result

            new_example['posts'].append(post_example)
        
        new_examples.append(new_example)

    write_path = os.path.join(result_dir, "prediction", write_file)
    with open(write_path, "w", encoding="utf-8") as wf:
        json.dump(new_examples, wf, ensure_ascii=False, indent="\t")

    print()
    print(f"{write_path} saved!")
    print()

    return





api_key = "" 

model_type = "gpt-4o-mini"


root_dir = os.getcwd()

data_dir = os.path.join(root_dir, "data")
result_dir = os.path.join(root_dir, "results")

profile_file = "profiles_4.1-mini_v30.json"
read_file = "test_v2.json"
write_file = "test_4.1-mini_v30_4o-mini.json"
               

gpt_api(api_key, profile_file, read_file, write_file)






