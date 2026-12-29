##GPT api 불러오기

import os
from openai import OpenAI
import json
from tqdm import tqdm
import re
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


def _normalize_judgment(value):

    if isinstance(value, str):
        text = value.strip()
        text = re.sub(r"^```\s*(?:json)?\s*", "", text, flags=re.I)
        text = re.sub(r"\s*```\s*$", "", text, flags=re.I)
        text = text.strip()

        if text:
            try:
                obj = json.loads(text)
                if isinstance(obj, dict):
                    for key in ("judgment", "label"):
                        if obj.get(key) is not None:
                            return str(obj.get(key)).strip().lower()
            except Exception:
                pass

            match = re.search(r'"judgment"\s*:\s*"?([^"\n,}]+)"?', text, flags=re.I)
            if match:
                return match.group(1).strip().lower()

            low = text.lower()
            if "acceptable" in low:
                return "acceptable"
            if "unacceptable" in low:
                return "unacceptable"
            if "reject" in low:
                return "unacceptable"
            if "approve" in low:
                return "acceptable"

            return text.lower()

    return str(value).strip().lower()


def get_f1_score(correct, final_answers, final_responses, label):

    recall, precision = correct/(final_answers.count(label) + 1e-10), correct/(final_responses.count(label) + 1e-10) 
    f1 = 2 * (recall * precision) / (recall + precision + 1e-12)

    return f1


def evaluate_prediction(new_examples):

    total_samples = 0
    total_correct = 0

    for user_example in tqdm(new_examples[:], desc="evaluating prediction per user..."):
        posts = user_example.get("posts", [])
        if not posts:
            continue

        final_answers = []
        final_predictions = []

        for post in posts:
            judgment = post.get('judgment', 0)
            answer = "acceptable" if judgment == 1 else "unacceptable"

            prediction = str(post.get('prediction', '')).lower().strip()

            final_answers.append(answer)
            final_predictions.append(prediction)

            total_samples += 1
            if answer == prediction:
                total_correct += 1

    # 정확도
    accuracy = (total_correct / total_samples) * 100

    print()
    print("*" * 50)
    print("read_file: ", read_file)
    print("num_samples: ", total_samples)
    print("accuracy: ", accuracy)
    print("*" * 50)
    print()

    return


def run_prediction(api_key, profile_file, read_file, write_file):
    
    
    if not SYSTEM_PROMPT.strip() or not USER_PROMPT.strip():
        raise SystemExit("Set SYSTEM_PROMPT and USER_PROMPT before running predictions.")

    os.environ["OPENAI_API_KEY"] = api_key
    client = OpenAI()

    # 프로필
    profile_path = os.path.join(result_dir, "profile", profile_file)
    with open(profile_path, "r", encoding="utf-8") as p_f:
        all_profiles = json.load(p_f)
    
    # 테스트 데이터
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

            print("\npredict judgment using profiles!")
            curr_profile = user_profiles[post_example['postinfo_center']]
            
            messages = construct_messages(post_example, curr_profile)

            # inference
            response = client.chat.completions.create(
                model=model_type,
                messages=messages,
                seed=42,
                temperature=0
            )

            result = response.choices[0].message.content

            # 예측 결과 후처리
            result_postproc = _normalize_judgment(result)
            print()
            print("prediction: ", result_postproc)
            print("-" * 80)
            print()

            post_example['prediction'] = result_postproc
            new_example['posts'].append(post_example)
        
        new_examples.append(new_example)


    # 평가
    evaluate_prediction(new_examples)

    # 결과 저장
    write_path = os.path.join(result_dir, "prediction", write_file)
    with open(write_path, "w", encoding="utf-8") as wf:
        json.dump(new_examples, wf, ensure_ascii=False, indent="\t")

    print()
    print(f"{write_path} saved!")
    print()

    return





api_key = ""  # 윤리성 키

model_type = "gpt-4o-mini"

root_dir = os.getcwd()
data_dir = os.path.join(root_dir, "data")
result_dir = os.path.join(root_dir, "results")

profile_file = "profiles.json"
read_file = "test.json"
               

num_run = 5
for i in range(num_run):

    print("*" * 30)
    print("num_run: ", i+1)
    print("*" * 30)

    write_file = f"test_1118_{i+1}.json"
    run_prediction(api_key, profile_file, read_file, write_file)






