import json
import os
from tqdm import tqdm
import re
from collections import defaultdict
import random
import pickle


def postproc_personal_distribution(read_file, write_file):

    with open(os.path.join(data_dir, "domain_distribution/personal", read_file), "r", encoding="utf-8") as rf:
        all_examples = json.load(rf)
    


    pattern = re.compile(r"^##\s*(personal|social-conventional|moral):\s*\n\s*score:\s*([0-9]*\.?[0-9]+)", re.MULTILINE)

    new_examples = []
    for user_id, user_example in enumerate(tqdm(all_examples, desc="reading user_examples...")):

        new_example = {}
        new_example['user'] = user_example['user']
        new_example['posts'] = []

        post_examples = user_example['posts']

        for post_id, post_example in enumerate(tqdm(post_examples[:], desc="reading post_examples...")):

            distribution = post_example.get('raw_distribution', '')
            matches = re.findall(pattern, distribution)

            result = {}
            for domain, score in matches:
                result[domain] = float(score)

            post_example['distribution'] = result

            new_example['posts'].append(post_example)
        
        new_examples.append(new_example)
    
    write_path = os.path.join(data_dir, "domain_distribution/personal", write_file)
    with open(write_path, "w", encoding="utf-8") as wf:
        json.dump(new_examples, wf, indent="\t", ensure_ascii=False)
    
    print()
    print(f"{write_path} saved!")

    exit()
    return


def postproc_personal_distribution_v2(read_file, write_file):
    """Extract each domain score from the v2 personal distribution output."""

    read_path = os.path.join(data_dir, "domain_distribution/personal", read_file)
    with open(read_path, "r", encoding="utf-8") as rf:
        all_examples = json.load(rf)

    # v2 format examples:
    # ``- Social-conventional domain: 0.2``
    # ``"social_conventional_domain": 0.2``
    text_pattern = re.compile(
        r"^\s*[-*]*\s*\**(personal|social-conventional|moral)\s+domain\**\s*:\s*"
        r"(?:[A-Za-z]+\s*\()?([0-9]*\.?[0-9]+)(?:\s*/\s*10)?\)?",
        re.IGNORECASE | re.MULTILINE,
    )
    json_pattern = re.compile(
        r'["\'](personal_domain|social_conventional_domain|moral_domain|'
        r'personal|social_conventional|social-conventional|moral)["\']\s*:\s*([0-9]*\.?[0-9]+)',
        re.IGNORECASE,
    )

    new_examples = []
    for user_example in tqdm(all_examples, desc="reading user_examples..."):
        new_example = {"user": user_example["user"], "posts": []}

        for post_example in tqdm(user_example["posts"], desc="reading post_examples..."):
            new_post_example = dict(post_example)
            raw_distribution = new_post_example.get("raw_distribution", "") or ""
            distribution = {
                domain.lower(): float(score)
                for domain, score in text_pattern.findall(raw_distribution)
            }
            distribution.update({
                domain.lower().removesuffix("_domain").replace("_", "-"): float(score)
                for domain, score in json_pattern.findall(raw_distribution)
            })
            new_post_example["distribution"] = distribution
            new_example["posts"].append(new_post_example)

        new_examples.append(new_example)

    write_path = os.path.join(data_dir, "domain_distribution/personal", write_file)
    with open(write_path, "w", encoding="utf-8") as wf:
        json.dump(new_examples, wf, indent="\t", ensure_ascii=False)

    print()
    print(f"{write_path} saved!")

    exit()
    return




def postproc_population_distribution(read_file, write_file):

    with open(os.path.join(data_dir, "domain_distribution/population", read_file), "r", encoding="utf-8") as rf:
        all_examples = json.load(rf)
    

    pattern = r"##\s*([\w-]+):\s*\n\s*([0-9]*\.?[0-9]+)"

    new_examples = []
    for user_id, user_example in enumerate(tqdm(all_examples, desc="reading user_examples...")):

        new_example = {}
        new_example["user"] = user_example["user"]
        new_example["posts"] = []

        post_examples = user_example["posts"]

        for post_id, post_example in enumerate(tqdm(post_examples[:], desc="reading post_examples...")):

            new_post_example = dict(post_example)

            comment_examples = post_example.get("comments", [])
            new_comment_examples = []

            sum_distribution = defaultdict(float)
            count_distribution = defaultdict(int)

            for comment_id, comment_example in enumerate(comment_examples):
                new_comment_example = dict(comment_example)

                raw_distribution = new_comment_example.get("raw_distribution")
                result = {key: float(value) for key, value in re.findall(pattern, raw_distribution)}

                # comment별 distribution 저장
                new_comment_example["distribution"] = result

                for key, value in result.items():
                    sum_distribution[key] += value
                    count_distribution[key] += 1

                new_comment_examples.append(new_comment_example)

            new_post_example["comments"] = new_comment_examples

            # post별 comment raw_distribution들의 평균
            avg_distribution = {key: sum_distribution[key] / count_distribution[key] for key in sum_distribution if count_distribution[key] > 0}

            new_post_example["avg_distribution"] = avg_distribution

            new_example["posts"].append(new_post_example)
        new_examples.append(new_example)


    write_path = os.path.join(data_dir, "domain_distribution/population", write_file)

    with open(write_path, "w", encoding="utf-8") as wf:
        json.dump(new_examples, wf, indent="\t", ensure_ascii=False)

    print()
    print(f"{write_path} saved!")

    return


def postproc_population_distribution_v2(read_file, write_file):
    """Extract v2 domain scores per comment and average them per post."""

    read_path = os.path.join(data_dir, "domain_distribution/population", read_file)
    with open(read_path, "r", encoding="utf-8") as rf:
        all_examples = json.load(rf)

    # v2 format examples:
    # ``- Social-conventional domain: 0.2``
    # ``"social_conventional_domain": 0.2``
    text_pattern = re.compile(
        r"^\s*[-*]*\s*\**(personal|social-conventional|moral)\s+domain\**\s*:\s*"
        r"(?:[A-Za-z]+\s*\()?([0-9]*\.?[0-9]+)(?:\s*/\s*10)?\)?",
        re.IGNORECASE | re.MULTILINE,
    )
    json_pattern = re.compile(
        r'["\'](personal_domain|social_conventional_domain|moral_domain|'
        r'personal|social_conventional|social-conventional|moral)["\']\s*:\s*([0-9]*\.?[0-9]+)',
        re.IGNORECASE,
    )

    new_examples = []
    for user_example in tqdm(all_examples, desc="reading user_examples..."):
        new_example = {"user": user_example["user"], "posts": []}

        for post_example in tqdm(user_example["posts"], desc="reading post_examples..."):
            new_post_example = dict(post_example)
            new_comment_examples = []
            sum_distribution = defaultdict(float)
            count_distribution = defaultdict(int)

            for comment_example in post_example.get("comments", []):
                new_comment_example = dict(comment_example)
                raw_distribution = new_comment_example.get("raw_distribution", "") or ""
                distribution = {
                    domain.lower(): float(score)
                    for domain, score in text_pattern.findall(raw_distribution)
                }
                distribution.update({
                    domain.lower().removesuffix("_domain").replace("_", "-"): float(score)
                    for domain, score in json_pattern.findall(raw_distribution)
                })
                new_comment_example["distribution"] = distribution

                for domain, score in distribution.items():
                    sum_distribution[domain] += score
                    count_distribution[domain] += 1

                new_comment_examples.append(new_comment_example)

            new_post_example["comments"] = new_comment_examples
            new_post_example["avg_distribution"] = {
                domain: total / count_distribution[domain]
                for domain, total in sum_distribution.items()
                if count_distribution[domain] > 0
            }
            new_example["posts"].append(new_post_example)

        new_examples.append(new_example)

    write_path = os.path.join(data_dir, "domain_distribution/population", write_file)
    with open(write_path, "w", encoding="utf-8") as wf:
        json.dump(new_examples, wf, indent="\t", ensure_ascii=False)

    print()
    print(f"{write_path} saved!")

    exit()
    return


def _normalize_judgment(value):
    if value is None:
        return None

    if isinstance(value, dict):
        for key in ("judgment", "label", "prediction"):
            if key in value and value[key] is not None:
                value = value[key]
                break
        else:
            return None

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


def postproc_prediction(input_path, output_path=None):
    """Extract judgment values from model prediction JSON and overwrite prediction fields."""

    read_path = os.path.join(data_dir, "prediction", input_path)
    print(read_path)
    with open(read_path, "r", encoding="utf-8") as rf:
        data = json.load(rf)

    if isinstance(data, list):
        users = data
    elif isinstance(data, dict):
        users = data.get("users", data.get("data", []))
        if not users:
            users = [data]
    else:
        raise TypeError(f"Unsupported JSON type for prediction file: {type(data)}")

    new_examples = []
    for user in users:
        if not isinstance(user, dict):
            continue

        new_user = dict(user)
        posts = user.get("posts", [])
        new_posts = []

        for post in posts:
            if not isinstance(post, dict):
                continue

            new_post = dict(post)
            new_post["prediction"] = _normalize_judgment(post.get("prediction"))
            new_posts.append(new_post)

        new_user["posts"] = new_posts
        new_examples.append(new_user)

    # if output_path is None:
    output_path = os.path.splitext(input_path)[0] + "_postproc.json"
    write_path = os.path.join(data_dir, "prediction", output_path)
    print(write_path)
    with open(write_path, "w", encoding="utf-8") as wf:
        json.dump(new_examples, wf, ensure_ascii=False, indent=2)

    print(f"{output_path} saved!")
    return new_examples


def postproc_predition(input_path, output_path=None):
    """Backward-compatible typo alias for postproc_prediction."""
    return postproc_prediction(input_path, output_path)


def random_sample(read_file, write_file):

    read_path = os.path.join(data_dir, "domain_distribution/personal", read_file)
    with open(read_path, "r", encoding="utf-8") as rf:
        all_examples = json.load(rf)

    
    all_posts = [user_example['posts'] for user_example in all_examples]
    all_posts = sum(all_posts, [])

    pos_examples, neg_examples = [], []
    for post_id, post_example in enumerate(tqdm(all_posts, desc="sampling post examples...")):

        judgment = post_example['judgment']

        if judgment == 0:
            neg_examples.append(post_example)
        else:
            pos_examples.append(post_example)
    
    new_examples = []

    random.seed(42)
    sample_pos_examples = random.sample(pos_examples, 500)
    sample_neg_examples = random.sample(neg_examples, 500)

    new_examples.extend(sample_pos_examples)
    new_examples.extend(sample_neg_examples)


    write_path = os.path.join(data_dir, "fidelity", write_file)
    with open(write_path, "w", encoding="utf-8") as wf:
        json.dump(new_examples, wf, indent="\t", ensure_ascii=False)
    
    print()
    print(f"{write_path} saved!")


    return

def postproc_post_information(read_file, write_file):

    read_path = os.path.join(data_dir, "domain_distribution/personal", read_file)
    with open(read_path, "r", encoding="utf-8") as rf:
        all_examples = json.load(rf)
    
    new_examples = []
    for user_id, user_example in enumerate(tqdm(all_examples[:], desc="reading user examples...")):

        new_example = {"user": user_example['user'], "posts": []}
        
        post_examples = user_example['posts']

        for post_id, post_example in enumerate(tqdm(post_examples[:], desc="postprocessing situation-behavior information...")):
            post_dict = dict(post_example)

            raw_post_information = post_example['post_information'].lower().strip()
            str_situation, str_behavior = raw_post_information.split("## behavior: ")

            new_information = " ".join([str_situation.strip(), str_behavior.strip()])
            post_dict['post_information'] = new_information

            new_example['posts'].append(post_dict)

        new_examples.append(new_example)
    
    write_path = os.path.join(data_dir, "domain_distribution/personal", write_file)
    with open(write_path, "w", encoding="utf-8") as wf:
        json.dump(new_examples, wf, indent="\t", ensure_ascii=False)
    
    print()
    print(f"{write_path} saved!")
    exit()
    return


def postproc_user_clusters(cluster_file, read_file, write_file):
    from datasets import load_dataset

    cluster_path = os.path.join(data_dir, "profile/cluster", cluster_file)
    with open(cluster_path, "rb") as cluster_f:
        all_clusters = pickle.load(cluster_f)

    read_path = os.path.join(data_dir, "deviation", read_file)
    all_examples = load_dataset("json", data_files=read_path)["train"]


    new_examples = []
    for i in tqdm(range(len(all_examples)), desc="preprocessing user clusters..."):
        curr_user = f"AUTHOR-{i}"
        
        # 사용자별 
        new_example = {"user": curr_user, "profiles": []}
        user_clusters = []
        for cluster_user, cluster in all_clusters.items():
            if cluster_user[0] == curr_user:
                user_clusters.append(cluster)

        user_examples = []
        for user_example in all_examples:
            if user_example['user'] == curr_user:
                user_examples = user_example['posts']
        
        # 각 클러스터마다 프로필 생성
        for curr_cluster in user_clusters:
            for value_example in curr_cluster:
                
                avg_distribution = {"personal": 0, "social-conventional": 0, "moral": 0}
                cluster_examples = []
                for post_id in value_example['member_sids']:
                    for post_example in user_examples:
                        if post_example['post_id'] == post_id:
                            # avg_distribution['personal'] += post_example['distribution']['personal']
                            # avg_distribution['social-conventional'] += post_example['distribution']['social-conventional']
                            # avg_distribution['moral'] += post_example['distribution']['moral']
                            
                            cluster_examples.append(post_example)

                # avg_distribution = {domain: distribution / len(value_example['member_sids']) for domain, distribution in avg_distribution.items()}
                # value_example['avg_distribution'] = avg_distribution
                value_example['posts'] = cluster_examples

                # del value_example['domain_distribution']
        
        new_example = {"user": curr_user, "clusters": user_clusters}
        new_examples.append(new_example)
        
    write_path = os.path.join(data_dir, "profile/cluster", write_file)
    with open(write_path, "w", encoding="utf-8") as wf:
        json.dump(new_examples, wf, indent="\t", ensure_ascii=False)
    
    print()
    print(f"{write_path} saved!")
    exit()

    return






if __name__ == "__main__":
    root_dir = os.getcwd()
    data_dir = os.path.join(root_dir, "results")

    cluster_file = "profiles_postinfo_dbscan_group_v4_max20_4.1-mini.pkl"
    read_file = "test_4.1-mini_v30_claude-sonnet-5_2.json"  
    write_file = "clusters_train-0_deviation_wo_distribution_v4_4.1-mini_v3.json"

    # read_file = "distribution_train-0_population_v3.json"
    # write_file = "distribution_train-0_population_v3_postproc.json"

    # postproc_personal_distribution_v2(read_file, write_file)  # v2 개인의 domain distribution 후처리
    # postproc_population_distribution_v2(read_file, write_file)  # v2 평균의 domain distribution 후처리

    # postproc_user_clusters(cluster_file, read_file, write_file)  # 사용자별 클러스터 후처리  profiles_postinfo_group.pkl, distribution_train-0_personal.json -> clusters_train-0_postinfo.json

    postproc_prediction(read_file, write_file)  # 판단 결과 후처리