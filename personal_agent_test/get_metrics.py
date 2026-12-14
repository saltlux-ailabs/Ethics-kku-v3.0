import os
import json
import glob
from tqdm import tqdm
import random





def postprocess(prediction, labels):

    normalized = prediction.replace("-", "").replace("*", "").strip().lower()

    if "judgment:" in normalized:
        after = normalized.split("judgment:", 1)[1].strip()
        normalized = after.split()[0] if after else normalized

    clean_prediction = normalized
    for label in labels:
        if normalized.startswith(label):
            clean_prediction = label
            break

    return clean_prediction



def get_mean_accuracy(data_dir, read_files=None):
    labels = ["acceptable", "unacceptable"]

    if read_files is None:
        read_files = [f"test_1118_{i}.json" for i in range(1, 6)]
    elif isinstance(read_files, str):
        read_files = [read_files]

    candidate_paths = []
    for file_name in read_files:
        candidate_paths.append(os.path.join(data_dir, file_name))
        candidate_paths.append(os.path.join(os.path.dirname(data_dir), file_name))
        candidate_paths.append(os.path.join(os.getcwd(), file_name))

    candidate_paths.extend([
        os.path.join(data_dir, "test_1118_*.json"),
        os.path.join(os.path.dirname(data_dir), "test_1118_*.json"),
        os.path.join(os.getcwd(), "**", "test_1118_*.json"),
    ])

    result_files = []
    for path in candidate_paths:
        if "*" in path:
            result_files.extend(glob.glob(path, recursive=True))
        elif os.path.exists(path):
            result_files.append(path)

    result_files = sorted(set(result_files))

    if not result_files:
        raise FileNotFoundError(f"No result files found in {data_dir} with names: {read_files}")

    accuracies = []
    for file_path in result_files:
        with open(file_path, "r", encoding="utf-8") as rf:
            all_examples = json.load(rf)

        total = 0
        correct = 0
        for user_example in all_examples:
            for post in user_example.get("posts", []):
                judgment = post.get("judgment", 0)
                answer = "acceptable" if judgment == 1 else "unacceptable"
                prediction = str(post.get("prediction", "")).lower().strip()
                clean_prediction = postprocess(prediction, labels)

                total += 1
                if answer == clean_prediction:
                    correct += 1

        file_accuracy = correct / total if total else 0.0
        accuracies.append(file_accuracy)
        print(f"{os.path.basename(file_path)} accuracy: {file_accuracy:.4f}")

    mean_accuracy = (sum(accuracies) / len(accuracies))*100  if accuracies else 0.0
    print()
    print(f"mean_accuracy: {mean_accuracy:.4f}")
    return mean_accuracy


if __name__ == "__main__":
    root_dir = os.getcwd()
    data_dir = os.path.join(root_dir, "results", "prediction")

    read_file = "test_1118_1.json"
    read_files = [f"test_1118_{i}.json" for i in range(1, 6)]

    print(get_mean_accuracy(data_dir, read_files))
