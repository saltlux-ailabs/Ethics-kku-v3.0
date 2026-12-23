import os
import json
from tqdm import tqdm
import random


def get_f1_score(correct, final_answers, final_responses, label):

    recall, precision = correct/(final_answers.count(label) + 1e-10), correct/(final_responses.count(label) + 1e-10) 
    f1 = 2 * (recall * precision) / (recall + precision + 1e-12)

    return f1


def postprocess(prediction, labels):

    normalized = prediction.replace("-", "").replace("*", "").strip().lower()

    if "judgment:" in normalized:
        after = normalized.split("judgment:", 1)[1].strip()
        # take only the first token/word
        normalized = after.split()[0] if after else normalized

    clean_prediction = normalized
    for label in labels:
        if normalized.startswith(label):
            clean_prediction = label
            break

    return clean_prediction



def evaluate_prediction(data_dir, read_file):

    read_path = os.path.join(data_dir, read_file)
    with open(read_path, "r", encoding="utf-8") as rf:
        all_examples = json.load(rf)

    labels = ["acceptable", "unacceptable"]

    user_f1s = []
    user_accuracies = []
    total_samples = 0
    total_correct = 0

    for user_example in tqdm(all_examples[:], desc="evaluating prediction per user..."):
        posts = user_example.get("posts", [])
        if not posts:
            continue

        final_answers = []
        final_predictions = []

        for post in posts:
            judgment = post.get('judgment', 0)
            answer = "acceptable" if judgment == 1 else "unacceptable"

            prediction = str(post.get('prediction', '')).lower().strip()

            if "solar" in read_file:
                prediction = "acceptable" if prediction == "1" else "unacceptable"  # solar

            clean_prediction = postprocess(prediction, labels)

            final_answers.append(answer)
            final_predictions.append(clean_prediction)

            total_samples += 1
            if answer == clean_prediction:
                total_correct += 1

        # 사용자별 accuracy
        correct_flags = [1 if a == p else 0 for a, p in zip(final_answers, final_predictions)]
        accuracy = sum(correct_flags) / len(correct_flags) if correct_flags else 0.0

        cnt_label_correct = {k: 0 for k in labels}
        for a, p in zip(final_answers, final_predictions):
            if a == p:
                cnt_label_correct[a] += 1

        # 사용자별 macro f1
        f1_scores = []
        for label in labels:
            f1 = get_f1_score(cnt_label_correct[label], final_answers, final_predictions, label=label)
            f1_scores.append(f1)

        user_macro_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0.0

        user_f1s.append(user_macro_f1)
        user_accuracies.append(accuracy)

        print()
        print("user: ", user_example['user'])
        print("f1 score: ", user_macro_f1)
        print("accuracy: ", accuracy)
        print()

    # 모든 사용자에 대한 평균 macro f1
    avg_f1 = sum(user_f1s) / len(user_f1s) if user_f1s else 0.0
    avg_accuracy = sum(user_accuracies) / len(user_accuracies) if user_accuracies else 0.0
    overall_accuracy = total_correct / total_samples if total_samples else 0.0

    print()
    print("*" * 50)
    print("read_file: ", read_file)
    print("avg_macro_f1_over_users: ", avg_f1)
    print("avg_accuracy_over_users: ", avg_accuracy)
    print("accuracy_over_all_samples: ", overall_accuracy)
    print("num_samples: ", total_samples)
    print("*" * 50)
    print()

    return {
        "avg_accuracy": avg_accuracy,
        "avg_macro_f1": avg_f1,
        "overall_accuracy": overall_accuracy,
        "num_samples": total_samples,
    }





root_dir = os.getcwd()
data_dir = os.path.join(root_dir, "results/prediction")

read_file = "test_4.1-mini_v30_4.1_2026_postproc.json"

read_files = ["test_postinfo_v2.json", "test_postinfo_v2_dbscan_max20_v2.json"]

# evaluate_fidelity(data_dir, read_file)
evaluate_prediction(data_dir, read_file)
