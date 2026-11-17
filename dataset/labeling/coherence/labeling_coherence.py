"""Evaluate dataframe posts using a locally downloaded Qwen3.8-27B.

Model loading reference: https://huggingface.co/Qwen/Qwen3.8-27B
"""
import os.path

import pandas as pd
import re
import json
import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor
import argparse
from sklearn.metrics import cohen_kappa_score

from coherence_prompt import prompt
from transformers import LogitsProcessor, LogitsProcessorList

class CheckScores(LogitsProcessor):
    def __call__(self, input_ids, scores):
        invalid = (
            torch.isnan(scores).any()
            or torch.isposinf(scores).any()
            or not torch.isfinite(scores).any(dim=-1).all()
        )
        if invalid:
            raise RuntimeError(
                "Invalid generation scores: check dtype, kernels, "
                "model weights, and library compatibility."
            )
        return scores

MAX_NEW_TOKENS = 512  # Adjust for the response format specified in your prompt.


def extract_json(text):
    text = text.replace("\_", "_")
    match = re.findall(r'\{[^{}]*\}', text, re.DOTALL)[-1]
    t = json.loads(match)
    return t


def load_model(model_path):
    """Load the processor and model once, distributing weights automatically."""
    if not model_path:
        raise ValueError("Set MODEL_PATH to the downloaded model directory.")

    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForMultimodalLM.from_pretrained(model_path, dtype="auto", device_map="auto", local_files_only=True)
    model.eval()
    return processor, model


@torch.inference_mode()
def evaluate_coherence(post, processor, model, username, bio, nationality, state, gender, ethnicity, religion, political_leaning,
                       interests, age_interval, profession, instruction, max_new_tokens=MAX_NEW_TOKENS):
    """Return the generated evaluation without imposing a label schema."""
    messages = [
        {"role": "system", "content": prompt.format(username, bio, nationality, state, gender, ethnicity, religion, political_leaning,
                                                    interests, age_interval, profession, instruction)},
        {"role": "user", "content": "What is 2+2?"}#[{"type": "text", "text": post}]},
    ]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
    ).to(model.device)
    output = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        logits_processor=LogitsProcessorList([CheckScores()]),
    )
    # Decode only the response, excluding the prompt tokens.
    response_tokens = output[0, inputs["input_ids"].shape[-1]:]
    print("Generated token IDs:", response_tokens.tolist())
    print("Token 0 decodes to:", repr(processor.decode([0])))
    return processor.decode(response_tokens, skip_special_tokens=True).strip()


def label_coherence(dataframe, model_path):

    processor, model = load_model(model_path)
    import transformers
    print("PyTorch:", torch.__version__)
    print("Transformers:", transformers.__version__)
    print("CUDA:", torch.version.cuda)
    print("Model class:", type(model).__name__)
    print("Model dtype:", model.dtype)
    print("Device map:", model.hf_device_map)
    print("Token 0:", repr(processor.decode([0])))

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        print("BF16 supported:", torch.cuda.is_bf16_supported())

    evaluations = []
    print(len(dataframe))
    for i, r in dataframe.iterrows():
        errors = 0
        success = False

        post_id = r["id"]
        username = r["username"]
        bio = r["user_bio"]
        nationality = "american"
        state_of_origin = r["state_of_origin"]
        gender = r["gender"]
        ethnicity = r["ethnicity"]
        religion = r["religion"]
        political_leaning = r["political_leaning"]
        interests = r["interests"]
        age_interval = r["age_interval"]
        profession = r["profession"]
        format_style =r["format_style"] if "format_style" in r.keys() else "prompt"
        post = r["content"]

        print(post)

        while not success and errors < 2:
            coherence = evaluate_coherence(post=str(post), processor=processor, model=model, bio=bio, nationality=nationality,
                                           state=state_of_origin, gender=gender, ethnicity=ethnicity, religion=religion,
                                           political_leaning=political_leaning, interests=interests, age_interval=age_interval,
                                           profession=profession, instruction=format_style, username=username)
            print("COHERENCE:")
            print(coherence)
            try:
                coherence_dict = extract_json(coherence)
                success = True
                coherence_dict["id"] = post_id
                evaluations.append(coherence_dict)
            except Exception as e:
                print(e)
                errors += 1

        print("\n\n")

        #if i == 2:
        #    break

    result = pd.DataFrame(evaluations, columns=["id", "llm_coherence", "instruction_following", "comment"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # "/leonardo_scratch/large/userexternal/fbenedet/models/qwen38_27B"
    # default="/leonardo/home/userexternal/fbenedet/labeling_gab/labeling_coherence/",
    parser.add_argument("--model_path", required=True, type=str)
    parser.add_argument("--fname", default="labeled_synthetic_dataset_humaneval.csv", type=str,)
    parser.add_argument("--base_path", required=True, type=str)

    args = parser.parse_args()
    model_path = args.model_path
    base_path = args.base_path
    filename = args.fname

    if filename.endswith(".tsv"):
        synthetic_df = pd.read_csv(os.path.join(base_path, filename), sep="\t")
    elif filename.endswith(".csv"):
        synthetic_df = pd.read_csv(os.path.join(base_path, filename))
    print(len(synthetic_df))
    coherence_df = label_coherence(dataframe=synthetic_df, model_path=model_path)
    synthetic_df = synthetic_df.merge(coherence_df, on="id", how="left")

    synthetic_df.to_csv(os.path.join(base_path, "foo1.csv"), index=False)
    synthetic_df.to_excel(os.path.join(base_path, "foo1.xlsx"), index=False)
    fc = synthetic_df["frank_coherence"].tolist()
    vc = synthetic_df["virginie_coherence"].tolist()
    lc = synthetic_df["llm_coherence"].tolist()

    newfrank = ["high" if el == "average" else el for el in fc]
    newvirginie = ["high" if el == "average" else el for el in vc]
    newllm = ["high" if el == "average" else el for el in lc]

    print("==== ORIGINAL ======")
    print("Frank - LLM: {}".format(cohen_kappa_score(fc, lc)))
    print("Virginie - LLM: {}".format(cohen_kappa_score(vc, lc)))

    print("==== REMAPPED ======")
    print("Frank - LLM: {}".format(cohen_kappa_score(newfrank, newllm)))
    print("Virginie - LLM: {}".format(cohen_kappa_score(newvirginie, newllm)))


