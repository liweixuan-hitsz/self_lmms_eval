import re


def sqa_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    context, question, choices = doc["hint"], doc["question"], doc["choices"]
    len_choices = len(choices)
    options = [chr(ord("A") + i) for i in range(len_choices)]
    choices_str = "\n".join([f"{option}. {choice}" for option, choice in zip(options, choices)])
    if lmms_eval_specific_kwargs["format"] == "default":
        if context:
            context = f"Context: {context}\n"

        post_prompt = lmms_eval_specific_kwargs["post_prompt"]
        pre_prompt = lmms_eval_specific_kwargs["pre_prompt"]
        return f"{pre_prompt}{context}{question}\n{choices_str}{post_prompt}"
    elif lmms_eval_specific_kwargs["format"] == "qwen_vl":
        prompt = "Context: {}\nQuestion: {}\nOptions: {}\nAnswer:"
        context = context if context else "N/A"
        prompt = prompt.format(context, question, choices_str)
        return prompt
    else:
        raise ValueError(f"Unknown prompt format: {lmms_eval_specific_kwargs}")


def sqa_doc_to_visual(doc):
    if doc["image"] is None:
        return []
    return [doc["image"].convert("RGB")]


def sqa_doc_to_target(doc):
    len_choices = len(doc["choices"])
    options = [chr(ord("A") + i) for i in range(len_choices)]
    return options[doc["answer"]]


def sqa_process_results(doc, results):
    """Score ScienceQA predictions case-insensitively.

    Accepts bare letters (``A``) and dotted forms (``A.`` / ``A. option text``).
    Older code lowercased first then checked ``isupper()``, so correct ``B.``
    answers were falsely marked wrong.
    """
    target = sqa_doc_to_target(doc).strip().lower()
    pred = results[0].strip()
    if not pred:
        return {"exact_match": 0.0}
    if pred.lower() == target:
        return {"exact_match": 1.0}
    match = re.match(r"^([A-Za-z])(?:\s*[.)].*)?$", pred)
    if match is not None:
        return {"exact_match": 1.0 if match.group(1).lower() == target else 0.0}
    return {"exact_match": 0.0}
