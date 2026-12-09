"""The standard prompts: one text per item, built from fixed templates (see README, "Evaluation protocol")."""
from .data import CHOICE_LETTERS, FRAME_NAMES, SCORE_LEVELS, answer_space

NOUL_TEMPLATE = "Claim: {claim}\nIs this claim true? Answer yes or no."
CHOICE_TEMPLATE = "{question}\n{options}\nAnswer with the letter."
SCORE_TEMPLATE = "{question}\n{rubric}\nAnswer with a single number from 0 to 4."

EXPORT_FIELDS = ("item_id", "clip_id", "youtube_id", "start_s", "end_s", "frames", "prompt", "answer_space")


def build_prompt(item):
    p = item["primitive"]
    if p == "noul":
        return NOUL_TEMPLATE.format(claim=item["prompt_text"])
    if p == "choice":
        options = "\n".join("%s. %s" % (k, item["options"][k]) for k in CHOICE_LETTERS)
        return CHOICE_TEMPLATE.format(question=item["prompt_text"], options=options)
    if p == "score":
        rubric = "\n".join("%d = %s" % (k, item["options"][str(k)]) for k in SCORE_LEVELS)
        return SCORE_TEMPLATE.format(question=item["prompt_text"], rubric=rubric)
    raise ValueError("unknown primitive %r" % (p,))


def export_rows(items):
    """One model-ready row per item. Rows never carry the answer or anything derived from it."""
    for it in items:
        yield {"item_id": it["item_id"], "clip_id": it["clip_id"], "youtube_id": it["youtube_id"],
               "start_s": it["start_s"], "end_s": it["end_s"], "frames": list(FRAME_NAMES),
               "prompt": build_prompt(it), "answer_space": answer_space(it)}
