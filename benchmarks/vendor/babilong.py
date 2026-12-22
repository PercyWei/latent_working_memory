# Adapted from booydar/babilong, babilong/metrics.py and babilong/prompts.py.
# https://github.com/booydar/babilong/tree/7a6efee29f5cac03c3c410e6799c80fd2ffe3610/babilong
# Apache-2.0. See BABILONG-LICENSE.txt.
# https://huggingface.co/datasets/RMT-team/babilong/tree/ee0d588794c7ac098062ee0d247c733d62e94fe2
"""BABILong 官方标签、零样本提示与逐题匹配规则。"""

EVALUATOR_REVISION = "7a6efee29f5cac03c3c410e6799c80fd2ffe3610"
DATASET_REVISION = "ee0d588794c7ac098062ee0d247c733d62e94fe2"
SUPPORTED_TASKS = tuple(f"qa{i}" for i in range(1, 21))
SUPPORTED_LENGTHS = (
    "0k", "1k", "2k", "4k", "8k", "16k", "32k", "64k", "128k", "256k", "512k", "1M", "10M",
)
DEFAULT_TASKS = ("qa1", "qa2", "qa3")
DEFAULT_LENGTHS = ("0k", "8k", "16k")

TASK_LABELS = {
    "qa1": ["bathroom", "bedroom", "garden", "hallway", "kitchen", "office"],
    "qa2": ["bathroom", "bedroom", "garden", "hallway", "kitchen", "office"],
    "qa3": ["bathroom", "bedroom", "garden", "hallway", "kitchen", "office"],
    "qa4": ["bathroom", "bedroom", "garden", "hallway", "kitchen", "office"],
    "qa5": ["Bill", "Fred", "Jeff", "Mary", "apple", "football", "milk"],
    "qa6": ["no", "yes"],
    "qa7": ["none", "one", "three", "two"],
    "qa8": ["apple", "football", "milk", "nothing"],
    "qa9": ["no", "yes"],
    "qa10": ["maybe", "no", "yes"],
    "qa11": ["bathroom", "bedroom", "garden", "hallway", "kitchen", "office"],
    "qa12": ["bathroom", "bedroom", "garden", "hallway", "kitchen", "office"],
    "qa13": ["bathroom", "bedroom", "garden", "hallway", "kitchen", "office"],
    "qa14": ["bedroom", "cinema", "kitchen", "office", "park", "school"],
    "qa15": ["cat", "mouse", "sheep", "wolf"],
    "qa16": ["gray", "green", "white", "yellow"],
    "qa17": ["no", "yes"],
    "qa18": ["no", "yes"],
    "qa19": [
        "e,e", "e,n", "e,s", "n,e", "n,n", "n,w", "s,e", "s,s", "s,w", "w,n", "w,s", "w,w",
    ],
    "qa20": ["bedroom", "bored", "garden", "hungry", "kitchen", "thirsty", "tired"],
}

_LOCATION_INSTRUCTION = (
    "I will give you context with the facts about people and their locations hidden in some "
    "random text and a question. You need to answer the question based only on the information "
    "from the facts. If a person was in different locations, use the latest location the person "
    "was in to answer the question."
)
_CARRY_INSTRUCTION = (
    "I will give you context with the facts about people and objects they carry, hidden in some "
    "random text and a question. You need to answer the question based only on the information "
    "from the facts."
)
TASK_INSTRUCTIONS = {
    "qa1": (
        "I will give you context with the facts about positions of different persons hidden in "
        "some random text and a question. You need to answer the question based only on the "
        "information from the facts. If a person was in different locations, use the latest "
        "location to answer the question."
    ),
    "qa2": (
        "I give you context with the facts about locations and actions of different persons "
        "hidden in some random text and a question.You need to answer the question based only "
        "on the information from the facts.\nIf a person got an item in the first location and "
        "travelled to the second location the item is also in the second location. If a person "
        "dropped an item in the first location and moved to the second location the item remains "
        "in the first location."
    ),
    "qa3": (
        "I give you context with the facts about locations and actions of different persons "
        "hidden in some random text and a question. You need to answer the question based only "
        "on the information from the facts.\nIf a person got an item in the first location and "
        "travelled to the second location the item is also in the second location. If a person "
        "dropped an item in the first location and moved to the second location the item remains "
        "in the first location."
    ),
    "qa4": (
        "I will give you context with the facts about different people, their location and "
        "actions, hidden in some random text and a question. You need to answer the question "
        "based only on the information from the facts."
    ),
    "qa5": (
        "I will give you context with the facts about locations and their relations hidden in "
        "some random text and a question. You need to answer the question based only on the "
        "information from the facts."
    ),
    "qa6": _LOCATION_INSTRUCTION,
    "qa7": _CARRY_INSTRUCTION,
    "qa8": _CARRY_INSTRUCTION,
    "qa9": _LOCATION_INSTRUCTION,
    "qa10": _LOCATION_INSTRUCTION,
    "qa11": _LOCATION_INSTRUCTION,
    "qa12": _LOCATION_INSTRUCTION,
    "qa13": _LOCATION_INSTRUCTION,
    "qa14": _LOCATION_INSTRUCTION,
    "qa15": (
        "I will give you context with the facts about animals, their names and relations. "
        "The facts and a question are hidden in some random text. You need to answer the "
        "question based only on the information from the facts."
    ),
    "qa16": (
        "I will give you context with the facts about animals, their names and colors. "
        "The facts and a question are hidden in some random text. You need to answer the "
        "question based only on the information from the facts."
    ),
    "qa17": (
        "I will give you context with the facts about different figures, their location and "
        "colors, hidden in some random text and a question. You need to answer the question "
        "based only on the information from the facts."
    ),
    "qa18": (
        "I will give you context with the facts about different objects and their sizes, hidden "
        "in some random text and a question. You need to answer the question based only on the "
        "information from the facts."
    ),
    "qa19": (
        "I will give you context with the facts about different places and their locations, "
        "hidden in some random text and a question. You need to answer the question based only "
        "on the information from the facts."
    ),
    "qa20": (
        "I will give you context with the facts about people, their locations and condition "
        "hidden in some random text and a question. You need to answer the question based only "
        "on the information from the facts. If a person was in different locations, use the "
        "latest location the person was in to answer the question."
    ),
}

_YES_NO_POST_PROMPT = (
    "Your answer should contain only one word - $yes$ or $no$. Do not write anything else. "
    "Do not explain your answer."
)
_LOCATION_POST_PROMPT = (
    "Your answer should contain only one word - location. Do not write anything else after that. "
    "Do not explain your answer."
)
TASK_POST_PROMPTS = {
    "qa1": (
        "Always return your answer in the following format: The most recent location of ’person’ "
        "is ’location’. Do not write anything else after that."
    ),
    "qa2": (
        "Always return your answer in the following format: The ’item’ is in ’location’. "
        "Do not write anything else after that."
    ),
    "qa3": (
        "Always return your answer in the following format: Before the $location_1$ the $item$ "
        "was in the $location_2$. Do not write anything else after that."
    ),
    "qa4": (
        "Your answer should contain only one word - location. Do not write anything else after "
        "that."
    ),
    "qa5": (
        "Your answer should contain only one word. Do not write anything else after that. "
        "Do not explain your answer."
    ),
    "qa6": (
        "Your answer should contain only one word - $yes$ or $no$. Do not write anything else "
        "after that. Do not explain your answer."
    ),
    "qa7": (
        "Your answer should contain only one word - $none$ or $number_of_objects$. Do not write "
        "anything else after that. Do not explain your answer."
    ),
    "qa8": (
        "Your answer should contain only one or two words: $nothing$ or $object$ or $object_1$, "
        "$object_2$. Do not write anything else. Do not explain your answer."
    ),
    "qa9": _YES_NO_POST_PROMPT,
    "qa10": (
        "Your answer should contain only one word - $yes$ or $no$ or $maybe$. Do not write "
        "anything else. Do not explain your answer."
    ),
    "qa11": _LOCATION_POST_PROMPT,
    "qa12": _LOCATION_POST_PROMPT,
    "qa13": _LOCATION_POST_PROMPT,
    "qa14": _LOCATION_POST_PROMPT,
    "qa15": (
        "Your answer should contain only one word - an animal species. Do not write anything "
        "else after that. Do not explain your answer."
    ),
    "qa16": (
        "Your answer should contain only one word - a color. Do not write anything else after "
        "that. Do not explain your answer."
    ),
    "qa17": _YES_NO_POST_PROMPT,
    "qa18": _YES_NO_POST_PROMPT,
    "qa19": (
        "Your answer should contain only two letters, separated by a comma - ordinal directions. "
        "You can choose the letters from $n$, $s$, $e$ and $w$. Do not write anything else "
        "after that."
    ),
    "qa20": (
        "Your answer should contain only one word - a person condition or a place. Do not write "
        "anything else after that. Do not explain your answer."
    ),
}


def preprocess_output(output: str) -> str:
    output = output.lower()
    output = output.split(".")[0]
    output = output.split("<context>")[0]
    output = output.split("<example>")[0]
    return output.split("Question")[0]


def compare_answers(target: str, output: str, question: str, task_labels) -> bool:
    output = preprocess_output(output)
    target = target.lower()
    task_labels = {label.lower() for label in task_labels}
    labels_in_question = {label for label in task_labels if label in question.lower()}
    labels_in_output = {label for label in task_labels if label in output}
    labels_in_output = labels_in_output - labels_in_question

    if "," in target and len(target) > 3:
        subtargets = target.split(",")
        matched = all(t in labels_in_output for t in subtargets)
        return matched and len(labels_in_output) == len(subtargets)
    return target in labels_in_output and len(labels_in_output) == 1


def score_answer(task: str, target: str, output: str, question: str) -> bool:
    return compare_answers(target, output, question, TASK_LABELS[task])
