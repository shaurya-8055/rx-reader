from typing import Literal

from rxreader.extract.prompt import PAGE_INSTRUCTION, SYSTEM_PROMPT, WORD_INSTRUCTION


def to_chat(image: str, target: str, task: Literal["page", "word"]) -> dict:
    instruction = PAGE_INSTRUCTION if task == "page" else WORD_INSTRUCTION
    return {
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": instruction}]},
            {"role": "assistant", "content": [{"type": "text", "text": target}]},
        ]
    }
