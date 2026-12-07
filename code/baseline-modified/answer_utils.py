import re


NUMBER = r"[-+]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)"


def extract_answer(text):
    match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if match:
        return match.group(1).strip(), "strict_tag"
    if "<think>" in text and "</think>" not in text:
        return "", "unresolved"
    final_text = text.rsplit("</think>", 1)[-1].strip()
    candidates = []
    for line in reversed(final_text.splitlines()):
        line = line.replace("**", "").strip()
        match = re.match(
            r"(?i)^<?(?:(?:the\s+)?final\s+)?answer\b\s*(?:(?:[:=>]|is\b)\s*)?(.+)$",
            line,
        )
        if match:
            candidates = [(match.group(1).lstrip(": "), "answer_label")]
            break
    if not candidates:
        value = final_text.splitlines()[-1].strip().strip("*\x60$ ") if final_text else ""
        match = re.fullmatch(r"\\boxed\{([^{}]+)\}", value)
        if match:
            candidates = [(match.group(1), "boxed")]
    for value, method in candidates:
        value = re.sub(r"<[^>]*>", "", value).strip().strip("*\x60$ ")
        boxed = re.fullmatch(r"\\boxed\{([^{}]+)\}", value)
        if boxed:
            value = boxed.group(1).strip()
        match = re.fullmatch(rf"({NUMBER})(?:\s*\D*)?", value)
        if match and len(re.findall(NUMBER, value)) == 1:
            return match.group(1), method
        return "", "unresolved"
    value = final_text.strip("*\x60$ ").removesuffix(".")
    if re.fullmatch(NUMBER, value):
        return value, "plain_number"
    return "", "unresolved"
