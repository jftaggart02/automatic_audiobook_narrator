"""This module implements the main functionality of the audiobook narrator."""

import json
import re

import torchaudio as ta  # type: ignore
from chatterbox.tts import ChatterboxTTS  # type: ignore
import torch
import torch.nn.functional as F
from groq import Groq


def extract_code_block(text: str) -> str | None:
    """Extract the first fenced code block (```...```) and return its inner content
    without the fence or language hint. Returns None if no code block found.

    Args
    ----
        text: str
            Input text possibly containing fenced code blocks.

    Returns
    -------
        code_block: str | None
            Inner content of the first fenced code block, or None if not found.
    """
    # Match ``` optionally followed by language (no newline chars), then a newline,
    # then capture everything (including newlines) until the closing ```
    m = re.search(r"```(?:[^\n]*)\n(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1).strip()
    # Fallback: any triple-backtick block
    m = re.search(r"```(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1).strip()
    return None


def generate_script(
    input_file: str,
    api_key: str,
    output_file: str | None,
) -> list[dict[str, str]]:
    """Use an LLM to generate an audiobook script in JSON format from book text.

    Args
    ----
        input_file: str
            Path to text file of the book.
        api_key: str
            API key for Google GenAI.
        output_file: str | None
            If provided, path to save the audiobook script to.

    Returns
    -------
        script: list[dict[str, str]]
            The script as a list of dictionaries with "speaker" and "quote" keys.
    """

    prompt = """Determine which characters, including the narrator, are speaking which lines.
    Make sure the narrator says everything the characters do not say, including dialogue tags.
    Generate a JSON file of the format:

    [
        {
            "speaker": "Narrator",
            "quote": "CHAPTER ONE"
        },
    ]

    Here is the text of the book: 

    """

    with open(file=input_file, mode="r", encoding="utf-8") as f:
        book_text = f.read()

    client = Groq(api_key=api_key)

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "user", "content": prompt + book_text},
        ],
        include_reasoning=True,
        reasoning_effort="high",
    )
    response_text = response.choices[0].message.content

    if response_text is not None:
        json_string = extract_code_block(response_text)
    else:
        raise ValueError("No response text from Groq API call.")
    if json_string is None:
        raise ValueError("No fenced code block found in response.text.")

    if output_file is not None:
        with open(file=output_file, mode="w", encoding="utf-8") as f:
            f.write(json_string)

    return json.loads(json_string)


def get_character_list(script: list[dict[str, str]]) -> list[str]:
    """Get a list of unique character names from the audiobook script.

    Args
    ----
        script: list[dict[str, str]]
            The audiobook script as a list of dictionaries with "speaker" and "quote" keys.

    Returns
    -------
        list[str]
            A list of unique character names.
    """
    characters = set()
    for quote in script:
        characters.add(quote["speaker"])
    return list(characters)


def _ensure_mono_tensor(wav):
    # ensure shape (1, samples) and dtype float32
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    if wav.size(0) > 1:
        wav = wav.mean(dim=0, keepdim=True)
    return wav.to(torch.float32)


def concat_wavs(wav_list):
    """Concatenate a list of wav tensors end-to-end."""
    wavs = [_ensure_mono_tensor(w) for w in wav_list]
    return torch.cat(wavs, dim=1)


def mix_wavs(wav_list, normalize=True):
    """Mix a list of wav tensors together by summing them."""
    wavs = [_ensure_mono_tensor(w) for w in wav_list]
    max_len = max(w.size(1) for w in wavs)
    padded = [F.pad(w, (0, max_len - w.size(1))) for w in wavs]
    stacked = torch.stack(padded, dim=0)  # (N, 1, L)
    mixed = stacked.sum(dim=0)  # (1, L)
    if normalize:
        m = mixed.abs().amax()
        if m > 1.0:
            mixed = mixed / m * 0.99
    return mixed


def generate_audiobook(
    input_file: str,
    audio_prompts: dict[str, str],
    output_file: str,
) -> None:
    """Generate an audiobook from a script JSON file using Chatterbox TTS.

    Args
    ----
        input_file: str
            Path to input JSON file (.json) of quotes.
        audio_prompts: dict[str, str]
            Mapping of character names to audio prompt file paths for voice cloning.
        output_file: str
            Path to save the generated audio file.
    """

    # Load the script from a file
    with open(file=input_file, mode="r", encoding="utf-8") as f:
        script = json.load(f)

    # Load the Chatterbox TTS model
    tts_model = ChatterboxTTS.from_pretrained(
        device="cuda" if torch.cuda.is_available() else "cpu"
    )

    # Loop through each line in the script and generate audio
    outputs = []
    for line in script:
        speaker = line["speaker"]
        quote = line["quote"]

        print(f"Generating quote by {speaker}: {quote}")

        prompt_path = audio_prompts.get(speaker, audio_prompts["Default"])

        out = tts_model.generate(
            quote, audio_prompt_path=prompt_path, exaggeration=0.5, cfg_weight=0.5
        )
        outputs.append(out.cpu())

    # Combine all the audio outputs end-to-end and save to file
    concat = concat_wavs(outputs)
    ta.save(output_file, concat, tts_model.sr)
