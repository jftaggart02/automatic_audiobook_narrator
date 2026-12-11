"""Audiobook Narrator Application using Gradio Interface."""

from typing import Any
import json
import os
import shutil
from pathlib import Path

import gradio as gr
from audiobook_narrator import (
    generate_audiobook,
    generate_script,
    get_character_list,
)


DEBUG_MODE = False


def generate_script_substitute(
    input_file: str, api_key: str, output_file: str | None
) -> Any:
    """Placeholder function to simulate the output of generate_script for debugging the UI without calling the actual API."""

    script = [
        {"speaker": "Narrator", "quote": "A Short Example"},
        {"speaker": "Josh", "quote": "Hello,"},
        {"speaker": "Narrator", "quote": "Josh said."},
        {"speaker": "Josh", "quote": "It's nice to meet you."},
        {"speaker": "James", "quote": "It's nice to meet you, too,"},
        {"speaker": "Narrator", "quote": "James replied."},
    ]

    if output_file is not None:
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(script, f, indent=4)

    return script


def generate_script_wrapper(
    book_file: str | None, api_key: str | None, app_state: Any
) -> tuple[str, list[dict[str, str]]]:
    """Fetch the script filepath from the app state and run the generate script function."""

    # Error handling
    if book_file is None:
        raise gr.Error("Please upload a text file.")
    if api_key is None:
        raise gr.Error("Please enter an API key.")

    script_path = str(app_state["generated_script_path"])
    try:
        if DEBUG_MODE:
            script_obj = generate_script_substitute(
                input_file=book_file, api_key=api_key, output_file=script_path
            )
        else:
            script_obj = generate_script(
                input_file=book_file, api_key=api_key, output_file=script_path
            )
    except Exception as e:
        raise gr.Error(f"Error generating script: {e}")
    return script_path, script_obj


def ensure_script_ready_for_download(app_state: Any) -> None:
    """Throw an error if the generated script file is not ready for download."""

    if not app_state["generated_script_path"].exists():
        raise gr.Error("Script file not ready for download.")


def save_script_to_state(script_file: str | None, app_state: Any) -> Any:
    """Save the uploaded script file path to the application state. Also return the script content for preview."""

    if script_file is None:
        raise gr.Error("Please upload a script file.")

    app_state["uploaded_script_path"] = script_file

    return json.load(open(script_file, "r", encoding="utf-8"))


def ensure_audiobook_ready_for_download(app_state: Any) -> None:
    """Throw an error if the audiobook file is not ready for download."""

    if not app_state["generated_audiobook_path"].exists():
        raise gr.Error("Audiobook file is not ready for download yet.")


def generate_audiobook_wrapper(
    script_source_value: str, app_state_dict: Any, *list_of_files: str
) -> tuple[str, str]:
    """Run the generate_audiobook function using data from the app state and input widgets."""

    # Get script path depending on source selection
    if script_source_value == "Generate a script":
        # Ensure a generated script exists in state
        if not app_state_dict["generated_script_path"].exists():
            raise gr.Error(
                "No generated script available. Please generate a script first."
            )
        script_path = str(app_state_dict.get("generated_script_path"))
    elif script_source_value == "Upload custom script":
        # Ensure an uploaded script exists in state
        if app_state_dict["uploaded_script_path"] is None:
            raise gr.Error(
                "No uploaded script available. Please upload a script first."
            )
        script_path = str(app_state_dict.get("uploaded_script_path"))
    else:
        raise gr.Error("Invalid script source selected.")

    # Build mapping from character names to audio prompt files
    char_to_audio_prompt: dict[str, str] = {}
    for char, file in zip(app_state_dict["char_list"], list_of_files):
        if file is not None:
            char_to_audio_prompt[char] = file
    if char_to_audio_prompt.get("Default") is None:
        raise gr.Error("Must upload a default audio prompt.")

    # Generate the audiobook
    audiobook_path = str(app_state_dict["generated_audiobook_path"])
    if DEBUG_MODE:
        source = str(Path.cwd() / Path("example_audiobook/generated_audiobook.wav"))
        destination = str(app_state_dict["generated_audiobook_path"])
        shutil.copyfile(source, destination)
    else:
        generate_audiobook(
            input_file=script_path,
            audio_prompts=char_to_audio_prompt,
            output_file=audiobook_path,
        )
    message = "Audiobook generated successfully."
    return audiobook_path, message


def run_app() -> None:
    """Run the Gradio application for audiobook narration."""

    with gr.Blocks() as demo:

        # Make a folder to store files created while the server is running
        server_files_dir = Path.cwd() / Path("server_files")
        os.makedirs(str(server_files_dir), exist_ok=True)

        # Remove existing files in the server_files directory
        for item in os.listdir(server_files_dir):
            item_path = server_files_dir / Path(item)
            if item_path.is_file():
                os.remove(item_path)

        # Initialize application state
        app_state = gr.State(
            value={
                "generated_script_path": server_files_dir
                / Path("generated_script.json"),
                "uploaded_script_path": None,
                "char_list": None,
                "generated_audiobook_path": server_files_dir
                / Path("generated_audiobook.wav"),
            }
        )

        # Build the visual Gradio interface

        INTRO = """
        # Automatic Audiobook Narrator

        This application allows you to automatically generate an audiobook from a text file using a large language model (GPT OSS-120B) to create a script and a voice-cloning text to speech model (Chatterbox TTS) to generate audio.
        This app enables you to upload audio prompts (audio clips of what each character should sound like) and uses Chatterbox to imitate those voices when narrating the audiobook.

        ## Step 1: Generate an audiobook script.

        The audiobook script is a JSON file of the following format:
        ```
        [
            {
                "speaker": "Narrator",
                "quote": "CHAPTER ONE"
            },
            {
                "speaker": "John",
                "quote": "Hello there"
            },
            ...
        ]
        ```

        This app provides two options for obtaining an audiobook script:
        - Generate a script. 
            1. Select "Generate a script"
            2. Upload a text file (.txt) of the book you want to convert into an audiobook.
            3. Enter your Groq API key
            4. Click "Generate Script"
            5. If desired, click "Download Script" to download the generated script.
        - Upload a script. This option may be handy if the generated script needs edits or if you already have a script prepared.
            1. Select "Upload custom script"
            2. Upload a JSON file (.json) of the audiobook script in the format shown above.

        ## Step 2: Select audio prompts.
        
        Once a script is generated or uploaded, click "Pick Audio Prompts for Characters" to upload or record audio prompts for each character in the script.
        Uploading an audio prompt for each character is optional; if no prompt is uploaded for a character, the default audio prompt will be used.
        The default audio prompt is required and will be used for any character without a specific audio prompt.

        ## Step 3: Generate the Audiobook.

        Once audio prompts are uploaded as desired, click "Generate Audiobook" to create the audiobook audio file.
        After the audiobook is generated, click "Download Audiobook" to download the audio.
        Note that this may take several minutes to several hours depending on the length of the audiobook.
        """

        gr.Markdown(INTRO)

        # Choose whether to use the generated script or upload a custom one
        script_source = gr.Radio(
            choices=["Generate a script", "Upload custom script"],
            value="Generate a script",
            label="Script source",
        )

        # Generate script stuff
        book_file = gr.File(label="Upload Text File", file_types=[".txt"])
        api_key = gr.Textbox(
            label="Enter Groq API Key",
            value="",
            type="password",
        )
        generate_script_button = gr.Button(value="Generate Script")
        # Generate script stuff

        # Upload script stuff
        upload_script = gr.File(
            label="Upload Script File", file_types=[".json"], visible=False
        )
        # Upload script stuff

        script_preview = gr.JSON(label="Script Preview")

        # Generate script stuff
        download_script = gr.DownloadButton(label="Download Script")
        # Generate script stuff

        pick_audio_prompts_btn = gr.Button(value="Pick Audio Prompts for Characters")

        # Define callback functions

        def on_script_source_change(source_value: str):
            """"""
            if source_value == "Generate a script":
                return (
                    gr.update(visible=True),
                    gr.update(visible=True),
                    gr.update(visible=True),
                    gr.update(visible=True),
                    gr.update(visible=False),
                )
            elif source_value == "Upload custom script":
                return (
                    gr.update(visible=False),
                    gr.update(visible=False),
                    gr.update(visible=False),
                    gr.update(visible=False),
                    gr.update(visible=True),
                )
            else:
                raise gr.Error("Invalid script source selected.")

        script_source.change(
            fn=on_script_source_change,
            inputs=[script_source],
            outputs=[
                book_file,
                api_key,
                generate_script_button,
                download_script,
                upload_script,
            ],
        )

        generate_script_button.click(  # pylint: disable=no-member
            fn=generate_script_wrapper,
            inputs=[book_file, api_key, app_state],
            outputs=[download_script, script_preview],
        )

        download_script.click(  # pylint: disable=no-member
            fn=ensure_script_ready_for_download,
            inputs=[app_state],
            outputs=None,
        )

        upload_script.upload(  # pylint: disable=no-member
            fn=save_script_to_state,
            inputs=[upload_script, app_state],
            outputs=[script_preview],
        )

        @gr.render(
            inputs=[script_source, app_state],
            triggers=[pick_audio_prompts_btn.click],
        )
        def pick_audio_prompts(script_source_value: str, app_state_dict: Any) -> None:
            """Display audio prompt upload widgets for each character in the script.

            Args
            ----
                script_file : str | None
                    Path to the uploaded script file.
                app_state_dict : Any
                    Application state dictionary.
            """

            # Get script path depending on source selection
            if script_source_value == "Generate a script":
                # Ensure a generated script exists in state
                if not app_state_dict["generated_script_path"].exists():
                    raise gr.Error(
                        "No generated script available. Please generate a script first."
                    )
                script_path = str(app_state_dict.get("generated_script_path"))
            else:
                if app_state_dict["uploaded_script_path"] is None:
                    raise gr.Error(
                        "No uploaded script available. Please upload a script first."
                    )
                script_path = str(app_state_dict.get("uploaded_script_path"))

            # Load the script and get the character list
            with open(file=script_path, mode="r", encoding="utf-8") as f:
                script = json.load(f)
            char_list = get_character_list(script)
            char_list.append("Default")

            # Save the character list in the app state for later use
            app_state_dict["char_list"] = char_list

            # Create file upload widgets for each character
            file_list = []
            for char in char_list:
                if char == "Default":
                    file_list.append(
                        gr.Audio(
                            label="Upload default audio prompt",
                            format="wav",
                            type="filepath",
                        )
                    )
                else:
                    file_list.append(
                        gr.Audio(
                            label="Upload audio prompt for " + char,
                            format="wav",
                            type="filepath",
                        )
                    )

            # Create buttons for generating and downloading the audiobook
            generate_audiobook_btn = gr.Button(value="Generate Audiobook")
            audiobook_status = gr.Textbox(label="Status", interactive=False)
            download_audiobook = gr.DownloadButton(label="Download Audiobook.")

            # Define callbacks for audiobook generation and download
            generate_audiobook_btn.click(
                fn=generate_audiobook_wrapper,
                inputs=[script_source, app_state, *file_list],
                outputs=[download_audiobook, audiobook_status],
            )
            download_audiobook.click(
                fn=ensure_audiobook_ready_for_download,
                inputs=[app_state],
                outputs=None,
            )

    demo.launch()


if __name__ == "__main__":
    run_app()
