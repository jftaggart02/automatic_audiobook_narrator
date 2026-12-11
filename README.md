# Automatic Audiobook Narrator

This project makes audiobook creation faster, easier, and more affordable for writers. Just
upload your book as a .txt file and supply short voice samples for each character. From there,
the app produces a complete, full-cast audiobook that brings your characters to life using the
voices you’ve provided.

## Prerequisites

First, make sure Anaconda is installed on your system. Then, create an Anaconda environment with Python 3.10:
```
conda create --name audiobook python=3.10
conda activate audiobook
```

Next, install Pytorch 2.6.0 using the instructions [here](https://pytorch.org/get-started/previous-versions/) depending on your GPU. For example, if you have an NVIDIA GPU:
```
pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu126
```
Or if you want to run using CPU only:
```
pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cpu
```

Next, use PIP to install `numpy==1.25.2` and `chatterbox-tts`. You need to install numpy first to avoid errors.
```
pip install numpy==1.25.2
pip install chatterbox-tts
```

Finally, install Groq API and Gradio
```
pip install gradio groq
```

## Installation

Clone the repo
```
git clone https://gitlab.com/jftaggart02/automatic_audiobook_narrator.git
```

## Usage

Ensure the `audiobook` Conda environment is activated. Then run:
```
cd automatic_audiobook_narrator
python audiobook_narrator_app.py
```

Follow the instructions on the app to generate an audiobook!
