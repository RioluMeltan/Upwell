---
title: Upwell
description: An agentic workflow on localhost to simulate the processes of a quant firm.
author: RioluMeltan
tags: ["python", "uv", "machine learning", "ai", "open-source", "llm", "agent", "quant", "finance"]
---

# Upwell

A blazingly fast Python project template powered by [NiceGUI](https://nicegui.io/). This README outlines how to set up, compile, and build the project.

## Prerequisites
Before compiling, ensure you have the following installed:
- Python **3.13+** (<kbd>Ctrl</kbd> + <kbd>Shift</kbd> + <kbd>P</kbd> in VS Code to check)
- `uv` (Install via `curl -LsSf https://astral.sh/uv/install.sh | sh`)

> **Note:** If you are on Windows, use the official <abbr title = "Windows Subsystem for Linux">WSL</abbr> or standalone installer for the best experience.

## Installation & Setup

Clone the repository and sync the environment: 

```bash
# Clone the repository
git clone https://github.com/RioluMeltan/Upwell.git
cd my-uv-project

# Create a virtual environment and install required dependencies
uv sync
```

## Compilation

### 1. Lock Dependencies
Ensure your dependencies are locked: 
```bash
uv lock
```

### 2. Compile to requirements.txt (Optional)
If you need a traditional `requirements.txt` for legacy systems: 
```bash
uv pip compile pyproject.toml -o requirements.txt
```

### 3. Build the Package
To compile your project into a distributable wheel (`.whl`) and source distribution (`.tar.gz`): 
```bash
uv build
```
*The compiled artifacts will be placed in the `dist/` directory.*

### 4. Compile to Standalone Binary (Optional)
Using `pyinstaller` through `uv` to create a standalone executable:
```bash
uv run pyinstaller --onefile src/main.py
```

---

## Security Note

When compiling your project, ensure that sensitive files (like `.env`) are excluded from the build artifacts. The `dist/` folder should only contain the compiled source and metadata required for installation. Content can leave your device only when you push to a remote repository or install packages from external indices.