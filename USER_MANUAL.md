# InSight Initialization Guide (Windows)

This short guide walks you through setting up and launching the InSight app on a new Windows computer.

## Prerequisites
- Windows 10 or 11
- Python 3.10+ installed and added to PATH
- Internet access (for installing dependencies and, if needed, downloading model files)

## Quick Start
1. Open `File Explorer` and navigate to your project folder: `Insight` (the folder containing `app_basic.py`).
2. Double‑click `init_project.bat` to run the initializer.
   - It creates a virtual environment (`venv`), upgrades `pip`, installs dependencies, ensures required folders, and downloads missing face model files if needed.
3. After it finishes, start the server:
   - Option A (auto‑start): run `init_project.bat --start` to setup and launch immediately.
   - Option B (manual):
     - Open `Command Prompt` in the `Insight` folder.
     - Run `call venv\Scripts\activate.bat`.
     - Run `python app_basic.py`.
4. Open the app in your browser:
   - `http://127.0.0.1:5000/` (homepage/dashboard)
   - `http://127.0.0.1:5000/register` (register a new student)

## What the Initializer Does
- Detects Python and creates/activates a virtual environment.
- Upgrades `pip` and installs dependencies from `requirements.txt`.
  - Use `--enhanced` flag to install `requirements_enhanced.txt` instead.
- Ensures folders exist: `student_data/photos`, `student_data/profiles`, `face_data`, `logs`.
- Checks for face detection model files under `models/` and downloads missing ones.
- Optionally runs a schema check (`check_schema.py`) if present.
- Creates a basic `app_settings.json` if none exists.

## Common Commands
- Activate environment: `call venv\Scripts\activate.bat`
- Start dev server: `python app_basic.py`
- Stop server: Press `Ctrl + C` in the terminal window running the server

## Troubleshooting
- Python not found:
  - Install Python from https://www.python.org/downloads/ and check "Add Python to PATH".
- Dependency install fails:
  - Check your internet connection. Try running the initializer again.
- Models missing:
  - If download fails, manually place `deploy.prototxt` and `res10_300x300_ssd_iter_140000.caffemodel` in the `models/` folder.
- Port already in use:
  - Close other app instances using port `5000`, or change `port` in `app_settings.json` and restart.

## Optional: Test Teacher Account
If you need a quick test login, and the script exists:
- Activate the environment and run `python create_test_teacher.py`.
- Follow the prompts to create a test teacher.

That’s it—your project is ready to go. If you need help or want automation for production deployment, you can extend the batch with additional flags for DB and config management.