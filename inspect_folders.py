import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

for root, dirs, files in os.walk(BASE_DIR):
    dirs[:] = [d for d in dirs if d not in ["venv", ".git", "__pycache__"]]

    level = root.replace(BASE_DIR, "").count(os.sep)

    if level <= 4:
        indent = "    " * level
        print(f"{indent}{os.path.basename(root)}/")

        for file in files[:5]:
            print(f"{indent}    {file}")
            