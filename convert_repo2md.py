from pathlib import Path

# ===== CONFIGURATION =====

# Root folder of your repository
REPO_ROOT = Path("/home/humble/onnx2c/c2rvv")

# Folder where output markdown files will be saved (current working directory)
OUTPUT_DIR = Path.cwd()

# Source folders and their output markdown files
FOLDERS = {
    "src": REPO_ROOT / "src",
    "include": REPO_ROOT / "include",
}

# C/C++ extensions to include
INCLUDE_EXTENSIONS = {
    ".cc",
    ".cpp",
    ".c",
    ".h",
    ".hpp",
    ".hh",
}

# Folders to ignore
EXCLUDED_DIRS = {
    ".git",
    "build",
    "bin",
    "out",
}


# ===== FUNCTIONS =====

def should_include(path: Path):
    for parent in path.parents:
        if parent.name in EXCLUDED_DIRS:
            return False

    return path.suffix.lower() in INCLUDE_EXTENSIONS


def collect_files(folder: Path):
    if not folder.exists():
        print(f"Warning: {folder} does not exist")
        return []

    return sorted(
        [
            f for f in folder.rglob("*")
            if f.is_file() and should_include(f)
        ]
    )


def create_markdown(folder_name, folder_path):

    files = collect_files(folder_path)

    output_file = OUTPUT_DIR / Path(f"{folder_name}.md")

    print(f"\nCreating {output_file}")
    print(f"Found {len(files)} files")

    with output_file.open(
        "w",
        encoding="utf-8"
    ) as output:

        output.write(
            f"# {folder_name} source code\n\n"
        )

        output.write(
            f"Total files: {len(files)}\n\n"
        )

        for index, file in enumerate(files, start=1):

            relative_path = file.relative_to(REPO_ROOT)

            print(
                f"[{index}/{len(files)}] {relative_path}"
            )

            output.write("\n\n")
            output.write(
                f"# FILE: {relative_path}\n\n"
            )

            output.write("```cpp\n")

            try:
                content = file.read_text(
                    encoding="utf-8",
                    errors="replace"
                )

                output.write(content)

            except Exception as e:
                output.write(
                    f"\n[ERROR READING FILE: {e}]\n"
                )

            output.write("\n```\n")

    print(f"Created {output_file}")


# ===== RUN =====

if __name__ == "__main__":

    for name, path in FOLDERS.items():
        create_markdown(name, path)

    print("\nDone!")