"""Create the downloadable starter, excluding data, model weights and Site identity."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "dist/agri-smart-ai-source.zip"
directories = ["backend", "dist", "ml", "tests", "docs", "scripts"]
files = [ROOT / name for name in ["README.md", "DATA_CARD.md", "MODEL_CARD.md", "SUBMISSION_GUIDE.md", "requirements.txt", "requirements-ml.txt", "requirements-dev.txt", ".gitignore"]]
for directory in directories:
    files.extend((ROOT / directory).rglob("*"))
with ZipFile(DESTINATION, "w", compression=ZIP_DEFLATED) as archive:
    for path in sorted(files):
        if not path.is_file() or path.suffix in {".zip", ".pyc"} or "__pycache__" in path.parts:
            continue
        archive.write(path, Path("agri-smart-ai") / path.relative_to(ROOT))
print(f"Created {DESTINATION.name}: {DESTINATION.stat().st_size:,} bytes")
