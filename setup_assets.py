"""Install the PsiSynergy symmetric Transformer from Hugging Face or a local directory."""

import argparse
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parent
REPO = "Junbos/PsiSynergy"
FILES = {
    "inference": ["model.safetensors", "model_noaug.safetensors", "features.npz"],
    "cv": ["folds.csv", *(f"fold_{i}.safetensors" for i in range(5))],
}


def install(name: str, assets: Path, source: Path | str) -> None:
    target = assets / name
    missing = [file for file in FILES[name] if not (target / file).is_file()]
    if not missing:
        print(f"Already installed: {target}")
        return

    target.mkdir(parents=True, exist_ok=True)
    for file in missing:
        destination = target / file
        staged = destination.with_suffix(destination.suffix + ".part")
        if isinstance(source, Path):
            local = source / name / file
            if not local.is_file():
                local = source / file
            staged.write_bytes(local.read_bytes())
        else:
            print(f"Downloading {name}/{file}")
            urlretrieve(f"{source}/{name}/{file}", staged)
        staged.replace(destination)
    print(f"Installed {target}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--from-dir", type=Path, help="Directory holding the same files")
    source.add_argument("--repo", default=REPO, help="Hugging Face model repository")
    parser.add_argument(
        "--revision", default="main", help="Branch, tag or commit on the repository"
    )
    parser.add_argument(
        "--cv", action="store_true", help="Include the five fold checkpoints"
    )
    args = parser.parse_args()
    location = args.from_dir or (
        f"https://huggingface.co/{args.repo}/resolve/{args.revision}"
    )
    try:
        install("inference", ROOT / "assets", location)
        if args.cv:
            install("cv", ROOT / "assets", location)
    except (OSError, URLError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
