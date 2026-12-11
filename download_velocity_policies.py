"""Download the velocity-goal policies V1-V5 (CMSC848X project, see finetune_velocity/README.md).

Same layout as download_pretrained_policy.py: each version is a zip on the GitHub release `Checkpoint` that unpacks to
velocity_policies/velocity_vX/ with config.yaml, model.pth and SOURCE.txt (the training run it came from).

    python download_velocity_policies.py                      # all five versions (~1.9 GB)
    python download_velocity_policies.py --versions 5         # only the final model, V5 (~420 MB)
"""

import hashlib
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import requests
import tyro
from tqdm import tqdm

DEFAULT_DOWNLOAD_URL = "https://github.com/C1inkzzzZ/simtoolreal/releases/download/Checkpoint/"
DEFAULT_DATA_FOLDER = Path(__file__).parent / "velocity_policies"


@dataclass
class DownloadArgs:
    versions: List[int] = field(default_factory=lambda: [1, 2, 3, 4, 5])
    """Which versions to download (1-5); V5 is the final model of the report."""
    download_url: str = DEFAULT_DOWNLOAD_URL
    data_folder: Path = DEFAULT_DATA_FOLDER

    @property
    def download_url_no_trailing_slash(self) -> str:
        return self.download_url[:-1] if self.download_url.endswith("/") else self.download_url


def download(url: str, path: Path) -> None:
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()
    total_size = int(response.headers.get("content-length", 0))
    with path.open("wb") as file, tqdm(
        desc=f"Downloading {url}", total=total_size, unit="B", unit_scale=True, unit_divisor=1024, dynamic_ncols=True
    ) as bar:
        for data in response.iter_content(chunk_size=1 << 20):
            bar.update(file.write(data))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_download(args: DownloadArgs) -> None:
    base = args.download_url_no_trailing_slash
    args.data_folder.mkdir(parents=True, exist_ok=True)
    checksum_file = args.data_folder / "velocity_checkpoints.sha256"
    download(f"{base}/velocity_checkpoints.sha256", checksum_file)
    expected = {name: digest for digest, name in (line.split() for line in checksum_file.read_text().splitlines() if line)}

    for v in args.versions:
        assert 1 <= v <= 5, f"versions are 1-5, got {v}"
        name = f"velocity_v{v}"
        output_folder = args.data_folder / name
        if (output_folder / "model.pth").exists():
            print(f"{output_folder} already exists, skipping download.")
            continue
        zip_path = args.data_folder / f"{name}.zip"
        download(f"{base}/{name}.zip", zip_path)
        digest = sha256(zip_path)
        if digest != expected[f"{name}.zip"]:
            zip_path.unlink()
            raise RuntimeError(f"{name}.zip: sha256 {digest} does not match {expected[name + '.zip']}; download again")
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(args.data_folder)
        zip_path.unlink()
        assert (output_folder / "config.yaml").exists() and (output_folder / "model.pth").exists(), output_folder
        print(f"{name}: OK -> {output_folder}")
    print("DONE!")


def main() -> None:
    run_download(tyro.cli(DownloadArgs))


if __name__ == "__main__":
    main()
