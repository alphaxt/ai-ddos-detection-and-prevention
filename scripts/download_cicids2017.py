"""Download the 8 official CIC-IDS2017 MachineLearningCVE CSV files into data/raw/ with resume & retries."""

from pathlib import Path
import sys
import time
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_paths, load_settings

BASE_URL = "https://huggingface.co/datasets/c01dsnap/CIC-IDS2017/resolve/main"
CSV_FILES = (
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
)


def _download_with_resume(url: str, target: Path, expected_size: int, max_retries: int = 8) -> None:
    tmp_path = target.with_suffix(".csv.part")
    for attempt in range(1, max_retries + 1):
        downloaded = tmp_path.stat().st_size if tmp_path.exists() else 0
        if expected_size > 0 and downloaded >= expected_size:
            break

        headers = {"Range": f"bytes={downloaded}-"} if downloaded > 0 else {}
        mode = "ab" if downloaded > 0 else "wb"
        next_report = downloaded + 15 * 1024 * 1024

        try:
            with requests.get(
                url,
                headers=headers,
                stream=True,
                allow_redirects=True,
                timeout=(30, 60),
            ) as resp:
                if downloaded > 0 and resp.status_code == 200:
                    # Server ignored Range header; restart from zero cleanly.
                    downloaded = 0
                    mode = "wb"
                    next_report = 15 * 1024 * 1024
                elif resp.status_code not in (200, 206):
                    resp.raise_for_status()

                with tmp_path.open(mode) as fh:
                    for chunk in resp.iter_content(chunk_size=512 * 1024):
                        if not chunk:
                            continue
                        fh.write(chunk)
                        downloaded += len(chunk)
                        if downloaded >= next_report:
                            mb = downloaded / (1024 * 1024)
                            tot_mb = expected_size / (1024 * 1024) if expected_size else 0.0
                            print(f"    {mb:.1f} / {tot_mb:.1f} MB", flush=True)
                            next_report = downloaded + 15 * 1024 * 1024
            if expected_size == 0 or downloaded >= expected_size:
                break
        except (requests.RequestException, OSError) as exc:
            print(f"    Attempt {attempt}/{max_retries} interrupted ({exc}); resuming...", flush=True)
            time.sleep(3)
    else:
        raise RuntimeError(f"Failed to download {target.name} after {max_retries} attempts.")

    tmp_path.replace(target)


def download_csvs(raw_dir: Path) -> None:
    """Download all 8 CIC-IDS2017 CSVs into raw_dir, skipping files already complete."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    bad_zip = raw_dir / "MachineLearningCSV.zip"
    if bad_zip.exists():
        bad_zip.unlink()

    for idx, filename in enumerate(CSV_FILES, start=1):
        url = f"{BASE_URL}/{filename}"
        target = raw_dir / filename

        head = requests.head(url, allow_redirects=True, timeout=30)
        head.raise_for_status()
        expected_size = int(head.headers.get("Content-Length", 0))

        if target.exists() and expected_size > 0 and target.stat().st_size == expected_size:
            print(f"[{idx}/{len(CSV_FILES)}] Skipping {filename} (already complete)", flush=True)
            continue

        print(
            f"[{idx}/{len(CSV_FILES)}] Downloading {filename} "
            f"({expected_size / (1024 * 1024):.1f} MB) ...",
            flush=True,
        )
        _download_with_resume(url, target, expected_size)
        print(f"    Completed {target.name} ({target.stat().st_size / (1024 * 1024):.1f} MB)", flush=True)


if __name__ == "__main__":
    paths = get_paths(load_settings())
    download_csvs(paths.raw_data_dir)
    print("All CIC-IDS2017 CSV files are ready in", paths.raw_data_dir)
