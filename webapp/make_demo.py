"""Build the SONAR demo: synthetic shape images + a tiny model trained on them.

    python -m webapp.make_demo

Writes everything under demo/ (kept out of git). DEMO ONLY: the images are
geometric shapes standing in for organs, not ultrasound, and the scores mean
nothing. Takes about a minute on a laptop CPU.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "demo"
CONFIG = """# DEMO ONLY: tiny model trained on synthetic shapes (not ultrasound).
run_name: DEMO_synthetic_shapes
seed: 42
device: cpu
data:
  metadata_csv: demo/data/metadata.csv
  image_dir: demo/data/images
  classes_json: demo/data/classes.json
  min_train_images: 5
  domain: all
  image_size: 64
  crop_box: null
  hflip: false
  num_workers: 0
model: {backbone: resnet18, pretrained: false, mode: finetune, checkpoint_path: null}
train: {epochs: 15, batch_size: 16, lr_head: 1.0e-2, lr_backbone: 1.0e-3, weight_decay: 0.0, early_stopping_patience: 6, amp: false, class_weighted_loss: true}
eval: {batch_size: 16, checkpoint: null}
export: {format: torchscript}
output: {dir: demo/results}
"""


def run(*args: str) -> None:
    subprocess.run([sys.executable, "-m", *args], cwd=ROOT, check=True)


def main() -> None:
    shutil.rmtree(DEMO / "data", ignore_errors=True)
    shutil.rmtree(DEMO / "results", ignore_errors=True)
    DEMO.mkdir(exist_ok=True)
    (DEMO / "demo_config.yaml").write_text(CONFIG, encoding="utf-8")
    run("bd_usbench.scripts.make_synthetic", "--out", "demo/data",
        "--images-per-patient", "10", "--image-size", "256")
    run("bd_usbench.scripts.train", "--config", "demo/demo_config.yaml")
    run("bd_usbench.scripts.evaluate", "--track", "a", "--config", "demo/demo_config.yaml")
    shutil.rmtree(DEMO / "results" / "DEMO_synthetic_shapes" / "checkpoints", ignore_errors=True)
    print("\nDemo ready in demo/. Start it with 'Start SONAR Demo.command'.")


if __name__ == "__main__":
    main()
