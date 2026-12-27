# Third-Party Licenses & Compliance Notice

This repository (`drone-rescue-rewrite`) is a research prototype that uses
third-party software packages, pretrained models, and external datasets. Users
must comply with each upstream license prior to redistribution, commercial use,
or deployment.

## Software & Pretrained Models

| Component | Version / Source | License | Compliance Notes |
| :--- | :--- | :--- | :--- |
| `ultralytics` (YOLO11, YOLO26, YOLOv8) | `==8.4.61` | **GNU AGPL-3.0** (or commercial Ultralytics Enterprise license) | Strong copyleft. Any redistribution or network service deployment of software incorporating Ultralytics requires compliance with AGPL-3.0 source-availability obligations or a commercial license. |
| `torch` / `torchvision` (incl. Swin3D-T, R(2+1)D-18) | `2.9.0+cu126` / `0.24.0+cu126` | **BSD-3-Clause** (pretrained Kinetics-400 weights subject to upstream terms) | Retain copyright notices. |
| `opencv-python-headless` | `==5.0.0.93` | **Apache-2.0** | Retain Apache-2.0 notice. |
| `numpy` / `scipy` / `matplotlib` | See `requirements-rescue-cu126.txt` | **BSD-3-Clause / PSF-like** | Standard permissive notices. |
| `lucide` icons (`web-ui/`) | See `web-ui/LICENSE-lucide.txt` | **ISC** | License text bundled in `web-ui/LICENSE-lucide.txt`. |

## Datasets & Research Components

| Dataset / Source | License / Status | Notes |
| :--- | :--- | :--- |
| Global Drowning Incident Database (IDRA) | **GNU LGPL v3.0** | Formal license confirmation notice received 2026-12-24 (`research@idra.world`). Comply with attribution, notice retention, and LGPL v3.0 linking/source obligations upon redistribution. |
| SeaDronesSee | **CC0-1.0** | Recorded in `data/manifests/source_licenses.jsonl`. |
| MOBDrone / DVIDS / Public Pool & Civilian Clips | Individual upstream terms | **Not redistributed.** Raw video media and extracted frames are gitignored and excluded from paper releases for privacy and third-party rights compliance. |

## Raw Media Privacy Policy

No raw drowning accident videos, news broadcasts, identifiable human faces, or
video frames are tracked in Git or distributed in release/paper bundles. Paper
figures contain exclusively abstract numerical plots.
