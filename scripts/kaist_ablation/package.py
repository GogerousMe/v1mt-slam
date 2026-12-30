"""Bundle the portable headless KAIST ablation runner into a single .pyz archive."""

from __future__ import annotations

import ast
import hashlib
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STAGE2 = ROOT / "scripts/c0_stage2"
OUT = ROOT / "output/v1mt_submission/kaist_ablation.pyz"
OUT.parent.mkdir(parents=True, exist_ok=True)

MAIN = """import datetime, os, sys, zipfile, subprocess, tempfile
from pathlib import Path
base = Path.cwd() / 'output/v1mt_submission'
base.mkdir(parents=True, exist_ok=True)
work = Path(tempfile.mkdtemp(prefix='kaist-abl-' + datetime.datetime.now().strftime('%Y%m%d-%H%M%S') + '-', dir=str(base)))
print('WORK', work, flush=True)
with zipfile.ZipFile(sys.argv[0]) as z:
    z.extractall(work / 'source')
env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONUTF8='1')
env.pop('LD_LIBRARY_PATH', None)
env.setdefault('OPENBLAS_NUM_THREADS', '1')
env.setdefault('OMP_NUM_THREADS', '1')
sys.exit(subprocess.call([sys.executable, str(work / 'source/run.py')] + sys.argv[1:], env=env))
"""


def patch(name: str, text: str) -> str:
    if name == "include/Visualizer.h":
        assert text.count("viz_thread_->join();") == 1
        text = text.replace(
            "viz_thread_->join();",
            "if (viz_thread_ && viz_thread_->joinable()) viz_thread_->join();",
        )
    if name == "app/RunKAISATData.cpp":
        assert text.count("CV_LOAD_IMAGE_ANYDEPTH") == 1
        text = text.replace("CV_LOAD_IMAGE_ANYDEPTH", "cv::IMREAD_ANYDEPTH")
        text = "#include <unordered_map>\n#include <sstream>\n" + text
        text = text.replace(
            "line_data_vec.clear();\n        std::stringstream ss(line_str);",
            "if (!line_str.empty() && line_str.back()=='\\r') line_str.pop_back();\n"
            "        line_data_vec.clear();\n        std::stringstream ss(line_str);",
        )
        text = text.replace(
            "const std::string& time_str = line_data_vec[0];",
            "if (line_data_vec.size()<2) continue;\n        const std::string& time_str = line_data_vec[0];",
        )
    return text


def main() -> None:
    paths = [
        "config/KAIST.yaml",
        "app/RunKAISATData.cpp",
        "scripts/evaluate_trajectory.py",
    ]
    for pattern in (
        "include/*.h",
        "src/*.cpp",
        "Thirdparty/GeographicLib/include/*",
        "Thirdparty/GeographicLib/src/*.cpp",
    ):
        paths.extend(
            p.relative_to(ROOT).as_posix()
            for p in sorted(ROOT.glob(pattern))
            if p.is_file() and p.name != "Visualizer.cpp"
        )
    for mod in (
        "prepare_kaist_v1mt",
        "c0_pilot",
        "convert_mt_dat_to_txt",
        "generate_full_slam_masks",
        "generate_flow_slam_masks",
        "motion_cone",
        "index_mt_spikes",
        "export_ego_motion",
        "build_camera_motion",
        "m0_common",
    ):
        paths.append(f"scripts/m0/{mod}.py")

    extra = [
        ("CMakeLists.txt", STAGE2 / "CMakeLists.txt"),
        ("Headless.cpp", STAGE2 / "Headless.cpp"),
        ("run.py", HERE / "run.py"),
    ]

    with zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("__main__.py", MAIN)
        for rel in paths:
            src_path = ROOT / rel
            content = patch(rel, src_path.read_text(encoding="utf-8-sig"))
            if src_path.suffix == ".py":
                ast.parse(content, feature_version=(3, 8))
            zf.writestr(rel, content)
        for arcname, src_path in extra:
            content = src_path.read_text(encoding="utf-8-sig")
            if src_path.suffix == ".py":
                ast.parse(content, feature_version=(3, 8))
            zf.writestr(arcname, content)

    digest = hashlib.sha256(OUT.read_bytes()).hexdigest()
    print(f"Built {OUT} ({OUT.stat().st_size} bytes) sha256={digest}")


if __name__ == "__main__":
    main()
