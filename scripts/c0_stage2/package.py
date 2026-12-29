"""Build the portable lxm2 pilot without modifying the production source tree."""
import ast
from pathlib import Path
import zipfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/"output/v1mt_submission/c0_stage2.pyz"
OUT.parent.mkdir(parents=True,exist_ok=True)
MAIN="""import datetime, os, sys, zipfile, subprocess, tempfile
from pathlib import Path
base=Path.cwd()/'output/v1mt_submission'
base.mkdir(parents=True,exist_ok=True)
work=Path(tempfile.mkdtemp(prefix='e2-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S')+'-',dir=str(base)))
print('WORK',work,flush=True)
with zipfile.ZipFile(sys.argv[0]) as z:
    z.extractall(work/'source')
env=dict(os.environ,PYTHONUNBUFFERED='1',PYTHONUTF8='1')
env.pop('LD_LIBRARY_PATH',None)
env.setdefault('OPENBLAS_NUM_THREADS','1')
env.setdefault('OMP_NUM_THREADS','1')
sys.exit(subprocess.call([sys.executable,str(work/'source/run.py')]+sys.argv[1:],env=env))
"""


def patch(name,s):
    if name=="include/Visualizer.h":
        assert s.count('viz_thread_->join();')==1
        s=s.replace('viz_thread_->join();','if (viz_thread_ && viz_thread_->joinable()) viz_thread_->join();')
    if name=="app/RunKAISATData.cpp":
        assert s.count('CV_LOAD_IMAGE_ANYDEPTH')==1
        s=s.replace('CV_LOAD_IMAGE_ANYDEPTH','cv::IMREAD_ANYDEPTH')
        s='#include <unordered_map>\n#include <sstream>\n'+s
        s=s.replace('line_data_vec.clear();\n        std::stringstream ss(line_str);',
                    "if (!line_str.empty() && line_str.back()=='\\r') line_str.pop_back();\n        line_data_vec.clear();\n        std::stringstream ss(line_str);")
        s=s.replace('const std::string& time_str = line_data_vec[0];','if (line_data_vec.size()<2) continue;\n        const std::string& time_str = line_data_vec[0];')
    return s


with zipfile.ZipFile(OUT,"w",compression=zipfile.ZIP_DEFLATED) as z:
    z.writestr("__main__.py",MAIN)
    paths=["config/KAIST.yaml","app/RunKAISATData.cpp","scripts/evaluate_trajectory.py"]
    for pattern in ("include/*.h","src/*.cpp","Thirdparty/GeographicLib/include/*","Thirdparty/GeographicLib/src/*.cpp"):
        paths.extend(p.relative_to(ROOT).as_posix() for p in ROOT.glob(pattern) if p.is_file() and p.name!="Visualizer.cpp")
    paths.extend("scripts/m0/"+n+".py" for n in ("prepare_kaist_v1mt","c0_pilot","convert_mt_dat_to_txt",
        "generate_full_slam_masks","index_mt_spikes","export_ego_motion","build_camera_motion","m0_common"))
    for name in paths+["CMakeLists.txt","Headless.cpp","run.py","score.py"]:
        p=(ROOT if name in paths else HERE)/name
        s=patch(name,p.read_text(encoding="utf-8-sig"))
        if p.suffix==".py":
            ast.parse(s,feature_version=(3,8))
        z.writestr(name,s)
print(OUT)
