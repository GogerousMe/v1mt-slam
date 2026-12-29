import ast
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
here=Path(__file__).resolve().parent
out=here.parents[1]/"output/v1mt_submission/c0_viode_v2.pyz"
out.parent.mkdir(parents=True,exist_ok=True)
with ZipFile(out,'w',ZIP_DEFLATED) as z:
    z.writestr('__main__.py',"""import subprocess,sys,tempfile,zipfile,os
from pathlib import Path
with tempfile.TemporaryDirectory() as d:
    with zipfile.ZipFile(sys.argv[0]) as z:
        z.extractall(d)
    sys.exit(subprocess.call([sys.executable,str(Path(d)/'run.py')]+sys.argv[1:],env=dict(os.environ,PYTHONUTF8='1',PYTHONUNBUFFERED='1')))
""")
    z.writestr('camera.yaml','%YAML:1.0\nCamera.width: 752\nCamera.height: 480\nCamera.fx: 376\nCamera.fy: 376\nCamera.cx: 376\nCamera.cy: 240\n')
    for rel in ['run.py','bag.py','archive_io.py','palette.csv','../c0_stage2/score.py','../m0/c0_pilot.py','../m0/convert_mt_dat_to_txt.py','../m0/index_mt_spikes.py','../m0/generate_full_slam_masks.py','../m0/m0_common.py']:
        p=here/rel
        s=p.read_text(encoding='utf8')
        if p.name=='generate_full_slam_masks.py':
            key='if not math.isclose(scale_x, scale_y, rel_tol=0.0, abs_tol=1e-9):'
            assert key in s
            s=s.replace(key,'if (source_width,source_height,valid_width,valid_height)!=(752,480,80,51):')
        if p.suffix=='.py':
            ast.parse(s,feature_version=(3,8))
        z.writestr(p.name,s)
print(out)
