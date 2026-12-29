"""Read members of the checksum-verified VIODE archive, including Deflate64."""
from contextlib import contextmanager
from pathlib import Path
import shutil
import subprocess
import tempfile
import zlib


def verified(f,info):
    crc=0
    for block in iter(lambda:f.read(2**20),b''):
        crc=zlib.crc32(block,crc)
    if f.tell()!=info.file_size or crc!=info.CRC:
        raise ValueError('Bag size or CRC mismatch: '+info.filename)
    f.seek(0)
    if f.read(13)!=b'#ROSBAG V2.0\n':
        raise ValueError('Not a ROS1 v2 bag: '+info.filename)
    f.seek(0)
    return f


@contextmanager
def open_bag(archive,name,work):
    info=archive.getinfo(name)
    src=Path(archive.filename).resolve()
    print('ZIP member',name,'method',info.compress_type,'bytes',info.file_size,flush=True)
    try:
        stream=archive.open(info)
    except NotImplementedError:
        stream=None
    if stream is not None:
        with stream:
            yield stream
        return
    # Only use paths from the archive whose published digest was checked by run.py.
    local=src.parent/name
    if local.is_file():
        print('Checking extracted bag',local,flush=True)
        with local.open('rb') as f:
            yield verified(f,info)
        return
    exe=next((shutil.which(x) for x in ('7zz','7z','7za') if shutil.which(x)),None)
    if not exe:
        raise RuntimeError('Install p7zip-full or extract '+name+' under '+str(src.parent)+' and keep the ZIP.')
    if shutil.disk_usage(work).free<info.file_size+1024**3:
        raise RuntimeError('Need free space for one bag plus 1 GiB in '+str(work))
    print('Extracting one member with',exe,flush=True)
    with tempfile.TemporaryFile(dir=work) as f, (work/'extract.log').open('xb') as log:
        rc=subprocess.call([exe,'x','-so',str(src),name],stdout=f,stderr=log,stdin=subprocess.DEVNULL)
        if rc:
            raise RuntimeError('7-Zip failed, exit %d. See extract.log'%rc)
        f.seek(0)
        yield verified(f,info)
