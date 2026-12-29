"""Sequential reader for ROS1 bag v2, limited to VIODE Image and pose messages."""
import bz2
import io
import struct
import numpy as np


def u(b,i=0):
    return struct.unpack_from("<I",b,i)[0]


def block(f):
    raw=f.read(4)
    if not raw:
        return None
    size=u(raw)
    if size>512*1024*1024:
        raise ValueError("oversized bag record")
    data=f.read(size)
    if len(data)!=size:
        raise EOFError("truncated ROS bag")
    return data


def fields(raw):
    f=io.BytesIO(raw)
    result={}
    while True:
        part=block(f)
        if part is None:
            return result
        key,value=part.split(b"=",1)
        result[key.decode()]=value


def messages(f,connections):
    while True:
        raw=block(f)
        if raw is None:
            return
        h=fields(raw)
        data=block(f)
        op=h['op'][0]
        if op==5:
            method=h['compression'].decode()
            if method=='bz2':
                data=bz2.decompress(data)
            elif method=='lz4':
                import lz4.frame
                data=lz4.frame.decompress(data)
            elif method!='none':
                raise ValueError(method)
            if len(data)!=u(h['size']):
                raise ValueError('invalid chunk size')
            yield from messages(io.BytesIO(data),connections)
        elif op==7:
            connections[u(h['conn'])]=(h['topic'].decode(),fields(data)['type'].decode())
        elif op==2:
            topic,kind=connections[u(h['conn'])]
            if topic.strip('/') in ('cam0/image_raw','cam0/segmentation','odometry'):
                ts=u(data,4)*10**9+u(data,8)
                yield topic.strip('/'),kind,ts,data,16+u(data,12)


def frames(f,connections):
    if f.readline(64)!=b"#ROSBAG V2.0\n":
        raise ValueError("expected ROS1 bag v2")
    for topic,kind,t,d,i in messages(f,connections):
        if topic=='odometry':
            if kind=='nav_msgs/Odometry':
                i+=4+u(d,i)
            elif kind not in ('geometry_msgs/PoseStamped','geometry_msgs/PoseWithCovarianceStamped'):
                raise ValueError(kind)
            yield topic,t,np.array(struct.unpack_from('<7d',d,i)),kind
        else:
            if kind!='sensor_msgs/Image':
                raise ValueError(kind)
            h,w,l=struct.unpack_from("<III",d,i)
            enc=d[i+12:i+12+l].decode().lower()
            j=i+13+l
            step,n=struct.unpack_from("<II",d,j)
            ch={'rgb8':3,'bgr8':3,'rgba8':4,'bgra8':4}.get(enc)
            if (w,h)!=(752,480) or not ch or n!=step*h:
                raise ValueError((topic,w,h,enc,step,n))
            im=np.frombuffer(d,np.uint8,count=n,offset=j+8).reshape(h,step)[:,:w*ch].reshape(h,w,ch)[:,:,:3]
            if enc.startswith('bgr'):
                im=im[:,:,::-1]
            yield topic,t,im.copy(),enc
