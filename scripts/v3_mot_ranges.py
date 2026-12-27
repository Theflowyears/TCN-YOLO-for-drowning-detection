"""Bounded byte ranges from the pinned mirror. Only training members are eligible."""
import io,zipfile
from v3_sea_mot import *
ETAG='"7345484584fbebcb140819725e92d85e0653450957c9f75c7c19e82471abf9a0"'


def fetch(a,b):
    if not 0<=a<b<=SIZE or b-a>32<<20:raise ValueError('invalid range')
    for i in range(4):
        try:
            with requests.get(ZIP,headers={'Range':f'bytes={a}-{b-1}'},timeout=(10,60),stream=True) as r:
                r.raise_for_status()
                if (r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {a}-{b-1}/{SIZE}' or
                        r.headers.get('ETag')!=ETAG):raise ValueError('unexpected range')
                body=r.content
                if len(body)!=b-a:raise OSError('truncated')
                return body
        except OSError as e:
            if i==3 or getattr(getattr(e,'response',None),'status_code',500)<500:
                raise OSError(f'range failure {a} {b}') from None
            time.sleep(2**i)


class Remote(io.RawIOBase):
    def __init__(self):
        self.pos=0
        self.start=0
        self.buf=b''

    def seekable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=[0,self.pos,SIZE][whence]+offset
        if self.pos<0:raise ValueError('negative offset')
        return self.pos

    def read(self,n=-1):
        a=self.pos
        b=SIZE if n<0 else min(SIZE,a+n)
        if b<=a:return b''
        if not self.start<=a<=b<=self.start+len(self.buf):
            if a>SIZE-(16<<20):
                self.start=SIZE-(16<<20)
                tail=DEST/'central.bin'
                if not tail.exists():
                    tail.with_suffix('.part').write_bytes(fetch(self.start,SIZE))
                    tail.with_suffix('.part').rename(tail)
                self.buf=tail.read_bytes()
            else:
                self.start=a
                self.buf=fetch(a,b)
        self.pos=b
        return self.buf[a-self.start:b-self.start]


if __name__=='__main__':
    with zipfile.ZipFile(Remote()) as z:
        print(len(z.filelist))
        train=[i for i in z.filelist if 'train' in i.filename and not i.is_dir()]
        print(len(train),[(i.filename,i.header_offset,i.compress_size) for i in train[:4]+train[-2:]])
