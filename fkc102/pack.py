"""Self-contained ordered study capsule; metadata and byte-transformation only.

Used after an actor has completed, never while generating its choices or data.
Every member and the original logical ZIP are reproduced exactly before release.
"""
from hashlib import sha256
from zipfile import ZIP_STORED,ZIP_DEFLATED,ZipFile,ZipInfo
from pathlib import Path
from io import BytesIO
import json,sys,zlib,gzip,subprocess,ctypes

STAMP=(2026,12,12,0,0,0)
SCHEMA="pm.ordered-capsule.1"
SMALL=64*1024**2
WIDE=256*1024**2
CODEC=dict(implementation="CPython",python=[3,13,5],zlib="1.3.1",
           raw_gzip=5,proof_gzip=4,mtime=0,creation=list(STAMP),deflate="default")

def demand(condition,note):
    if not condition:raise ValueError(note)
def runtime():
    demand(sys.implementation.name=="cpython" and list(sys.version_info[:3])==CODEC["python"] and
           zlib.ZLIB_RUNTIME_VERSION==CODEC["zlib"],"codec runtime")
def hashof(b):return sha256(b).hexdigest()
def card(b):return {"bytes":len(b),"sha256":hashof(b)}
def canon(x):return (json.dumps(x,separators=(",",":"),sort_keys=True,ensure_ascii=True,allow_nan=False)+"\n").encode()
def metadata(e):
    return {k:(v.hex()if isinstance(v,bytes) else list(v)if isinstance(v,tuple)else v)
            for k in ZipInfo.__slots__ if not k.startswith("_")for v in [getattr(e,k)]}
def transform(b,kind,member):
    if not member.endswith(".gz"):return b
    return gzip.compress(b,compresslevel=CODEC[kind+"_gzip"],mtime=0)
def names(kind,cohort,seed,arms):
    demand(kind in ("raw","proof")and cohort in ("pilot","confirmatory") and
           type(seed)is int and 1<=seed<10000000 and len(arms)==len(set(arms)) and
           1<=len(arms)<=8 and all(type(a)is str and len(a)==1 and a in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"for a in arms),
           "member schema")
    if kind=="raw":return [f"{seed}/{a}.json.gz"for a in arms]
    return [f"{cohort}-reports/{seed}.json",f"{cohort}-pack/{seed}.json"]+[
                f"{cohort}-replay/{seed}/{a}{suffix}"for a in arms for suffix in (".json",".trace.json.gz")]
def zipbytes(parts,kind="raw"):
    b=BytesIO()
    with ZipFile(b,"w")as z:
        for name,source in parts:
            z.writestr(ZipInfo(name,date_time=STAMP),source,compress_type=ZIP_DEFLATED if kind=="proof"else ZIP_STORED)
    return b.getvalue()
def envelope(index,data):
    return zipbytes([("INDEX.json",canon(index)),("DATA.zst",data)])
def zcompress(data,level):
    demand(0<len(data)<=WIDE,"total")
    args=["zstd","-q","-c","--single-thread",level,"--check","--long=26","--stream-size="+str(len(data))]
    return subprocess.run(args,input=data,stdout=subprocess.PIPE,check=True).stdout
def expand(data,expected):
    demand(6<len(data)<=SMALL and data[:4]==bytes.fromhex("28b52ffd") and
           data[4]&31==4 and type(expected)is int and 0<expected<=WIDE,"frame or length")
    descriptor=data[5]
    window=(1<<(10+(descriptor>>3)))
    demand((expected if data[4]&32 else window+(window//8)*(descriptor&7))<=SMALL,"oversized window")
    lib=ctypes.CDLL("libzstd.so.1")
    series=lib.ZSTD_findFrameCompressedSize
    series.argtypes=[ctypes.c_char_p,ctypes.c_size_t];series.restype=ctypes.c_size_t
    content=lib.ZSTD_getFrameContentSize
    content.argtypes=series.argtypes;content.restype=ctypes.c_ulonglong
    demand(series(data,len(data))==len(data) and content(data,len(data))==expected,"frame or expanded size")
    decode=lib.ZSTD_decompress
    decode.argtypes=[ctypes.c_void_p,ctypes.c_size_t,*series.argtypes];decode.restype=ctypes.c_size_t
    target=bytearray(expected);out=(ctypes.c_char*expected).from_buffer(target)
    demand(decode(out,expected,data,len(data))==expected,"decompression")
    return target

def own(entries,raw,kind,cohort,seed,arms):
    """Produce a complete index from an exact original ZipFile listing."""
    wanted=names(kind,cohort,seed,arms)
    demand([v.filename for v in entries]==wanted and len(raw)<=WIDE,"order")
    return dict(schema=SCHEMA,codec=CODEC,kind=kind,seed=seed,cohort=cohort,arms=list(arms),
                logical_zip=card(raw),members=[])
def cell(info,start,plain,member):
    return dict(name=info.filename,offset=start,plain=card(plain),member=card(member),metadata=metadata(info))

def encode(raw,kind,cohort,seed,arms):
    """Read a trusted original only; no implicit extraction of foreign ZIP files."""
    runtime()
    demand(len(raw)<=WIDE,"oversize input")
    with ZipFile(BytesIO(raw))as z:
        entries=z.infolist();catalogue=own(entries,raw,kind,cohort,seed,arms)
        demand(not z.comment and sum(e.file_size for e in entries)<=WIDE,"unexpected ZIP")
        all_raw=bytearray()
        for e in entries:
            part=z.read(e);data=gzip.decompress(part)if e.filename.endswith(".gz")else part
            demand(len(all_raw)+len(data)<=WIDE,"oversize archive")
            catalogue["members"].append(cell(e,len(all_raw),data,part))
            all_raw.extend(data)
    # Post-acquisition frame choice only. The already sealed two raw pilot
    # ZIPs remain reproducible. All decoded and logical pins are identical.
    level="-4" if cohort=="pilot" and kind=="raw" else "-18"
    frame=zcompress(all_raw,level);catalogue.update(decoded=card(all_raw),frame=card(frame))
    capsule=envelope(catalogue,frame)
    demand(len(capsule)<=SMALL,"capsule too large")
    del all_raw
    restored=restore(capsule,card(capsule),kind,cohort,seed,arms)
    demand(raw==restored,"ZIP before and after differ")
    return capsule

def components(package):
    with ZipFile(BytesIO(package))as z:
        entries=z.infolist()
        demand(not z.comment and [e.filename for e in entries]==["INDEX.json","DATA.zst"] and
            sum(e.file_size for e in entries)<=SMALL and entries[0].file_size<=65536 and
            all(e.compress_type==0 and e.file_size>0 and e.file_size==e.compress_size for e in entries),"envelope")
        index,frame=map(z.read,entries)
    table=json.loads(index)
    demand(package==envelope(table,frame),"noncanonical index, hidden data, duplicate key or metadata")
    return table,frame

def restore(package,expected,kind,cohort,seed,arms):
    """Only an independently pinned outer container is an input. Decode bounded data."""
    runtime()
    demand(len(package)<=SMALL and canon(card(package))==canon(expected),"unverified capsule")
    table,frame=components(package)
    wanted=names(kind,cohort,seed,arms);items=table["members"]
    demand([e["name"]for e in items]==wanted and canon(table["frame"])==canon(card(frame)),"invalid index")
    total=table["decoded"]["bytes"];data=expand(frame,total)
    demand(canon(table["decoded"])==canon(card(data)),"wrong expanded stream")
    offset=0;members=[];count=0
    for i,item in enumerate(items):
        n=item["plain"]["bytes"]
        demand(type(item["offset"])is int and item["offset"]==offset and type(n)is int and
               0<n<=total-offset,"invalid member interval")
        part=data[offset:offset+n]
        demand(canon(item["plain"])==canon(card(part)),"changed member")
        rec=transform(bytes(part),kind,wanted[i])
        demand(canon(card(rec))==canon(item["member"]),"stored member mismatch")
        count+=len(rec);demand(count<=WIDE,"ZIP too large")
        members.append((wanted[i],rec));offset+=n
    demand(offset==total,"tail")
    original=zipbytes(members,kind)
    with ZipFile(BytesIO(original))as z:
        entries=z.infolist();check=own(entries,original,kind,cohort,seed,arms)
        for item,e in zip(items,entries,strict=True):
            check["members"].append({**item,"metadata":metadata(e)})
            demand(set(item)=={"name","offset","plain","member","metadata"},"unexpected metadata")
    check.update(decoded=card(data),frame=card(frame))
    demand(canon(table)==canon(check),"changed ZIP properties")
    return original
