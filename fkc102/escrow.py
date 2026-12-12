"""Isolated output Git, no checkout and no writes to any borrowed object.

Only the future compact envelopes use this store. The source repository stays
at the preregistration commit and supplies a read-only Git alternate. The exact
commit ancestry and canonical archive paths are normal Git objects. No external
filter, conversion at checkout, link to a volatile ZIP, or replaced old evidence.
"""
from hashlib import sha1
from pathlib import Path
import subprocess,os,re,stat
from . import pack

NULL="0"*40
safe=lambda s:bool(re.fullmatch("[0-9a-f]{40}",s))
def require(test,msg):
    if not test:raise ValueError(msg)
def sync(p):
    fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW)
    try:os.fsync(fd)
    finally:os.close(fd)
def sync_path(file,root):
    require(file.is_relative_to(root),"outside store")
    while True:
        sync(file)
        if file==root:break
        file=file.parent

def oid(b):
    return sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()

class Journal:
    def __init__(self,gitdir,branch):
        self.dir=Path(gitdir).absolute()
        self.branch=branch
        require(self.dir==self.dir.resolve()and not self.dir.is_symlink(),"indirect Git path")
        require(re.fullmatch("research/protomind-fkc-102-(law-guided-inquiry|storage-fixture)",branch),
                "unexpected branch")
        self.head="refs/heads/"+branch
    def git(self,*args,data=None,ident=None,index=None):
        env={k:v for k,v in os.environ.items()if not k.startswith("GIT_")}
        env["GIT_TERMINAL_PROMPT"]="0";env["GIT_NO_REPLACE_OBJECTS"]="1"
        if ident:
            for k in ("AUTHOR","COMMITTER"):
                for j,v in zip(("NAME","EMAIL"),ident,strict=True):env["GIT_"+k+"_"+j]=v
        if index:env["GIT_INDEX_FILE"]=str(index)
        return subprocess.check_output(["git","-c","core.packedGitWindowSize=8m","-c","core.packedGitLimit=96m",
          "-c","gc.auto=0","-c","core.fsync=loose-object,index,reference","--git-dir="+str(self.dir),*args],
            env=env,input=data)
    def inspect(self,ref):
        r=self.git("rev-parse","--verify",ref).decode().strip()
        require(safe(r),"unexpected OID")
        return r
    def create(self,base=None,ancestor=None):
        require(not self.dir.exists(),"pre-existing journal")
        self.dir.mkdir(mode=0o700)
        self.git("init","--quiet","--template=","--bare","--initial-branch="+self.branch)
        if base is not None:
            path=Path(base).resolve(strict=True)
            require(path.name=="objects" and path.is_dir() and "\n"not in str(path)and safe(ancestor),"alternate")
            pin=self.dir/"objects/info/alternates"
            with pin.open("xb")as f:f.write(os.fsencode(path)+b"\n")
            sync_path(pin,self.dir)
            require(self.inspect(ancestor+"^{commit}")==ancestor,"lost parent")
            self.setref(self.head,ancestor,NULL)
        sync_path(self.dir/"HEAD",self.dir.parent)
        self.verify(base,ancestor)
    def verify(self,base,ancestor):
        require(self.git("rev-parse","--is-bare-repository")==b"true\n"and
                self.git("symbolic-ref","HEAD").decode().strip()==self.head and
                self.dir.stat().st_uid==os.getuid()and stat.S_IMODE(self.dir.stat().st_mode)==0o700,"invalid journal")
        if base is not None:
            require((self.dir/"objects/info/alternates").read_bytes()==os.fsencode(Path(base).resolve(strict=True))+b"\n"
                    and self.inspect(self.head)==ancestor,"unexpected parent")
    def setref(self,ref,obj,old):
        require(safe(obj)and safe(old)and(ref==self.head or ref.startswith("refs/fkc102/evidence/")),"ref")
        self.git("update-ref",ref,obj,old)
        sync_path(self.dir/ref,self.dir)
        require(self.inspect(ref)==obj,"ref readback")
    def write(self,data):
        obj=self.git("hash-object","-w","--stdin",data=data).decode().strip()
        require(obj==oid(data),"OID mismatch")
        path=self.dir/"objects"/obj[:2]/obj[2:]
        # Existing borrowed bytes cannot be used as a new local sole copy.
        require(path.is_file()and not path.is_symlink(),"no local blob")
        sync_path(path,self.dir)
        require(self.git("cat-file","blob",obj)==data,"post-fsync readback")
        return obj
    def ref(self,name):
        require(re.fullmatch(r"(?:FKC-102_)?(?:pilot|confirmatory)_[0-9]{5}(?:_reproof)?\.zip",name),"unexpected envelope")
        return "refs/fkc102/evidence/"+name
    def read(self,name):
        tag=self.ref(name);obj=self.inspect(tag);data=self.git("cat-file","blob",obj)
        require(oid(data)==obj,"ref drift")
        return data
    def seal(self,name,data):
        tag=self.ref(name)
        current=self.git("for-each-ref","--format=%(refname)",tag)
        if current:
            require(current==(tag+"\n").encode() and self.read(name)==data,"never replace a seal")
            return oid(data)
        obj=self.write(data)
        self.setref(tag,obj,NULL)
        require(self.read(name)==data,"sealed readback")
        return obj
    def assemble(self,previous,files,message,ident):
        """One fresh full index; all new paths only. Never touch a source index."""
        require(previous is None or self.inspect(self.head)==previous,"unexpected parent")
        index=self.dir/"assembly"
        require(not index.exists()and files,"existing or empty assembly")
        existing=set()
        if previous:
            self.git("read-tree",previous,index=index)
            existing=set(self.git("ls-tree","-rz","--name-only",previous).decode().split("\0"))
        else:self.git("read-tree","--empty",index=index)
        body=[];wanted={}
        for name,data in sorted(files.items()):
            require(name not in existing and name.startswith("fkc102/") and
                    all(re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_.-]*",n)for n in name.split("/")),"not a fresh path")
            if name.endswith(".zip"):
                require(name=="fkc102/results/"+Path(name).name and self.read(Path(name).name)==data,"unsealed archive")
                obj=self.inspect(self.ref(Path(name).name))
            else:obj=self.write(data)
            body.append(("100644 "+obj+"\t"+name+"\0").encode())
            wanted[name]=obj
        self.git("update-index","-z","--index-info",data=b"".join(body),index=index)
        tree=self.git("write-tree",index=index).decode().strip()
        require(safe(tree),"failed tree")
        self.git("diff-index","--cached","--exit-code",tree,index=index)
        arguments=["commit-tree",tree]+(["-p",previous]if previous else [])
        commit=self.git(*arguments,data=(message.strip()+"\n").encode(),ident=ident).decode().strip()
        require(safe(commit)and self.inspect(commit+"^{tree}")==tree,"commit")
        if previous:
            require(self.inspect(commit+"^")==previous,"chain")
            changes=self.git("diff","--name-status","-z","--no-renames",previous,commit).decode().split("\0")[:-1]
            require(changes[0::2]==["A"]*len(files)and sorted(changes[1::2])==sorted(files),"not append-only")
        for name,data in files.items():
            require(self.inspect(commit+":"+name)==wanted[name]and
                    self.git("cat-file","blob",commit+":"+name)==data,"committed byte mismatch")
        for path in (self.dir/"objects").glob("[0-9a-f][0-9a-f]/*"):
            if path.is_file():sync_path(path,self.dir)
        sync_path(index,self.dir)
        self.setref(self.head,commit,previous or NULL)
        return commit,tree
