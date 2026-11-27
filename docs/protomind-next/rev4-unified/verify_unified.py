"""Restricted validation. Synthetic windows and one observed Rev31 checkpoint only."""
import argparse
from dataclasses import replace
import hashlib
import io
import itertools
import json
from pathlib import Path
import sys
import zipfile
import ast
import torch

STAGE_B_SHA = "2715106696d77f25246e8e01e6225c45a8612ffc7382962fa1da8835dd2782a4"
OLD_W2_SHA = "8dc86e556c09ebe439960f5a3e985a39fc1f7c1a2757766a69b4190681b2c480"


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def diff(a,b):
    return float((a-b).detach().abs().max())


def tree(a,b):
    if torch.is_tensor(a):
        return torch.equal(a,b)
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(tree(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):
        return len(a)==len(b) and all(tree(x,y) for x,y in zip(a,b))
    return a==b


def fixture(phase):
    rng = torch.Generator().manual_seed(11+phase)
    s = torch.rand((3,2,2,8,2),generator=rng,dtype=torch.float64)*2-1
    o,a = s.unbind(-1)
    y = .28*o+.23*(2*a).sin()+.18*(a+.5*o).tanh().square()
    y = y+.02*torch.randn(y.shape,generator=rng,dtype=torch.float64)
    return torch.stack((o,a,y),-1).unbind(1)


def backward(model,opt,s,q,arm):
    opt.zero_grad(set_to_none=True)
    loss,b = model.window(s,q,arm)
    loss.backward()
    g = {k:v.grad.detach().clone() if v.grad is not None else None for k,v in model.named_parameters()}
    assert all(t is None or t.isfinite().all() for t in g.values())
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),5)
    opt.step()
    return loss.detach(), b, g, norm.detach()


def parity(uni,s,q):
    torch.manual_seed(81)
    baseline = uni.old_make(uni.K1,torch.float64)
    rng = torch.get_rng_state()
    torch.manual_seed(81)
    candidate = uni.make(uni.R4+"_K1Only")
    result = {"rng":torch.equal(rng,torch.get_rng_state()),
              "init":tree(baseline.state_dict(),candidate.state_dict())}
    old_opt = torch.optim.AdamW(baseline.parameters(),lr=.005,weight_decay=1e-4)
    new_opt = uni.optimizer(candidate)
    old = backward(baseline,old_opt,s,q,uni.K1)
    new = backward(candidate,new_opt,s,q,uni.R4+"_K1Only")
    result.update(loss=tree(old[0],new[0]), seven_tensor_bundles=tree(old[1],new[1]),
                  grads=tree(old[2],new[2]), clip_norm=tree(old[3],new[3]),
                  updated_theta=tree(baseline.state_dict(),candidate.state_dict()),
                  optimizer=tree(old_opt.state_dict(),new_opt.state_dict()),
                  seal_sizes={k:list(v.shape) for k,v in old[1][0].items()})
    for p in old[1]:
        assert len(p)==7
    s1,q1 = fixture(1)
    with torch.no_grad():
        ba,_,_=baseline.adapt(s1[0])
        bb,_,_=candidate.adapt(s1[0])
        ha=uni.encode(baseline.gru,q1[0])
        hb=uni.encode(candidate.gru,q1[0])
        result['predict']=tree(baseline.predict(ha,q1[0][...,1],ba),
                               candidate.predict(hb,q1[0][...,1],bb))
    assert all(v is True for k,v in result.items() if k!="seal_sizes")
    return result


def enumeration(uni):
    dtype=torch.float64
    t=torch.tensor([[[.75,.25],[.4,.6]],[[.8,.2],[.3,.7]],[[.7,.3],[.2,.8]]],dtype=dtype)
    e=torch.linspace(.13,.91,12,dtype=dtype).reshape(3,2,2)
    lp,_,xi=uni.log_filter(t.log(),e.log(),smooth=True)
    paths=list(itertools.product(range(2),repeat=4))
    def joint(path):
        return .5*torch.stack([t[i,path[i],path[i+1]]*e[i,path[i],path[i+1]] for i in range(3)]).prod()
    w=torch.stack([joint(p) for p in paths])
    post=torch.zeros_like(t)
    for p,prob in zip(paths,w/w.sum()):
        for i in range(3):
            post[i,p[i],p[i+1]]+=prob
    p=torch.tensor(.3,dtype=dtype,requires_grad=True)
    t2=torch.stack((1-p,p,p,1-p)).reshape(2,2)
    em=torch.tensor([[.9,.1],[.8,.2]],dtype=dtype)
    ll,_,_=uni.log_filter(t2.expand(2,-1,-1).log(),em[:,None,:].expand(-1,2,-1).log())
    g1=torch.autograd.grad(ll[0],p,retain_graph=True)[0]
    g2=torch.autograd.grad(ll.sum(),p)[0]
    errors=dict(LL=diff(lp.sum(),w.sum().log()),xi=diff(xi,post),
                one_step_grad=float(g1),two_step_grad=float(g2))
    assert max(errors['LL'],errors['xi'],abs(errors['one_step_grad']))<1e-12
    assert abs(errors['two_step_grad'])>.5
    return errors


def load_old(a,model):
    if sha(a)!=OLD_W2_SHA:
        raise ValueError("observed W2 source archive SHA-256 mismatch")
    with zipfile.ZipFile(a) as f:
        def get(n):
            return torch.load(io.BytesIO(f.read(n)),weights_only=True,map_location='cpu')
        model.k1.load_state_dict(get("jobs/W2_272002_N1_Rev31_EBOF/w80_theta.pt"))
        d=get("eval_data/W2_272002.pt")
        return d


def evaluator_grid(d):
    import numpy as np
    from pm_astra_next import worlds
    errs, saved = [], []
    for g,i,j in itertools.product(range(3),range(2),range(8)):
        tr = d['Q'][g,i,j].numpy()
        law = worlds.law('W2',272002,900000+i,+1)
        args=(tr[:,0],tr[:-1,1],law,g,float(tr[-1,1]),float(d['A'][g,i,j]))
        p64=worlds.w2_exact_grid_target(*args,G=64)[0]
        p128=worlds.w2_exact_grid_target(*args,G=128)[0]
        errs.append(p64-p128)
        saved.append(p64-float(d['Y'][g,i,j,0]))
    rms=float(np.sqrt(np.mean(np.square(errs))))
    assert rms<1e-6 and max(map(abs,saved))<1e-12
    return dict(probes=len(errs),rms=rms,max=max(map(abs,errs)),archive_max=max(map(abs,saved)))


def gates(uni,model,s,q,label):
    model.eval()
    out=[]
    with torch.no_grad():
        p0=None
        for g in range(3):
            # Each probe retains its own factual prefix.
            trace=q[g].flatten(0,1) if q[g].ndim==4 else q[g]
            repeat=trace.size(0)//s[g].size(0)
            def expanded(bundle):
                if repeat==1:
                    return bundle
                rep=lambda t:t.repeat_interleave(repeat,dim=0)
                p=bundle.parent
                new=uni.Parents({k:rep(v) for k,v in p.k1.items()},rep(p.k2_w),rep(p.k2_rms))
                return uni.Bundle(new,rep(bundle.k2_state),rep(bundle.k2_operator),rep(bundle.k2_var),
                                  rep(bundle.log_weights),rep(bundle.log_weights2),bundle.kinds,bundle.has_k1)
            def inspect(bundle, tr=trace, loop=False):
                return model.query(expanded(bundle),tr,-tr[...,1],open_loop=loop)
            b,d=model.adapt(s[g],p0)
            lp, e, logs, weights = inspect(b)
            chain=diff(lp.sum(1),torch.logsumexp(expanded(b).log_weights+logs.sum(1),-1))
            changed=trace.clone()
            changed[:,-1,2]+=17
            altered=inspect(b,changed)
            assert torch.equal(altered[1],e) and torch.equal(altered[3],weights), (label,g)
            solo=torch.full_like(b.log_weights,-torch.inf)
            solo[:,1]=0
            pure=replace(b,log_weights=solo)
            null=inspect(pure)
            alt=trace.clone()
            alt[...,1]=alt[...,1]*-.7+.13
            null_hist=inspect(pure,alt)
            transition_only=solo.clone()
            transition_only[:,1],transition_only[:,2]=-torch.inf,0.
            transit=inspect(replace(b,log_weights=transition_only))[1]
            op=s[g].new_zeros((len(s[g]),17)) if p0 is None else uni.canonical(p0.k2_w,p0.k2_rms)
            grid=torch.linspace(-1,1,32,dtype=s[g].dtype).expand(len(s[g]),-1)
            sv=torch.linalg.svdvals(model.k2.compile_basis(grid)[0]).square()
            compile_rank=float(sv.sum().square()/sv.square().sum())
            heldout={}
            op=op.repeat_interleave(repeat,dim=0)
            eval_action=trace[:,-1:,1]
            for i,kind in enumerate(b.kinds):
                teacher=d['k2_teacher'][i][:,3:].repeat_interleave(repeat,dim=0)
                def compile_diff(a):
                    u=(model.k2.features(a,op,kind)*teacher[:,None]).sum(-1)
                    c=expanded(b).k2_operator[:,i]
                    v=(model.k2.compile_basis(a)*c[:,None]).sum(-1)
                    return v-u
                heldout[kind]=float((compile_diff(eval_action)-compile_diff(-eval_action)).square().mean())
            zrow=dict(gen=g+1, chain=chain, null_effect=float(null[1].abs().max()),
                      null_history=diff(null[0],null_hist[0]),null_mass=d['null_mass'].tolist(),
                      transition_only_effect=float(transit.abs().max()),
                      k1_compile_rank=d['k1']['rank'].tolist(),k1_virtual_mse=d['k1']['virt_mse'].tolist(),
                      k2_compile_rank=compile_rank,k2_virtual_mse=d['k2_virtual_mse'].tolist(),
                      k2_heldout_signal_mse=heldout,
                      open_loop_difference=diff(inspect(b,loop=True)[1],e))
            assert max(chain,zrow['null_effect'],zrow['null_history'])<1e-12
            if p0 is not None:
                g_diff={}
                g_lp={}
                for scale in (-2.5,.125,4.,-7.):
                    gp=uni.Parents(dict(p0.k1,w_inline=p0.k1['w_inline']*scale,
                                        s_rms=p0.k1['s_rms']*abs(scale)),
                                   p0.k2_w*scale,p0.k2_rms*abs(scale))
                    bg,dg=model.adapt(s[g],gp)
                    pv=inspect(bg)
                    assert torch.equal(d['promoted'],dg['promoted'])
                    assert torch.equal(d['start'],dg['start'])
                    g_diff[str(scale)]=diff(pv[1],e)
                    g_lp[str(scale)]=diff(pv[0],lp)
                gp=uni.Parents(dict(p0.k1,w_inline=-2.5*p0.k1['w_inline'],
                                    s_rms=2.5*p0.k1['s_rms']),
                               -2.5*p0.k2_w,2.5*p0.k2_rms)
                for name,swap in {
                        'k1_only':uni.Parents(gp.k1,p0.k2_w,p0.k2_rms),
                        'k2_only':uni.Parents(p0.k1,gp.k2_w,gp.k2_rms)}.items():
                    pv=inspect(model.adapt(s[g],swap)[0])
                    g_diff[name]=diff(pv[1],e)
                    g_lp[name]=diff(pv[0],lp)
                blocked,_=model.adapt(s[g])
                zero=uni.Parents(dict(p0.k1,w_inline=torch.zeros_like(p0.k1['w_inline'])),
                                 torch.zeros_like(p0.k2_w),p0.k2_rms)
                zz,_=model.adapt(s[g],zero)
                # K1 3/5 zero-parent equivalence has roundoff in native arithmetic.
                zl,ze,*_=inspect(zz)
                restore=inspect(model.adapt(s[g],p0)[0])
                saved=io.BytesIO()
                torch.save((b.parent.k1,b.k2_state,b.k2_operator,b.k2_var,b.log_weights,
                            b.log_weights2,b.parent.k2_w,b.parent.k2_rms),saved)
                saved.seek(0)
                pk,ws,co,va,pw,pw2,bw,br = torch.load(saved,weights_only=True)
                # Parent pointer and support are absent from the inference signature.
                isolated=uni.make(uni.R4).eval()
                isolated.load_state_dict(model.state_dict())
                fresh=uni.Bundle(uni.Parents(pk,bw,br),ws,co,va,pw,pw2,b.kinds,True)
                fp=isolated.query(expanded(fresh),trace,-trace[...,1])
                original=inspect(b)
                p0.k1['w_inline'].zero_()
                p0.k2_w.zero_()
                erased=inspect(b)
                zrow.update(gauge_effect=g_diff,gauge_logp=g_lp,zero_effect=diff(ze,inspect(blocked)[1]),
                            zero_logp=diff(zl,inspect(blocked)[0]),restore=diff(restore[1],e),
                            isolated=max(diff(fp[1],e),diff(fp[0],lp)), erased_parent=diff(erased[1],original[1]),
                            same_latent_models=(zz.kinds==blocked.kinds),
                            promoted_parent_nonzero=int((gp.k2_w!=0).any(-1).sum()))
                assert max(*g_diff.values(),*g_lp.values(),zrow['zero_effect'],zrow['zero_logp'])<1e-12,(label,zrow)
                assert zrow['restore']==zrow['isolated']==zrow['erased_parent']==0
                truncated=s[g][:,:4]
                # Gauge of the still non-mutated saved equivalent parent under
                # positive power-of-two scaling, with partial support.
                gp2=uni.Parents(dict(gp.k1,w_inline=gp.k1['w_inline']*4,
                                     s_rms=gp.k1['s_rms']*4),gp.k2_w*4,gp.k2_rms*4)
                o0=inspect(model.adapt(truncated,gp)[0])
                o1=inspect(model.adapt(truncated,gp2)[0])
                zrow['short_support_gauge']=max(diff(o0[0],o1[0]),diff(o0[1],o1[1]))
                assert zrow['short_support_gauge']<1e-12
            out.append(zrow)
            p0=b.parent
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage-b',type=Path,required=True)
    p.add_argument('--observed-w2',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    a=p.parse_args()
    assert sha(a.stage_b)==STAGE_B_SHA
    src=a.stage_b.with_name('verified_stage_b')
    with zipfile.ZipFile(a.stage_b) as z:
        z.extractall(src)
    sys.path.insert(0,str(src))
    import unified as uni
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    s,q=fixture(0)
    torch.manual_seed(71)
    result=dict(status='CPU_REFERENCE_ONLY',device='cpu',torch=str(torch.__version__),
                inputs={'stage_b':sha(a.stage_b),'old_w2':OLD_W2_SHA})
    try:
        result['K1Only']=parity(uni,s,q)
        result['enumeration']=enumeration(uni)
        torch.manual_seed(18)
        m=uni.make(uni.R4)
        opt=uni.optimizer(m)
        result['parameter_count']=sum(p.numel() for p in m.parameters())
        assert result['parameter_count']<=3600
        source=ast.parse(Path(uni.__file__).read_text(encoding='utf-8'))
        imports=[n.module for n in ast.walk(source) if isinstance(n,ast.ImportFrom)]
        assert not any('world' in (n or '') or 'evaluation' in (n or '') for n in imports)
        result['model_imports_from']=imports
        result['training_loss']=[float(backward(m,opt,*fixture(i),uni.R4)[0]) for i in range(3)]
        result['factual_transitions']=3*3*2*(8+8)
        result['validation_only_transitions'] = dict(
            K1Only_parity_two_arms=2*3*2*(8+8),
            clone_resume_two_arms=2*3*2*(8+8),
        )
        torch.save(dict(theta=m.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state()),a.checkpoint)
        result['checkpoint_sha256']=sha(a.checkpoint)
        c=torch.load(a.checkpoint,weights_only=True)
        clone=uni.make(uni.R4)
        clone.load_state_dict(c['theta'])
        clone_opt=uni.optimizer(clone)
        clone_opt.load_state_dict(c['opt'])
        model=uni.make(uni.R4)
        model.load_state_dict(c['theta'])
        model_opt=uni.optimizer(model)
        model_opt.load_state_dict(torch.load(a.checkpoint,weights_only=True)['opt'])
        torch.set_rng_state(c['rng'])
        continuation=backward(model,model_opt,*fixture(3),uni.R4)[0]
        continued_rng=torch.get_rng_state()
        torch.set_rng_state(c['rng'])
        resumed=backward(clone,clone_opt,*fixture(3),uni.R4)[0]
        result['clone_resume_exact']=tree(model.state_dict(),clone.state_dict()) and tree(
            model_opt.state_dict(),clone_opt.state_dict()) and tree(continuation,resumed) and tree(
            torch.get_rng_state(),continued_rng)
        assert result['clone_resume_exact']
        result['synthetic_trained']=gates(uni,m,s,q,'synthetic')
        # Reuse the checkpointed K2 from the synthetic fixture and the actual
        # archived, trained Rev31 K1. This hybrid is mechanism-only.
        d=load_old(a.observed_w2,m)
        result['archived_K1_plus_synthetic_K2']=gates(uni,m,d['S'][:,:2],d['Q'][:,:2,:2],'old_w2')
        result['archived_evaluator_grid']=evaluator_grid(d)
        with torch.no_grad():
            standalone=uni.make(uni.R4+"_K2Only").eval()
            b,_=standalone.adapt(s[0])
            logp,e,_,_=standalone.query(b,q[0],-q[0][...,1])
            b_nosmooth,_=standalone.adapt(s[0],no_smooth=True)
            e_nosmooth=standalone.query(b_nosmooth,q[0],-q[0][...,1])[1]
            result['K2Only']=dict(finite=bool(logp.isfinite().all() and e.isfinite().all()),
                                  no_smooth_effect_difference=diff(e,e_nosmooth))
            assert result['K2Only']['finite']
    except Exception as error:
        result['status']='FAILED'
        result['error']=repr(error)
        raise
    finally:
        a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('CPU reference gates passed; scientific DEV and official smoke not run.')


if __name__=='__main__':
    main()
