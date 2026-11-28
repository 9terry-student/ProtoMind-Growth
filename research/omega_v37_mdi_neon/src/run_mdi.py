"""CPU prequential experiment and paired evaluator interventions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
import platform
import subprocess
from time import process_time_ns
from datetime import datetime, timedelta, timezone

from common_mdi import CONTRACT, DEV, REPO, STUDY, np, roots, sha, write_json
from core_mdi import Comparator
from core_mdi import (HORIZON, Mechanism, PACKET, Response, WindowDirect, action_variance,
                      choose_patch, coefficients, features, frozen, gaussian_crps,
                      gaussian_loss, pred, ridge)
from world_aci import dictionary, world as aci_world
from world_mdi import CELLS, PANEL, World, as_aci
from run_context import operational, reinvest, stream
from common_aci import SPEC as ACI_SPEC
from adequacy_followup import episode
from run_inquiry import World as InquiryWorld, life as inquiry_life, basis as inquiry_basis, ACTIONS


def mean_sq(p, y):
    return float(np.mean((p-y)**2))


def memory_calibration(x, y, actions, bank, scales, means, change, end, streams):
    """All candidate scale updates and scores are predicted before observing the packet."""
    names = ("frozen", "adapted", "shared", "joint")
    losses = np.zeros((len(names), len(bank)))
    errors, action_rows, joint_errors, shared_errors = [], [], [], []
    live = np.array(bank)
    p = pred(x, np.column_stack(bank))
    records = []
    forecasts = []
    for t in range(change, end, PACKET):
        sl = slice(t,t+PACKET)
        a = actions[sl]
        y_new = y[sl]
        errors_past = np.concatenate(errors) if errors else np.empty((0,len(bank)))
        actions_past = np.concatenate(action_rows) if action_rows else np.empty(0,dtype=int)
        adapted = np.array([action_variance(errors_past[:,j], actions_past, scales[j]) for j in range(len(bank))])
        pooled_ref = np.mean(scales, axis=0)
        pooled = action_variance(np.concatenate(shared_errors) if shared_errors else np.array([]), actions_past, pooled_ref)
        joint = np.array([action_variance(np.concatenate(joint_errors)[:,j] if joint_errors else np.array([]),
                                         actions_past, scales[j]) for j in range(len(bank))])
        joint_p = pred(x[sl], live.T)
        variants = ((p[sl], scales[:,a].T), (p[sl],adapted[:,a].T),
                    (p[sl],np.broadcast_to(pooled[a,None],p[sl].shape)), (joint_p,joint[:,a].T))
        for i,(mu,var) in enumerate(variants):
            chosen = int(np.argmin(losses[i]))
            q, v = mu[:,chosen], var[:,chosen]
            crps = gaussian_crps(y_new,q,v)
            nll = gaussian_loss(y_new,q,v)
            cover = abs(y_new-q) <= 1.6448536269514722*np.sqrt(v)
            records.append((t,names[i],chosen,float(crps.mean()),float(nll.mean()),float(cover.mean()),
                            float(np.sqrt(v).mean()),mean_sq(q,means[sl])))
            forecasts.append(np.column_stack((q,v)))
            losses[i] = .85*losses[i]+.15*gaussian_loss(y_new[:,None],mu,var).mean(axis=0)
        errors.append((y_new[:,None]-p[sl])**2)
        joint_errors.append((y_new[:,None]-joint_p)**2)
        shared_errors.append((y_new-streams[sl])**2)
        action_rows.append(a)
        live = np.array([coefficients(x[change:t+PACKET],y[change:t+PACKET],b,4.) for b in bank])
    return records, np.asarray(forecasts)


def paired_revision(x, y, actions, parent, panel_x, truths, at, rng, window_beta, alternative_parent, base_truth):
    """Use the 24-row birth set once and independently score candidates thereafter."""
    age = DEV["fit_revision"]
    start = at + age
    stop = min(len(y), start+DEV["selection"]["eval_window"])
    train = slice(at,start)
    training = x[train], y[train]
    selective, sel = choose_patch(*training, parent, actions[train])
    random, rnd = choose_patch(*training,parent,actions[train],rng,"random")
    permute, prm = choose_patch(*training,parent,actions[train],rng,"scramble")
    matched, matched_action = choose_patch(*training, alternative_parent, actions[train])
    variants = {
        "parent": parent, "ridge24": coefficients(*training,penalty=.25),
        "anchorAll": coefficients(*training,parent,2.), "selective": selective,
        "random": random, "removeStructure": permute, "alternativeParent": matched,
        "windowFrozen": window_beta[start//PACKET], "liveNew": coefficients(*training,penalty=.25),
        "late24": coefficients(x[at+8:start+8],y[at+8:start+8],penalty=.25),
    }
    panel_truth = truths[start]
    changed = abs(panel_truth-base_truth)>1e-8
    unseen = ~np.isin(PANEL[:,0], actions[train])
    panel_pred, actual_pred, names, times = [], [], [], []
    first = start+8  # All arms get identical evaluation rows including the time-placebo arm.
    for t in range(first,stop,PACKET):
        live = coefficients(x[at:t],y[at:t],penalty=.25)
        variants["liveNew"] = live
        variants["windowLive"] = window_beta[t//PACKET]
        names = list(variants)
        b = np.column_stack(list(variants.values()))
        panel_pred.append(pred(panel_x,b))
        actual_pred.append(pred(x[t:t+PACKET],b))
        times.append(t)
    # Hold out an action from the entire revision training set even if it appeared in acquisition.
    held = actions[train] != 4
    held_patch, _ = choose_patch(training[0][held], training[1][held], parent, actions[train][held])
    base_exact = bool(np.array_equal(pred(panel_x, frozen(parent)), pred(panel_x, parent)))
    metrics = {}
    for i,key in enumerate(names):
        vals = np.asarray(panel_pred)[:,:,i]
        pp = np.concatenate(actual_pred,axis=0)[:,i]
        yy = y[first:first+len(pp)]
        by_time = truths[times]
        metrics[key] = {"changed": mean_sq(vals[:,changed],by_time[:,changed]) if changed.any() else None,
                        "panel": mean_sq(vals,by_time),"old": mean_sq(vals,base_truth),
                        "unchanged": mean_sq(vals[:,~changed],by_time[:,~changed]) if (~changed).any() else None,
                        "unseen": mean_sq(vals[:,unseen],by_time[:,unseen]) if unseen.any() else None,
                        "actual":mean_sq(pp,yy)}
    return {"at":at,"train_end":start,"evaluation_start":first,"end":stop,
            "changed_cells":changed.tolist(),"unseen_action_cells":unseen.tolist(),
            "held_action_4_mse":mean_sq(pred(panel_x,held_patch)[16:],panel_truth[16:]),
            "held_action_4_parent_mse":mean_sq(pred(panel_x,parent)[16:],panel_truth[16:]),
            "selected":sel,"random":rnd,"scramble":prm,"alternative_parent_action":matched_action,
            "witness_exact":base_exact,"metrics":metrics,"order":names,
            "times":times}, np.array(panel_pred), np.concatenate(actual_pred,axis=0)


def job(root, family, folder):
    env = World(family,root)
    validation = env.check()
    rows,y = map(np.asarray,env.transcript())
    x = features(rows)
    a = rows[:,0].astype(int)
    raw = as_aci(rows,y)
    legacy = dictionary(raw)
    panel_x = features(PANEL)
    # Use the same fixed neutral panel interface for the three legacy comparators.
    panel_legacy = dictionary(as_aci(PANEL,np.zeros(len(PANEL))))
    truths = np.stack([env.expected(t,PANEL) for t in range(env.n)])
    mu = np.array([truths[t,4*a[t]+2*int(rows[t,1]>0)+int(rows[t,2]>0)] for t in range(env.n)])
    y_panel = np.clip(np.stack([env.law(t,PANEL) for t in range(env.n)]) + env.panel_errors * np.array([env.scale(t) for t in range(env.n)])[:,None],-1,1)
    parent_first = DEV["anchor_start"]
    parent_stop = parent_first + DEV["anchor_train"]
    start_test = DEV["monitor_start"]
    archive = DEV["archive_length"]
    clock = process_time_ns()
    spans = (slice(0,archive),slice(archive,2*archive),slice(parent_first,parent_stop))
    bank = tuple(frozen(ridge(x[s],y[s])) for s in spans)
    scales = np.array([action_variance((y[s]-pred(x[s],b))**2,a[s],np.full(5,.01)) for s,b in zip(spans,bank)])
    mom = Mechanism(rows[parent_stop:start_test],y[parent_stop:start_test])
    parent = bank[-1]
    cpu_ns = {"acquisition": process_time_ns()-clock}
    comparison = {name: Comparator(name) for name in ("Direct","SoftMemory","AwareHard")}
    matched = WindowDirect(x.shape[1])
    detector, response, selections, scores, decisions, alarmlog = [], None, [], [], [], []
    order = ["Direct","SoftMemory","AwareHard","window","mdi","noRevision","noMemory",
             "hold","varianceOnly","memory","fresh","anchor","trial","oracle"]
    p_actual,p_panel,legacy_nll,window_beta,variance_log,cpu_curve,memory_trace = [],[],[],[],[],[],[]
    dual_errors = []
    for t in range(0,env.n,PACKET):
        s = slice(t,t+PACKET)
        xx, yy, aa = x[s],y[s],a[s]
        pa, ph, nll = [], [], []
        for item in comparison.values():
            p,h,l = item.step(legacy[s],yy,aa,panel_legacy)
            pa.append(p)
            ph.append(h)
            nll.append(l)
        legacy_nll.append(nll)
        clock = process_time_ns()
        beta = matched.beta()
        direct_p, direct_h = matched.predict(xx), matched.predict(panel_x)
        preupdate_slots = matched.slots.copy()
        preupdate_scores = matched.scores.copy()
        preupdate_scale = matched.scale
        matched.observe(xx,yy,x[:t+PACKET],y[:t+PACKET])
        cpu_ns["window"] = cpu_ns.get("window",0)+process_time_ns()-clock
        window_beta.append(beta)
        pa.append(direct_p)
        ph.append(direct_h)
        choice = "direct"
        values = {}
        if t >= start_test:
            clock = process_time_ns()
            c = mom.measure(rows[t-HORIZON:t],y[t-HORIZON:t])
            bits = c.decision()
            detector.append([t,c.mean,c.variance,c.input,c.missing,c.comparable])
            decisions.append([t,bits])
            new_evidence = any(bits.get(k) is True for k in ("M","V","X")) or bits["unsupported"]
            cpu_ns["detection"] = cpu_ns.get("detection",0)+process_time_ns()-clock
            if response is None and new_evidence:
                clock = process_time_ns()
                response = Response(parent,bank,x[:t],y[:t],a[:t])
                cpu_ns["revision_birth"] = process_time_ns()-clock
                alarmlog.append({"at":t,"decision":bits,"revision_action":response.action,
                                 "trial":response.trial.tolist(),"witness":parent.tolist(),
                                 "window_slots":preupdate_slots.tolist(),"window_beta_preupdate":beta.tolist(),
                                 "window_scores":preupdate_scores.tolist(),"window_scale":preupdate_scale,
                                 "shared_prefix_rows":t,"initial_memory_index":response.memory})
        if response is None:
            pa.extend([direct_p]*10)
            ph.extend([direct_h]*10)
            variance_log.append(np.full((2,PACKET),0.))
            memory_trace.append(-1)
        else:
            clock = process_time_ns()
            model, actual, choice, no_revision, no_memory, values = response.forecasts(
                x[:t],y[:t],xx,beta,bits)
            # Treat the competing direct forecaster as the actual mixture, including clipping.
            actual["direct"] = direct_p
            recent = np.concatenate(dual_errors[-3:]) if dual_errors else np.array([])
            v = action_variance(recent,a[t-len(recent):t],scales[-1])
            variance_log.append(np.array([scales[-1,aa],v[aa]]))
            dual_errors.append((yy-actual["hold"])**2)
            operational_options = [choice,no_revision,no_memory,"hold","hold","memory","fresh","anchor","trial"]
            cpu_ns["response"] = cpu_ns.get("response",0)+process_time_ns()-clock
            memory_trace.append(response.memory)
            clock = process_time_ns()
            response.observe(xx,yy,actual)
            cpu_ns["candidate_scoring"] = cpu_ns.get("candidate_scoring",0)+process_time_ns()-clock
            # Oracle chooses among already-available responses. It gets no true coefficients or future Y.
            if t < env.change or family in ("noSupport","actionAlias"):
                oracle = "direct"
            elif family == "return":
                oracle = "memory"
            elif family in ("partial","partialReturn","relapse","gradual") or env.m:
                oracle = "anchor"
            elif family in ("dense","misspecified"):
                oracle = "direct"
            else:
                oracle = "hold"
            operational_options.append(oracle)
            pa.extend([actual[k] for k in operational_options])
            ph.extend([direct_h if k=="direct" else pred(panel_x,model[k]) for k in operational_options])
        p_actual.extend(np.stack(pa,axis=1).tolist())
        p_panel.append(np.stack(ph,axis=1))
        selections.append(choice)
        scores.append(values)
        cpu_curve.append([t,*[c.cpu_ns for c in comparison.values()],cpu_ns["window"],
                          sum(cpu_ns.get(k,0) for k in ("acquisition","detection","revision_birth","response","candidate_scoring","window"))])
    p_actual,p_panel = np.asarray(p_actual),np.asarray(p_panel)
    window_beta = np.array(window_beta)
    # Timestamped prequential distributions at this evaluator checkpoint. This clock is never passed to MDI.
    start,stop = env.change,env.change+DEV["alarm_horizon"]
    clock = process_time_ns()
    calibration,cal_forecasts = memory_calibration(x,y,a,np.array(bank),scales,mu,start,stop,p_actual[:,3])
    cpu_ns["controlled_calibration"] = process_time_ns()-clock
    rng = np.random.default_rng(env.placebo_seed)
    clock = process_time_ns()
    rev,rev_panel,rev_pred = paired_revision(x,y,a,bank[0] if family=="partialReturn" else parent,
                                           panel_x,truths,start,rng,window_beta,
                                           parent if family=="partialReturn" else bank[1],
                                           truths[95 if family=="partialReturn" else start-1])
    cpu_ns["controlled_revision"] = process_time_ns()-clock
    if response is not None:
        assert np.array_equal(parent, bank[-1]) and not parent.flags.writeable
        assert np.array_equal(pred(panel_x,parent), pred(panel_x,np.array(alarmlog[0]["witness"])))
    # All panels and statistics below are evaluator-only.
    j = order.index("mdi")
    a_loss = (p_actual-y[:,None])**2
    h_loss = (p_panel-truths[::PACKET,:,None])**2
    recent = slice(start,stop)
    held = slice(start//PACKET,stop//PACKET)
    conditional = None
    if response is not None:
        i = response.at
        q = slice(i,min(i+96,env.n))
        conditional = {name:float(a_loss[q,k].sum()) for k,name in enumerate(order)}
    results = {
        "family":family,"root":root,"check":validation,"parameters_evaluator_only":{"changed_action":env.selected,"change":start},
        "alarm":alarmlog,"bits":decisions,"aware_splits":comparison["AwareHard"].core.events,
        "soft_splits":comparison["SoftMemory"].core.events,"events":response.event if response else [],
        "selections":selections,"prequential_selection_scores":scores,
        "cpu_ns":{**cpu_ns,**{key: arm.cpu_ns for key,arm in comparison.items()}},
        "model_bank_bytes":sum(p.nbytes for p in bank)+scales.nbytes,
        "observations":{"total":len(y),"archive":2*archive,"anchor_fit":DEV["anchor_train"],
                        "post_change":len(y)-start,"question":0,"validation_added":0,
                        "candidate_training_after_alarm":0 if response is None else env.n-response.at,
                        "trial_validation":0 if response is None or response.action is None else min(env.n-response.at,24)},
        "wrong_memory_packets":int(sum(selections[i]=="memory" and mean_sq(p_panel[i,:,j],truths[i*8]) >
                                      mean_sq(p_panel[i,:,3],truths[i*8])+.005 for i in range(start//8,stop//8))),
        "first96_actual":dict(zip(order,a_loss[recent].mean(axis=0).tolist())),
        "first96_panel":dict(zip(order,h_loss[held].mean(axis=(0,1)).tolist())),
        "life_evaluation_actual":dict(zip(order,a_loss[start_test:].mean(axis=0).tolist())),
        "life_evaluation_panel":dict(zip(order,h_loss[start_test//PACKET:].mean(axis=(0,1)).tolist())),
        "response_only_cum96":conditional,"calibration":calibration,"revision":rev,
    }
    name = f"{family}__{root}"
    path = folder/f"{name}.npz"
    np.savez_compressed(path, rows=rows, outcomes=y, panel=PANEL, panel_truth=truths,panel_outcomes=y_panel,
                        actual_mean=mu, actual_prediction=p_actual, panel_prediction=p_panel,
                        variance_only=np.asarray(variance_log), legacy_nll=np.asarray(legacy_nll),order=order,
                        window_beta=window_beta, bank=np.array(bank), bank_scales=scales,
                        detector=np.array(detector), cpu_curve=np.array(cpu_curve), memory_index=np.array(memory_trace),
                        calibration_predictions=cal_forecasts, revision_panel=rev_panel, revision_actual=rev_pred)
    results["checkpoint_sha256"] = sha(path)
    write_json(folder/f"{name}.json", results)
    return family,root


def inherited_checks(stage, folder):
    if stage != "replication":
        return
    picked = list(roots(stage))[:DEV["aci_regression_roots"]]
    for family in ACI_SPEC["context"]["replication_families"]:
        for root in picked:
            world = aci_world(family,root)
            raw,y,a = stream(world)
            x = dictionary(raw)
            p_raw = [world.panel(t) for t in range(0,len(y),8)]
            panels = [(dictionary(q),z) for q,z in p_raw]
            data = {"raw":raw,"y":y,"action":a,"labels":world.labels,"changes":world.changes}
            summaries = {}
            for arm in ("Direct","SoftMemory","AwareHard","Reinvest"):
                common = (raw,x,y,a,world,panels)
                result,arrays = (reinvest(raw,y,p_raw,data["SoftMemory/cpu"]) if arm=="Reinvest"
                                 else operational(arm,*common))
                data.update({f"{arm}/{k}":v for k,v in arrays.items()})
                summaries[arm] = {"panel":float(arrays["held"].mean()),"cpu":float(arrays["cpu"][-1]),
                                  "events":result["events"]}
            obs = np.column_stack((a,raw[:,:2]))
            m = Mechanism(obs[80:192],y[80:192])
            summaries["binned_moment_diagnostic"] = [[t,m.measure(obs[t-96:t],y[t-96:t]).decision()]
                                                      for t in range(192,len(y),8)]
            path = folder/f"aci_{family}__{root}.npz"
            np.savez_compressed(path,**data)
            write_json(folder/f"aci_{family}__{root}.json",{"hash":sha(path),"family":family,"root":root,
                                                           "arms":summaries,"changes":world.changes.tolist()})
    for family in ("sustained","stationary","noInfo","bothWrong"):
        for root in roots(stage):
            tick = process_time_ns()
            row = episode(family,root)
            row["cpu_ns"] = process_time_ns()-tick
            write_json(folder/f"adequacy_{family}__{root}.json",row)
    for family in ("sustained","fast","noisy","bothWrong","recurrence"):
        for root in picked:
            inquiry_revision(family,root,folder)


def inquiry_revision(family, root, folder):
    world = InquiryWorld(family,root)
    result, rows = inquiry_life(world,"NoRevision")
    withdrawal = next((e for e in result["events"] if e["event"]=="withdraw"),None)
    record = {"family":family,"root":root,"withdrawal":withdrawal,"changes":world.changes,
              "cpu_ns_no_revision":int(result["cpu"]*1e9),"counterfactual":None}
    data = {"transcript":rows}
    if withdrawal is not None:
        at = withdrawal["at"]+1
        release = ((at+24+7)//8)*8
        end = min(world.n,release+64)
        xx = inquiry_basis(rows[:,1], ACTIONS[rows[:,2].astype(int)])
        yy = rows[:,3]
        old = np.asarray(withdrawal["saved"])
        panel = inquiry_basis(world.panel_sensor,world.panel)
        if release < end:
            frozen_beta = ridge(xx[at:release],yy[at:release],.25)
            anchor_beta = coefficients(xx[at:release],yy[at:release],old,2.)
            estimates = {"hold":[], "ridge24":[], "anchor":[], "live":[], "Direct":[], "fullAfterChange":[]}
            for t in range(release,end,8):
                estimates["hold"].append(old)
                estimates["ridge24"].append(frozen_beta)
                estimates["anchor"].append(anchor_beta)
                estimates["live"].append(ridge(xx[at:t],yy[at:t],.25))
                estimates["Direct"].append(ridge(xx[t-24:t],yy[t-24:t],.25))
                begin = max((c for c in world.changes if c<=t),default=0)
                estimates["fullAfterChange"].append(ridge(xx[begin:t],yy[begin:t],.25))
            times = list(range(release,end,8))
            true = np.array([world.law(t,world.panel_sensor,world.panel) for t in times])
            old_true = world.law(max((c for c in world.changes if c<at),default=0),world.panel_sensor,world.panel)
            stats = {}
            for method,coeff in estimates.items():
                vals = pred(panel,np.array(coeff).T).T
                stats[method] = {"new":mean_sq(vals,true),"old_witness":mean_sq(vals,old_true)}
                data[method] = np.array(coeff)
            data["panels"] = true
            record["counterfactual"] = {"at":at,"release":release,"end":end,"fit_rows":release-at,
                                        "crossed_change":any(at<=c<end for c in world.changes),
                                        "panel":stats,"witness_exact":bool(np.array_equal(old,np.asarray(withdrawal["saved"])))}
    path = folder/f"v36_revision_{family}__{root}.npz"
    np.savez_compressed(path,**data)
    write_json(folder/f"v36_revision_{family}__{root}.json",{**record,"hash":sha(path)})


def factorial_check(root):
    ref = World("000",root)
    r,y = map(np.asarray,ref.transcript())
    for family in CELLS:
        w = World(family,root)
        rows,out = map(np.asarray,w.transcript())
        assert np.array_equal(rows[:,0],r[:,0])
        assert np.array_equal(rows[:w.change],r[:w.change])
        assert np.array_equal(out[:w.change],y[:w.change])
        assert np.array_equal(w.errors,ref.errors)
        assert np.array_equal(w.base,ref.base)
        w.check()
    for family, bit in (("noSupport","X"),("actionAlias","A")):
        w = World(family,root)
        rows,out = map(np.asarray,w.transcript())
        identical = np.allclose(out[w.change:], [w.law(w.change-1,z[None,:])[0] +
                    w.scale(w.change-1)*w.errors[t,int(z[0])] for t,z in enumerate(rows[w.change:], w.change)])
        assert identical, bit


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("stage",choices=["calibration","exploration","replication"])
    cli.add_argument("run")
    cli.add_argument("--workers",type=int,default=2,choices=(1,2,3,4))
    args = cli.parse_args()
    if not args.run.isalnum():
        raise ValueError("Run ID must be alphanumeric")
    rr = list(roots(args.stage))
    folder = STUDY/"runs"/args.run
    folder.mkdir(parents=True,exist_ok=False)
    source = [CONTRACT,*sorted((STUDY/"src").glob("*.py"))]
    for version in ("omega_v36_aci_neon","omega_v35_sri_neon","omega_v34_csi_neon","omega_v33_bku_neon"):
        source.extend(sorted((REPO/"research"/version/"src").glob("*.py")))
    write_json(folder/"provenance.json",{"id":args.run,"stage":args.stage,"roots":rr,"device":"CPU",
               "date_kst":datetime.now(timezone(timedelta(hours=9))).isoformat(),"platform":platform.platform(),
               "python":platform.python_version(),"numpy":np.__version__,"processor":platform.processor(),
               "blas_threads":os.environ["OPENBLAS_NUM_THREADS"],
               "git":subprocess.check_output(["git","rev-parse","HEAD"],cwd=REPO,text=True).strip(),
               "source":{p.relative_to(REPO).as_posix():sha(p) for p in source}})
    families = CELLS if args.stage=="calibration" else (*CELLS,*DEV["stress"])
    try:
        for root in rr:
            factorial_check(root)
            for family in families[len(CELLS):]:
                World(family,root).check()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for j,_ in enumerate(pool.map(job,[r for r in rr for _ in families],families*len(rr),[folder]*(len(rr)*len(families))),1):
                if j % len(families) == 0:
                    print(f"{args.run} completed {j}/{len(rr)*len(families)} paired lives",flush=True)
        inherited_checks(args.stage,folder)
        write_json(folder/"completion.json",{"status":"complete","lives":len(rr)*len(families),
                                             "files":len(list(folder.iterdir()))+1})
    except BaseException as exc:
        write_json(folder/"failure.json",{"status":"invalid","error":repr(exc)})
        raise


if __name__=="__main__":
    main()
