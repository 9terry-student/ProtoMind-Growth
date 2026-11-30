"""R8-E4 K2 meta-training (registered gradient path; one job). Official unified.Unified(has_k1=False) (= K2Only
arm), official optimizer() (AdamW, K2 lr 0.03, wd 1e-4), official window() loss (3 windows g = 0, 1, 2 with
parent passing = EBOF operator inheritance), official W2 stream generator on NEW DEV training roots 960880-960894
(batch 8 laws per step), validation on root 960895. <= 300 steps, early stop after 60 steps without validation
improvement, NONFINITE stop. The trained state is saved to runs_r008/E4M/k2_meta_state.pt for R8-E4b."""
import os, time
import numpy as np


def jobs():
    return [dict(id="E4M_k2_meta", cost=20)]


def p1_jobs():
    return []


def run(job, max_steps=300, patience=60, B=8):
    from exp_e4 import _astra
    from kcg.common8 import RUNS_ROOT
    torch, U, W = _astra(); torch.set_num_threads(1); torch.manual_seed(960880)
    m = U.Unified(has_k1=False); opt = U.optimizer(m); t0 = time.process_time()
    Sv, Qv = W.train_streams("W2", 960895, 0, 16)
    sv = [torch.tensor(x) for x in Sv]; qv = [torch.tensor(x) for x in Qv]
    roots = list(range(960880, 960895)); best, best_state, since, log = np.inf, None, 0, []
    for step in range(max_steps):
        r = roots[step % len(roots)]; S, Q = W.train_streams("W2", r, step // len(roots), B)
        m.train(); opt.zero_grad(set_to_none=True)
        loss, _ = m.window([torch.tensor(x) for x in S], [torch.tensor(x) for x in Q])
        if not torch.isfinite(loss):
            log.append(dict(step=step, ev="NONFINITE")); break
        loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if step % 10 == 0 or step == max_steps - 1:
            m.eval()
            with torch.no_grad():
                vl = float(m.window(sv, qv)[0])
            log.append(dict(step=step, train=float(loss), val=vl, cpu=time.process_time() - t0))
            if vl < best - 1e-4:
                best, since = vl, 0; best_state = {k: v.clone() for k, v in m.state_dict().items()}
            else:
                since += 10
            if since >= patience:
                log.append(dict(step=step, ev="EARLY_STOP")); break
    os.makedirs(os.path.join(RUNS_ROOT, "E4M"), exist_ok=True)
    torch.save(best_state, os.path.join(RUNS_ROOT, "E4M", "k2_meta_state.pt"))
    init = U.Unified(has_k1=False).eval()
    with torch.no_grad():
        v0 = float(init.window(sv, qv)[0])
    return dict(log=log, best_val=best, init_val=v0, steps=len([x for x in log if "train" in x]),
                state={k: v.tolist() for k, v in best_state.items()}, cpu=time.process_time() - t0)
