
"""Bounded proposal generation using separately started subscription sessions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic

from wdg01a.common import encode

FACTS=[
 "E1 01c6 immediate splitting fit separable goals yet produced 2/2 false null approvals.",
 "E2 01c7 prospective approval had 18/18 first positive approvals and 1/20 false, compared with 16/20 immediate.",
 "E3 The remaining 01c7 false approval occurred under time-correlated outcomes, despite disjoint candidate and validation rows.",
 "E4 All four aliased 01c7 panels approved but mixed-context regret was 0.55.",
 "E5 Sensor or action recoding recovered some matched goals; a true-law change that resembled an action recoding increased regret 0.407 to 0.713.",
 "E6 Inquiry-016 team log loss improved 0.069516 on failed-subrelation rescue against discard but one causal ablation missed its gate."
]
TASKS={
 "dependence":("Two rival explanations for a repeated positive validation signal: H1 transient dependence absorbed by the candidate, H2 a real persistent change. Choose a new trial. Choices: adjacent (continue within the sequence), reset (start independent episodes in same setting), redraw (same samples in another order), drift (revisit after a short delay without resetting). Predict whether the average action advantage is positive (at least 0.20) or near_zero under each."),
 "scope":("Same observed calibration outcomes admit H1 globally recoded action meaning or H2 locally changed law. Choices: current (revisit the changed context), earlier (revisit the earlier context; no new pose), probe (intervene on a physical cue in a previously visited boundary context and replay an old action), shuffled (reorder calibration rows). Predict whether the old-action baseline payoff is positive (at least 0.20) or near_zero under each.")
}
VIEWS=("raw","indexed","summary")
SCHEMA={"type":"object","properties":{
    "intervention":{"type":"string"},
    "h1":{"type":"string","enum":["positive","near_zero"]},
    "h2":{"type":"string","enum":["positive","near_zero"]},
    "rationale":{"type":"string"}},
    "required":["intervention","h1","h2","rationale"],"additionalProperties":False}


def packet(k,view):
    if view=="raw":
        docs="\n".join(FACTS)
    elif view=="indexed":
        docs="\n".join(["[Approval and dependence]",*FACTS[:3],"[Scope versus use]",*FACTS[3:5],
                        "[Related independent team]",FACTS[5]])
    else:
        docs=" ".join(FACTS)
    return ("You are a blind independent investigator. Work only with this prompt. No tools, files, websites, "
            "history or external researcher contact. Choose one of the four interventions exactly by its short id."
            " Respond with the intervention, one prediction per hypothesis, and a rationale of at most 80 words."
            " These are the available prior observations:\n"+docs+"\nNew separate task:\n"+TASKS[k])


def collect(directory,task,view):
    dst=Path(directory)
    dst.mkdir(parents=True,exist_ok=False)
    prompt=packet(task,view)
    start=monotonic()
    with TemporaryDirectory(prefix="wdg8-independent-") as t:
        root=Path(t)
        path=root/"reply_schema.json"
        path.write_bytes(encode(SCHEMA))
        args=["codex","--ask-for-approval","never","exec","--ephemeral","--ignore-user-config","--skip-git-repo-check",
              "--sandbox","read-only","--disable","shell_tool","--disable","unified_exec","--disable","hooks",
              "--color","never","--json","-m","gpt-6.2-sol","-c",'model_reasoning_effort="low"',
              "--output-schema",str(path),"-"]
        try:
            p=subprocess.run(args,input=prompt.encode("utf8"),capture_output=True,cwd=root,timeout=75)
            raw=p.stdout
            stderr=p.stderr
            rc=p.returncode
        except subprocess.TimeoutExpired as e:
            raw=e.stdout or b""
            stderr=e.stderr or b""
            rc=None
    items=[]
    for r in raw.splitlines():
        try:
            items.append(json.loads(r))
        except ValueError:
            continue
    within=[x.get("item",{}) for x in items if x.get("type","").startswith("item.")]
    usage=next((x.get("usage") for x in reversed(items) if x.get("type")=="turn.completed"),None)
    invoked=any(x.get("type") in ("command_execution","mcp_tool_call","web_search","file_change",
                                    "collab_tool_call","subagent") for x in within)
    message=next((x["text"] for x in reversed(within) if x.get("type")=="agent_message"),None)
    result=None
    try:
        result=json.loads(message) if message else None
    except ValueError:
        pass
    acceptable=bool(rc==0 and result and usage and not invoked and usage.get("output_tokens",1201)<=1200
                    and len(result["rationale"].split())<=80)
    status={"task":task,"view":view,"status":"SEALED_OUTPUT" if acceptable else "TECHNICAL_OR_OUT_OF_CONTRACT",
            "exit":rc,"usage":usage,"tool_event":invoked,"wall":monotonic()-start,"proposal":result,
            "observed_event_types":[x.get("type") for x in items],
            "error_messages":[str(x.get("message",x.get("error","")))[:300] for x in items if x.get("type") in ("error","turn.failed")],"stderr_sha256":sha256(stderr).hexdigest(),
            "stderr_diagnostic":stderr.decode("utf8","replace")[:500] if not acceptable else "",
            "event_stream_sha256":sha256(raw).hexdigest(),"facts_sha256":sha256(encode(FACTS)).hexdigest(),
            "prompt_sha256":sha256(prompt.encode()).hexdigest()}
    with (dst/"receipt.json").open("xb") as f:
        f.write(encode(status)+b"\n")
    with (dst/"prompt.txt").open("xb") as f:
        f.write(prompt.encode())
    # Analysis only needs the final proposal, hash and usage, no internal message trace.
    print(task,view,status["status"],rc,usage,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("task",choices=TASKS)
    parser.add_argument("view",choices=VIEWS)
    args=parser.parse_args()
    collect(args.out,args.task,args.view)
