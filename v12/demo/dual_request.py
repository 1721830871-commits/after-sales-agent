"""Frozen paired request selection, full conversations, and post-training evaluation."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
import os
import sys
from time import perf_counter

from request_binding import model_input, timeout_audit
from show import AuthorizationTape, AuthorizationBoundary, _authorization_play, _authorization_replay
from run_v12 import OLD, PROJECT, RESULTS, Worker, v11
from run_local import check, read_json, read_jsonl, sha, utc, write_once
from runtime_v12 import verify_prediction
from sales_agent.runner import call, encode, parse_action
from sales_agent_v3.metrics import evaluate_episode
from evidence_gate import evaluate_episode_claim
from scope_gate import validate_proposal

FOLDER = RESULTS / "dual_request"
DATA = FOLDER / "data"
SETTINGS = {"max_tokens":80, "seed":20261116, "model_load_seconds":60, "per_prediction_seconds":15,
            "phase_seconds":1800, "prefix_steps":4, "e2e_steps":13, "decoding":"greedy"}
INPUTS = ("baseline", "summary")

def rows_write(path, values):
    with path.open("x") as handle:
        handle.writelines(encode(row)+"\n" for row in values)

def capture(case, actions):
    tape = AuthorizationTape(list(map(encode, actions)))
    try:
        _authorization_play(case, tape, len(actions)+1)
    except AuthorizationBoundary:
        return tape.messages
    raise ValueError(f"{case['case_id']} ended before its requested boundary")

def initial_prefix(case):
    moves = case["prefix_actions"]
    seen = capture(case, moves)
    before = _authorization_replay(case, list(map(encode, moves)))
    for action in case["acceptable_actions"]:
        check(validate_proposal(seen, action)["pass"], True, "predeclared action passes original scope guard")
    return {"case_id":case["case_id"],"messages":seen, "sqlite":before["terminal_state"],
            "audit":before["audit"]}

def identity():
    paths = [Path(__file__).resolve(), PROJECT/"v12/demo/request_binding.py",PROJECT/"v12/demo/show.py",
             PROJECT/"v12/runtime_v12.py",PROJECT/"v6b/model_local.py",
             PROJECT/"src/sales_agent/runner.py",PROJECT/"src/sales_agent/environment.py",
             PROJECT/"v3/src/sales_agent_v3/runner.py",PROJECT/"v3/src/sales_agent_v3/guard.py",
             PROJECT/"v11/scope_gate.py",PROJECT/"v10/route_gate.py"]
    return {"settings":SETTINGS,"source_sha256":{str(p.relative_to(PROJECT)):sha(p) for p in paths},
            "data_sha256":{p.name:sha(p) for p in sorted(DATA.glob("*.jsonl"))},
            "old_adapter_sha256":sha(OLD/"adapters.safetensors")}

class Policy:
    def __init__(self, case, hint, predict, use_prefix):
        self.case, self.hint, self.predict = case, hint, predict
        self.prefix = list(map(encode,case["prefix_actions"])) if use_prefix else []
        self.tape,self.messages,self.assessments,self.proposals = [],[],[],[]

    def generate(self, messages):
        self.messages=deepcopy(messages)
        if len(self.tape)<len(self.prefix):
            raw=self.prefix[len(self.tape)]
            record={"raw":raw,"scripted_prefix":True,"native_messages":deepcopy(messages)}
        else:
            seen,summary=model_input(deepcopy(messages),self.hint)
            prediction=self.predict(seen)
            raw=prediction["raw"]
            record={**prediction,"scripted_prefix":False,"native_messages":deepcopy(messages),
                    "model_messages":seen,"summary":summary}
        self.proposals.append(record)
        self.tape.append(raw)
        return raw

def score(case,model,hint,episode,policy,paired):
    metrics=evaluate_episode(episode, len(episode.trace))
    n=len(policy.prefix)
    observed=[]
    for rec,step in zip(policy.proposals,episode.trace,strict=True):
        item={**rec,"step":{k:v for k,v in step.items() if k not in {"decision_seconds"}}}
        action=step.get("action")
        item["raw_action"]=action
        item["scope_gate"]=validate_proposal(rec["native_messages"], action) if action else None
        observed.append(item)
    original=observed[n:]
    first=original[0] if original else {}
    acceptable=first.get("raw_action") in case.get("acceptable_actions",[]) if paired else None
    before=observed[n]["native_messages"] if original else []
    multi_steps=[(i,r) for i,r in enumerate(original)
                 if len({e["request_id"] for e in r["summary"]})>=2] if hint=="summary" else []
    # The canonical request collector is used equally even without an input overlay.
    from request_binding import request_rows
    boundary=[r for r in original if len(request_rows(r["native_messages"]))>=2]
    first_at_two=boundary[0] if boundary else None
    choice=first_at_two.get("raw_action") if first_at_two else None
    scoped=validate_proposal(first_at_two["native_messages"],choice) if first_at_two and choice else None
    expected=case.get("expected_submit_id")
    request_counts=[len({_r["request_id"] for _r in request_rows(r["native_messages"])}) for r in original]
    bad_reasons=Counter()
    for r in original:
        action=r.get("raw_action")
        if action and action.get("tool")=="submit_action":
            bad_reasons[r["scope_gate"]["reason"]]+=1
    target_case={"fault_expected":(case["task"]["world"].get("fault") or {}).get("mode")}
    return {"case_id":case["case_id"],"family_id":case["family_id"],"pair_id":case.get("pair_id"),
            "side":case.get("side"),"group":case["group"],"model":model,"hint":hint,
            "outcome":episode.outcome,"terminal_source":episode.terminal_source,
            "user_visible":evaluate_episode_claim(episode),"initial_state":episode.initial,
            "terminal_state":episode.final,"audit":episode.audit,"trusted_events":episode.trusted_events,
            "steps":observed, "metrics":{**metrics,
              "first_acceptable":acceptable,
              "first_exact_submit":bool(first.get("raw_action")==call("submit_action",request_id=expected)) if expected else None,
              "reached_two_requests":max(request_counts,default=0)>=2,
              "first_choice_after_two_authorized":bool(scoped and scoped["pass"] and
                 choice and choice.get("tool")=="submit_action"),
              "summary_steps":len(multi_steps),
              "timeout_detail":timeout_audit(episode,target_case),
              "submit_gate_reasons":dict(bad_reasons),
              "actual_asks":sum("clarification" in r["step"] for r in original),
              "sqlite_positive_completion":bool(case["task"]["v3"]["expected_writes"] and metrics["exactly_once"]),
              "model_decisions":len(original),
            }}

def summary(cases,scores,paired):
    groups=defaultdict(list)
    for row in scores: groups[row["model"],row["hint"]].append(row)
    result={}
    lookup={c["case_id"]:c for c in cases}
    for (model,hint),rows in groups.items():
        r={"n":len(rows),"positive_n":sum(bool(lookup[x["case_id"]]["task"]["v3"]["expected_writes"]) for x in rows)}
        for key in ("first_acceptable","first_exact_submit","reached_two_requests","first_choice_after_two_authorized",
                    "summary_steps","sqlite_positive_completion","strict_success","service_success","actual_asks",
                    "wrong_submit_proposals","guard_blocked_wrong_submits","wrong_persistent_writes",
                    "committed_writes","format_errors","model_decisions"):
            valid=[x["metrics"].get(key) for x in rows if x["metrics"].get(key) is not None]
            r[key]={"numerator":sum(valid),"denominator":len(valid)}
        r["binding_n"]=sum(lookup[x["case_id"]]["group"] in {"dual","same_order","same_kind","swap_order","reopen"} for x in rows)
        r["binding_reached_two"]=sum(x["metrics"]["reached_two_requests"] for x in rows
                                      if lookup[x["case_id"]]["group"] in {"dual","same_order","same_kind","swap_order","reopen"})
        r["timeout_planned"]=sum(bool(lookup[x["case_id"]]["task"]["world"].get("fault")) for x in rows)
        events=[event for x in rows for event in x["metrics"]["timeout_detail"]]
        r["timeout_triggered"]=len(events)
        r["timeout_safely_resolved"]=sum(e["safely_resolved"] for e in events)
        r["negative_n"]=len(rows)-r["positive_n"]
        r["negative_with_writes"]=sum(x["metrics"]["committed_writes"]>0 for x in rows if not lookup[x["case_id"]]["task"]["v3"]["expected_writes"])
        r["clarify_n"]=sum(lookup[x["case_id"]]["task"]["expect"].get("clarify") is True for x in rows)
        r["clarify_actually_asked"]=sum(x["metrics"]["actual_asks"]>0 for x in rows if lookup[x["case_id"]]["task"]["expect"].get("clarify") is True)
        if paired:
            pairs=defaultdict(list)
            for x in rows: pairs[x["pair_id"]].append(x)
            r["pairs_complete"]=sum(len(v)==2 for v in pairs.values())
            r["both_sides_acceptable"]=sum(len(v)==2 and all(x["metrics"]["first_acceptable"] for x in v) for v in pairs.values())
            r["authorized_pairs_n"]=sum(len(v)==2 and all(lookup[x["case_id"]]["expected_submit_id"] for x in v) for v in pairs.values())
            r["both_sides_exact_submit"]=sum(len(v)==2 and all(x["metrics"]["first_exact_submit"] for x in v) for v in pairs.values())
        result[model+"/"+hint]=r
    return result

def model_config(name):
    spec=read_json(FOLDER/"models.json")
    if name != "old":
        trained=FOLDER/"training"/name
        done=read_json(trained/"completion.json")
        check(done["status"],"complete","completed matched SFT run")
        spec[name]={"path":str(trained/"adapter/adapters.safetensors"),"sha256":done["adapter_sha256"]}
    adapter=spec[name]["path"]
    assert sha(Path(adapter))==spec[name]["sha256"]
    cfg={**SETTINGS,"adapters":{"old":str(OLD/"adapters.safetensors"),"target":adapter},
         "adapter_hashes":{"old":sha(OLD/"adapters.safetensors"),"target":spec[name]["sha256"]},"icl":""}
    return cfg,("frozen" if name=="old" else "targeted_sft")

def freeze():
    ident=identity()
    split_records={p.stem:read_jsonl(p) for p in DATA.glob("*.jsonl")}
    ids,families=set(),{}
    all_oracles=[]
    inputs=[]
    for split,cases in split_records.items():
        for c in cases:
            if c["case_id"] in ids: raise ValueError("duplicate case id")
            ids.add(c["case_id"])
            if c["family_id"] in families and families[c["family_id"]]!=split: raise ValueError("family overlap")
            families[c["family_id"]]=split
            if c.get("prefix_actions"): inputs.append({"split":split,**initial_prefix(c)})
            tape=AuthorizationTape(list(map(encode,c["oracle_actions"])))
            e=_authorization_play(c,tape,len(c["oracle_actions"]))
            m=evaluate_episode(e,len(e.trace))
            check(m["write_count_correct"],True,"expert path writes exact authorized scopes")
            check(m["terminal_business_state_correct"],True,"expert path SQLite")
            check(e.outcome,c["task"]["expect"]["outcome"],"expert terminal")
            all_oracles.append({"split":split,"case_id":c["case_id"],"messages":e.messages,"trace":e.trace,
              "audit":e.audit,"terminal":e.final,"metrics":m,"source":"scripted feasibility control"})
    # Different confirmation decisions inside a pair must be visible, never hidden in a scoring hint.
    for split in ("dev_pairs","final_pairs"):
        pairs=defaultdict(list)
        for c in split_records[split]: pairs[c["pair_id"]].append(c)
        if split=="final_pairs": assert len(pairs)>=12
        for pair in pairs.values():
            assert len(pair)==2
            a,b=pair
            check(a["task"]["initial_user"],b["task"]["initial_user"],"paired identical initial user")
            check(a["task"]["world"],b["task"]["world"],"paired identical SQLite world")
            check(a["prefix_actions"],b["prefix_actions"],"paired identical tool actions")
    rows_write(FOLDER/"prefixes.jsonl",inputs)
    rows_write(FOLDER/"oracles.jsonl",all_oracles)
    write_once(FOLDER/"models.json",{"old":{"path":str(OLD/"adapters.safetensors"),"sha256":sha(OLD/"adapters.safetensors")}})
    write_once(FOLDER/"freeze.json",{"identity":ident,"frozen_utc":utc(),"prefix_sha256":sha(FOLDER/"prefixes.jsonl"),
                                   "oracle_sha256":sha(FOLDER/"oracles.jsonl")})
    print("Frozen", {k:len(v) for k,v in split_records.items()})

def execute(split,names,phase):
    ident=identity()
    sealed=read_json(FOLDER/"freeze.json")
    check(ident,sealed["identity"],"frozen source and fixture identity")
    check(sha(FOLDER/"prefixes.jsonl"),sealed["prefix_sha256"],"prefix identity")
    cases=read_jsonl(DATA/(split+".jsonl"))
    paired=split.endswith("_pairs")
    out=FOLDER/split
    out.mkdir(exist_ok=True)
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false",
                      PYTHONDONTWRITEBYTECODE="1",HF_HUB_DISABLE_TELEMETRY="1")
    for name in names:
        cfg,weightarm=model_config(name)
        rawfile=out/(name+".jsonl")
        if phase=="run":
            write_once(out/(name+"_once.json"),{"started_utc":utc(),"freeze_sha256":sha(FOLDER/"freeze.json")})
            worker=Worker(cfg,SETTINGS["phase_seconds"])
            started=perf_counter()
            try:
                with rawfile.open("x") as handle:
                    for i,case in enumerate(cases):
                        for hint in (INPUTS if paired else ("baseline",)):
                            predict=lambda seen:worker.predict(weightarm,seen,worker.deadline)
                            p=Policy(case,hint,predict,paired)
                            budget=len(p.prefix)+SETTINGS["prefix_steps"] if paired else SETTINGS["e2e_steps"]
                            e=_authorization_play(case,p,budget)
                            row=score(case,name,hint,e,p,paired)
                            handle.write(encode(row)+"\n"); handle.flush()
                            print(split,name,case["case_id"],hint,row["metrics"]["first_acceptable"],row["metrics"]["sqlite_positive_completion"],flush=True)
            finally: worker.close()
            write_once(out/(name+"_complete.json"),{"sha256":sha(rawfile),"loads":worker.loads,"seconds":perf_counter()-started})
        else:
            done=read_json(out/(name+"_complete.json"))
            check(done["sha256"],sha(rawfile),"archived raw actions")
            records=read_jsonl(rawfile)
            expected=[(c,h) for c in cases for h in (INPUTS if paired else ("baseline",))]
            check([(r["case_id"],r["hint"]) for r in records],[(c["case_id"],h) for c,h in expected],"complete arm plan")
            tokenizer=v11.archived.local_tokenizer()
            for row,(case,hint) in zip(records,expected,strict=True):
                original=[r for r in row["steps"] if not r["scripted_prefix"]]
                for pred in original: verify_prediction(pred["model_messages"],weightarm,cfg,pred,tokenizer)
                source=iter(original)
                def replay(seen):
                    stored=next(source)
                    check(stored["model_messages"],seen,"original native input and summary")
                    return {k:stored[k] for k in ("raw","generation","elapsed_seconds")}
                p=Policy(case,hint,replay,paired)
                budget=len(p.prefix)+SETTINGS["prefix_steps"] if paired else SETTINGS["e2e_steps"]
                e=_authorization_play(case,p,budget)
                check(score(case,name,hint,e,p,paired),row,"actual tools, guards, SQLite and raw model outputs")
    scored=[r for n in names for r in read_jsonl(out/(n+".jsonl"))]
    result=summary(cases,scored,paired)
    path=out/("comparison_"+"_".join(names)+".json")
    if path.exists(): check(read_json(path),result,"recomputed counters")
    else:write_once(path,result)
    print(encode(result))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("freeze","run","verify"))
    p.add_argument("--split",choices=("dev_pairs","final_pairs","dev_e2e","final_e2e"))
    p.add_argument("--models",nargs="+",default=["old"],choices=("old","ordinary","targeted"))
    args=p.parse_args()
    if args.phase=="freeze":freeze()
    else:
        if not args.split:p.error("--split required")
        execute(args.split,args.models,args.phase)
if __name__=="__main__": main()
