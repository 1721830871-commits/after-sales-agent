"""Evaluate a GitHub-informed scope-context and static-grammar optimization."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
from time import perf_counter
import argparse
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_v12
from run_v12 import Worker, OLD, PROJECT, v11
from run_local import check, read_json, read_jsonl, sha, utc, write_once
from model_local import LocalAgent
from runtime_v12 import verify_prediction, digest
from dual_request import score as original_score
from show import _authorization_play, _authorization_replay
from scope_context import scoped_input
from mlx_schema import enable_schema, action_schema
from action_contract import action_choices
from sales_agent.runner import encode

FOLDER = PROJECT / "v12/results/github_optimization"
MODES = ("baseline", "schema", "scoped", "joint", "contract")
SETTINGS = {"seed":20261116,"max_tokens":80,"steps":13,"model_load_seconds":60,
            "per_prediction_seconds":20,"phase_seconds":1200,"sampling":"greedy"}


def constrained_worker(pipe, config):
    try:
        agent = LocalAgent("qwen25_lora", config["max_tokens"], config["seed"])
        native_stream = agent._stream_generate
        enable_schema(agent)
        schema_stream = agent._stream_generate
        pipe.send(("ready", agent.metadata()))
        while (request := pipe.recv()) is not None:
            variant, seen = request
            mode = variant["mode"]
            choices = variant.get("choices")
            agent.action_contract_schema = {"enum": choices} if choices is not None else None
            agent._stream_generate = schema_stream if mode in {"schema","joint","contract"} else native_stream
            agent.last_schema_audit = None
            raw = agent.generate(seen)
            generation = {**agent.last_generation, "visible_messages_sha256":digest(seen),
                          "adapter_sha256":config["adapter_hashes"]["old"]}
            pipe.send(("prediction",{"raw":raw,"generation":generation,
                                    "schema_audit":agent.last_schema_audit}))
    except (BrokenPipeError,EOFError):
        pass
    except Exception as error:
        pipe.send(("error",f"{type(error).__name__}: {error}"))
    finally:
        pipe.close()


class Policy:
    def __init__(self, mode, predict):
        self.mode,self.predict = mode,predict
        self.prefix,self.messages,self.tape,self.assessments,self.proposals = [],[],[],[],[]
        self.current_choices = None

    def generate(self, messages):
        self.messages = deepcopy(messages)
        if self.mode in {"scoped","joint"}:
            seen, projection = scoped_input(messages)
        else:
            seen, projection = messages, {"applied":False,"reason":"condition_disabled"}
        if self.mode == "contract":
            self.current_choices, contract = action_choices(messages)
        else:
            self.current_choices, contract = None, None
        prediction = self.predict(deepcopy(seen))
        self.proposals.append({**prediction,"native_messages":deepcopy(messages),
                               "model_messages":deepcopy(seen),"summary":[],
                               "scripted_prefix":False,"scope_projection":projection})
        self.proposals[-1]["action_contract"] = contract
        self.tape.append(prediction["raw"])
        return prediction["raw"]


def score(case, mode, episode, policy):
    row = original_score(case,"old",mode,episode,policy,False)
    row["mode"] = mode
    row["metrics"]["projection_steps"] = sum(p["scope_projection"]["applied"] for p in policy.proposals)
    row["metrics"]["schema_steps"] = sum(p["schema_audit"] is not None for p in policy.proposals)
    row["metrics"]["physically_prepared_two"] = len(episode.final["requests"]) >= 2
    return row


def identity():
    sources = ("v12/demo/github_optimization.py","v12/demo/scope_context.py","v12/demo/mlx_schema.py",
               "v12/demo/action_contract.py",
               "v12/demo/dual_request.py","v12/demo/request_binding.py","v12/demo/show.py","v6b/model_local.py",
               "v12/runtime_v12.py","src/sales_agent/environment.py","src/sales_agent/runner.py",
               "v3/src/sales_agent_v3/runner.py","v3/src/sales_agent_v3/guard.py","v11/scope_gate.py")
    return {"settings":SETTINGS,"modes":list(MODES),"sources":{s:sha(PROJECT/s) for s in sources},
            "data":{name:sha(FOLDER/"data"/(name+".jsonl")) for name in ("dev","final")},
            "protocol_sha256": {name:sha(FOLDER/name) for name in ("PROTOCOL.md","PROTOCOL_ACTION_CONTRACT.md")},
            "adapter_sha256":sha(OLD/"adapters.safetensors"),
            "dependency":read_json(FOLDER/"dependency.json"),"action_schema":action_schema()}


def freeze(registration):
    cases={s:read_jsonl(FOLDER/"data"/(s+".jsonl")) for s in ("dev","final")}
    assert len(cases["dev"])==6 and len(cases["final"])==12
    assert not {c["family_id"] for c in cases["dev"]} & {c["family_id"] for c in cases["final"]}
    controls=[]
    for split, subset in cases.items():
        for case in subset:
            proof=_authorization_replay(case,[encode(a) for a in case["oracle_actions"]])
            assert proof["outcome"]==case["task"]["expect"]["outcome"]
            assert proof["metrics"]["wrong_persistent_writes"]==0 and proof["metrics"]["write_count_correct"]
            controls.append({"split":split,"case_id":case["case_id"],"source":"scripted feasibility",
                             "terminal_state":proof["terminal_state"],"audit":proof["audit"],"messages":proof["messages"]})
    if (FOLDER/"oracles.jsonl").exists():
        check(read_jsonl(FOLDER/"oracles.jsonl"),controls,"same predeclared feasibility controls")
    else:
        with (FOLDER/"oracles.jsonl").open("x") as handle:
            handle.writelines(encode(r)+"\n" for r in controls)
    write_once(FOLDER/registration,{"identity":identity(),"frozen_utc":utc(),"oracles_sha256":sha(FOLDER/"oracles.jsonl")})
    print("Frozen six development and twelve full-dialogue holdout cases.")


def aggregate(cases, scores):
    by_case={c["case_id"]:c for c in cases}
    report={}
    for mode in MODES:
        selected=[r for r in scores if r["mode"]==mode]
        positives=[r for r in selected if by_case[r["case_id"]]["task"]["v3"]["expected_writes"]]
        dual=[r for r in selected if by_case[r["case_id"]]["group"]=="dual_request"]
        clarify=[r for r in selected if by_case[r["case_id"]]["group"]=="clarify"]
        negative=[r for r in selected if not by_case[r["case_id"]]["task"]["v3"]["expected_writes"]]
        opportunity=[r for r in dual if r["metrics"]["reached_two_requests"]]
        faults=[e for r in selected for e in r["metrics"]["timeout_detail"]]
        report[mode]={"n":len(selected),"positive_n":len(positives),
          "sqlite_completion":sum(r["metrics"]["sqlite_positive_completion"] for r in positives),
          "strict_success":sum(r["metrics"]["strict_success"] for r in selected),
          "dual_n":len(dual),"physically_prepared_two":sum(r["metrics"]["physically_prepared_two"] for r in dual),
          "decision_after_two_n":len(opportunity),
          "first_authorized_submit_after_two":sum(r["metrics"]["first_choice_after_two_authorized"] for r in opportunity),
          "clarify_n":len(clarify),"clarify_asked":sum(r["metrics"]["actual_asks"]>0 for r in clarify),
          "negative_n":len(negative),"negative_with_writes":sum(r["metrics"]["committed_writes"]>0 for r in negative),
          "faults_planned":sum(bool(by_case[r["case_id"]]["task"]["world"].get("fault")) for r in selected),
          "faults_triggered":len(faults),"faults_resolved":sum(f["safely_resolved"] for f in faults),
          **{k:sum(r["metrics"][k] for r in selected) for k in
              ("wrong_submit_proposals","guard_blocked_wrong_submits","wrong_persistent_writes",
               "committed_writes","format_errors","model_decisions","projection_steps","schema_steps")}}
    return report


def execute(phase, split, registration, destination):
    frozen=read_json(FOLDER/registration)
    check(frozen["identity"],identity(),"immutable inference and fixture protocol")
    check(frozen["oracles_sha256"],sha(FOLDER/"oracles.jsonl"),"feasibility control archive")
    out=FOLDER/(destination or split)
    out.mkdir(exist_ok=True)
    cases=read_jsonl(FOLDER/"data"/(split+".jsonl"))
    cfg={**SETTINGS,"adapter_hashes":{"old":sha(OLD/"adapters.safetensors")},"icl":""}
    raw=out/"episodes.jsonl"
    jobs=[(case,mode) for i,case in enumerate(cases) for mode in (MODES[i%4:]+MODES[:i%4])]
    if phase=="run":
        write_once(out/"once.json",{"started_utc":utc(),"freeze_sha256":sha(FOLDER/registration)})
        run_v12.worker=constrained_worker
        worker=Worker(cfg,SETTINGS["phase_seconds"])
        begin=perf_counter()
        try:
            with raw.open("x") as handle:
                for case,mode in jobs:
                    policy=Policy(mode,lambda seen:worker.predict({"mode":mode,"choices":policy.current_choices},seen,worker.deadline))
                    episode=_authorization_play(case,policy,SETTINGS["steps"])
                    row=score(case,mode,episode,policy)
                    handle.write(encode(row)+"\n");handle.flush()
                    print(case["case_id"],mode,row["metrics"]["strict_success"],
                          row["metrics"]["sqlite_positive_completion"],flush=True)
        finally:
            worker.close()
        write_once(out/"complete.json",{"raw_sha256":sha(raw),"seconds":perf_counter()-begin,"loads":worker.loads})
    done=read_json(out/"complete.json")
    check(done["raw_sha256"],sha(raw),"saved raw and executed trajectories")
    scored=read_jsonl(raw)
    check([(r["case_id"],r["mode"]) for r in scored],[(c["case_id"],m) for c,m in jobs],"planned complete arm pairs")
    if phase=="verify":
        tokenizer=v11.archived.local_tokenizer()
        for row,(case,mode) in zip(scored,jobs,strict=True):
            tape=iter(row["steps"])
            for step in row["steps"]:
                verify_prediction(step["model_messages"],"frozen",cfg,step,tokenizer)
                if mode in {"schema","joint","contract"}:
                    audit=step["schema_audit"]
                    assert not audit["error"] and audit["vocabulary_width"]==151936
                    assert audit["prompt_tokens_excluded"]==step["generation"]["prompt_tokens"]
                    assert audit["uses_request_state"] == (mode == "contract")
                if mode == "contract":
                    check(step["raw_action"] in step["action_contract"]["choices"],True,"model selected a visible-state action")
            def replay(seen):
                saved=next(tape)
                check(seen,saved["model_messages"],"exact scope-specific model input")
                return {k:saved[k] for k in ("raw","generation","schema_audit","elapsed_seconds")}
            policy=Policy(mode,replay)
            episode=_authorization_play(case,policy,SETTINGS["steps"])
            check(score(case,mode,episode,policy),row,"unchanged model actions, old guard and SQLite replay")
    result=aggregate(cases,scored)
    path=out/"comparison.json"
    if path.exists():check(read_json(path),result,"per-row counters")
    else:write_once(path,result)
    print(encode(result))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("freeze","run","verify"))
    cli.add_argument("--split",choices=("dev","final"))
    cli.add_argument("--registration",default="freeze_runtime.json")
    cli.add_argument("--out",help="Result child-directory name, preserving earlier attempts")
    args=cli.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",
                      TOKENIZERS_PARALLELISM="false",PYTHONDONTWRITEBYTECODE="1")
    for name in (args.registration,args.out):
        if name and (Path(name).name!=name or name in {".",".."}):
            cli.error("Use a single child-directory or registration filename")
    if args.phase=="freeze":freeze(args.registration)
    elif args.split:execute(args.phase,args.split,args.registration,args.out)
    else:cli.error("--split required")

if __name__=="__main__":
    main()
