"""Use the archived inference engine with an explicit local adapter per experiment arm."""
from copy import deepcopy
from hashlib import sha256

from model_local import LocalAgent
from sales_agent.runner import encode

ARM_WEIGHTS = {"frozen": "old", "fixed_icl": "old", "targeted_sft": "target"}


def digest(value):
    return sha256(encode(value).encode()).hexdigest()


def with_examples(messages, arm, config):
    if arm != "fixed_icl":
        return messages
    actual = deepcopy(messages)
    if actual[0]["role"] != "system":
        raise ValueError("ICL is defined only on the existing system turn")
    actual[0]["content"] += config["icl"]
    return actual


def worker(pipe, config):
    try:
        agent = LocalAgent("qwen25_lora", config["max_tokens"], config["seed"])
        mx = agent._mx
        paths = config["adapters"]
        weights = {name: mx.load(file) for name, file in paths.items()}
        old = weights["old"]
        for name, checkpoint in weights.items():
            if not old or set(checkpoint) != set(old):
                raise ValueError(f"{name} differs from the original LoRA parameter set")
            if any(old[key].shape != checkpoint[key].shape or old[key].dtype != checkpoint[key].dtype for key in old):
                raise ValueError(f"{name} differs from the original adapter shapes or types")
        pipe.send(("ready", {**agent.metadata(), "available_adapters": config["adapter_hashes"]}))
        current = "old"
        while (request := pipe.recv()) is not None:
            arm, visible = request
            version = ARM_WEIGHTS[arm]
            if current != version:
                agent.model.load_weights(list(weights[version].items()), strict=False)
                mx.eval(agent.model.parameters())
                current = version
            prompt = with_examples(visible, arm, config)
            raw = agent.generate(prompt)
            made = dict(agent.last_generation, visible_messages_sha256=digest(visible),
                        adapter_sha256=config["adapter_hashes"][version])
            if made["messages_sha256"] != digest(prompt):
                raise RuntimeError("The runtime failed to consume the registered prompt")
            pipe.send(("prediction", {"raw": raw, "generation": made}))
    except (BrokenPipeError, EOFError):
        pass
    except Exception as error:
        pipe.send(("error", f"{type(error).__name__}: {error}"))
    finally:
        pipe.close()


def verify_prediction(visible, arm, cfg, prediction, tokenizer):
    expected = with_examples(visible, arm, cfg)
    native = tokenizer.apply_chat_template(expected, tokenize=True, add_generation_prompt=True, return_dict=False)
    generation = prediction["generation"]
    if ((generation["messages_sha256"], generation["visible_messages_sha256"], generation["context_token_ids_sha256"],
         generation["prompt_tokens"], generation["adapter_sha256"]) !=
        (digest(expected), digest(visible), digest(native), len(native), cfg["adapter_hashes"][ARM_WEIGHTS[arm]])):
        raise ValueError("Prediction did not consume the expected adapter, visible messages or native input tokens")
    if not 1 <= generation["generated_tokens"] <= cfg["max_tokens"]:
        raise ValueError("Invalid generated-token accounting")
