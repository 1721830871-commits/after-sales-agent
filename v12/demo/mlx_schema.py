"""Static original-action JSON constraints for the existing local MLX runtime."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
VENDOR = PROJECT / "v12/results/github_optimization/vendor"


def action_schema():
    """Describe original parser/tool syntax without restricting evidence or IDs."""
    from sales_agent.environment import TOOL_SCHEMAS
    from sales_agent.runner import OUTCOMES

    branches = []
    for entry in TOOL_SCHEMAS:
        function = entry["function"]
        arguments = deepcopy(function["parameters"])
        for property_schema in arguments["properties"].values():
            property_schema.pop("description", None)
            property_schema.update(minLength=1, maxLength=256, pattern=r"\S")
        branches.append({
            "type": "object",
            "properties": {"tool": {"const": function["name"]}, "arguments": arguments},
            "required": ["tool", "arguments"],
            "additionalProperties": False,
        })
    branches.extend([
        {"type": "object", "properties": {"ask": {"const": "order_id"}},
         "required": ["ask"], "additionalProperties": False},
        {"type": "object", "properties": {"final": {"enum": sorted(OUTCOMES)}},
         "required": ["final"], "additionalProperties": False},
    ])
    return {"anyOf": branches}


def _libraries():
    if str(VENDOR) not in sys.path:
        sys.path.insert(0, str(VENDOR))
    import llguidance
    import llguidance.hf
    import llguidance.mlx
    import llguidance.numpy
    return llguidance


class SchemaProcessor:
    """Consume only generated tokens and mask the next token with a fresh matcher."""

    def __init__(self, tokenizer, prompt_ids, grammar, schema_sha256, tokenizers):
        self.llg = _libraries()
        self.tokenizer = tokenizer
        self.prompt_ids = list(prompt_ids)
        self.seen = len(self.prompt_ids)
        self.grammar = grammar
        self.schema_sha256 = schema_sha256
        self.tokenizers = tokenizers
        self.matcher = None
        self.mask = None
        self.width = None
        self.calls = 0
        self.generated_ids = []
        self.lookahead_stop_tokens = 0

    def __call__(self, input_ids, logits):
        tokens = input_ids.tolist()
        if tokens[:len(self.prompt_ids)] != self.prompt_ids or len(tokens) < self.seen:
            raise RuntimeError("Schema processor received a different native prompt or token history")
        width = logits.shape[-1]
        if self.matcher is None:
            if width not in self.tokenizers:
                self.tokenizers[width] = self.llg.hf.from_tokenizer(
                    self.tokenizer._tokenizer, n_vocab=width,
                    eos_token=sorted(self.tokenizer.eos_token_ids),
                )
            self.matcher = self.llg.LLMatcher(self.tokenizers[width], self.grammar)
            self.mask = self.llg.numpy.allocate_token_bitmask(1, width)
            self.width = width
        if width != self.width:
            raise RuntimeError("The model's output vocabulary changed within one action")
        unseen = tokens[self.seen:]
        if unseen:
            if self.matcher.is_stopped():
                if any(token not in self.tokenizer.eos_token_ids for token in unseen):
                    raise RuntimeError("A non-stop token followed the completed JSON action")
                # MLX evaluates a token ahead. A terminal matcher has already
                # accepted the JSON and must not consume a second EOS.
                self.lookahead_stop_tokens += len(unseen)
            elif not self.matcher.consume_tokens(unseen):
                raise RuntimeError("A generated token violated the static action grammar")
        self.generated_ids.extend(unseen)
        self.seen = len(tokens)
        if self.matcher.is_error():
            raise RuntimeError(self.matcher.get_error())
        self.llg.numpy.fill_next_token_bitmask(self.matcher, self.mask, 0)
        self.calls += 1
        return self.llg.mlx.apply_token_bitmask(logits, self.mask)

    def audit(self):
        return {
            "backend": "llguidance", "version": self.llg.__version__,
            "schema_sha256": self.schema_sha256, "scope": "static original action syntax",
            "prompt_tokens_excluded": len(self.prompt_ids), "mask_calls": self.calls,
            "vocabulary_width": self.width, "consumed_generated_tokens": len(self.generated_ids),
            "accepting": bool(self.matcher and self.matcher.is_accepting()),
            "stopped": bool(self.matcher and self.matcher.is_stopped()),
            "error": self.matcher.get_error() if self.matcher else None,
            "uses_request_state": False,
            "lookahead_stop_tokens": self.lookahead_stop_tokens,
        }


def enable_schema(agent):
    """Inject constraints into stream_generate, preserving original prompt accounting."""
    if getattr(agent, "_static_action_schema_enabled", False):
        return agent
    llg = _libraries()
    schema = action_schema()
    serialized = json.dumps(schema, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    schema_sha256 = sha256(serialized.encode()).hexdigest()
    grammar = llg.LLMatcher.grammar_from_json_schema(schema)
    native_stream = agent._stream_generate
    tokenizers = {}
    grammars = {schema_sha256: grammar}

    def constrained_stream(model, tokenizer, prompt, **kwargs):
        contract = getattr(agent, "action_contract_schema", None)
        active_hash, active_grammar = schema_sha256, grammar
        if contract is not None:
            active_hash = sha256(json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            if active_hash not in grammars:
                grammars[active_hash] = llg.LLMatcher.grammar_from_json_schema(contract)
            active_grammar = grammars[active_hash]
        processor = SchemaProcessor(tokenizer, prompt, active_grammar, active_hash, tokenizers)
        options = {**kwargs, "logits_processors": [*(kwargs.get("logits_processors") or []), processor]}
        agent.last_schema_audit = None
        try:
            yield from native_stream(model, tokenizer, prompt, **options)
        finally:
            agent.last_schema_audit = processor.audit()
            if contract is not None:
                agent.last_schema_audit.update(scope="visible-state action choices", uses_request_state=True)

    agent._stream_generate = constrained_stream
    agent._static_action_schema_enabled = True
    return agent
