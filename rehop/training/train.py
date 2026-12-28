"""Offline first-stage evidence selection. Train on assistant tokens only."""
import hashlib
import json
import math
import os
import random
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
import peft

DATA_SHA = "4a7b88a4ee8fa33b110a2392f7e14ba1b37c5bbcc64ea0cccfdc3f8c8b72c919"
WEIGHT_SHA = "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"
BASE = Path(os.environ["SMALL"])
SEED, EPOCHS, EFFECTIVE = int(os.environ["SELECTOR_SEED"]), 2, 8
MICRO = int(os.getenv("MICRO", "4"))
MIB = 1024**2
OUT = Path(os.getenv("OUT", "lora_01"))


def log(event, **info):
    print(json.dumps(dict(event=event, time=time.strftime("%F %T"), **info)), flush=True)


def examples(tok):
    raw = (Path(__file__).resolve().parents[1] / "resources/phase1_sft.jsonl").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == DATA_SHA
    rows, mix = [], Counter()
    for line in raw.splitlines():
        msgs = json.loads(line)["messages"]
        assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
        state, label = [json.loads(m["content"]) for m in msgs[1:]]
        act = label["action"]
        mix[act] += 1
        if act == "DEFER":
            assert set(label) == {"action"}
        else:
            assert label["fact_id"] in {f["id"] for f in state["candidate_facts"]}
            assert (act == "ANSWER") == (state["hop_index"] == len(state["relation_plan"]))
        prefix = tok.apply_chat_template(msgs[:2], tokenize=False, add_generation_prompt=True)
        full = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        assert full.startswith(prefix) and full[len(prefix):].strip() == msgs[2]["content"] + tok.eos_token
        x = tok.encode(prefix, add_special_tokens=False)
        y = tok.encode(msgs[2]["content"], add_special_tokens=False) + [tok.eos_token_id]
        assert tok.decode(x + y) == full.rstrip()
        rows.append((x, y))
    assert len(rows) == 1000 and mix == dict(ANSWER=250, BIND=450, DEFER=300)
    log("data", rows=len(rows), counts=mix, max_tokens=max(len(x)+len(y) for x,y in rows),
        supervised_tokens=sum(len(y) for _,y in rows), sha256=DATA_SHA)
    return rows


def main():
    assert EFFECTIVE % MICRO == 0 and MICRO > 0
    random.seed(SEED)
    torch.manual_seed(SEED)
    with (BASE / "model.safetensors").open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    assert h.hexdigest() == WEIGHT_SHA
    assert SEED in (42, 17, 123)
    tok = transformers.AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    rows = examples(tok)
    free, total = torch.cuda.mem_get_info()
    log("hardware", gpu=torch.cuda.get_device_name(), free_mib=free//MIB, pid=os.getpid(),
        torch=torch.__version__, transformers=transformers.__version__, peft=peft.__version__,
        micro=MICRO, effective=EFFECTIVE, epochs=EPOCHS, seed=SEED, weights=WEIGHT_SHA)
    if free < 6400*MIB:
        raise RuntimeError("Less than 6400 MiB free before model load")
    torch.cuda.set_per_process_memory_fraction(5120*MIB/total, 0)
    base = transformers.AutoModelForCausalLM.from_pretrained(
        BASE, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa")
    assert base.config.model_type == "qwen2" and base.config.hidden_size == 1536
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    cfg = peft.LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16,
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], lora_dropout=0.05)
    model = peft.get_peft_model(base, cfg).cuda().train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert trainable and all("lora_" in n for n,p in model.named_parameters() if p.requires_grad)
    log("model", trainable=sum(p.numel() for p in trainable), checkpointing=model.is_gradient_checkpointing)
    opt = torch.optim.AdamW(trainable, lr=1e-4, weight_decay=0.01, foreach=False)
    steps = EPOCHS * len(rows) // EFFECTIVE

    def loss(batch):
        # Left pad so every target ends at the same position. Only project its suffix.
        size = max(len(x)+len(y)-1 for x,y in batch)
        tail = max(len(y) for _,y in batch)
        ids, mask, labels = [], [], []
        for x,y in batch:
            seq = x + y[:-1]
            pad = size-len(seq)
            ids.append([tok.pad_token_id]*pad + seq)
            mask.append([0]*pad + [1]*len(seq))
            labels.append([-100]*(tail-len(y)) + y)
            assert ids[-1][-len(y):] == [x[-1]] + y[:-1]
        tokens, attn, gold = [torch.tensor(a, device="cuda") for a in (ids, mask, labels)]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=tokens, attention_mask=attn, use_cache=False,
                           logits_to_keep=tail).logits
            assert logits.shape[:2] == gold.shape
            return F.cross_entropy(logits.flatten(0,1).float(), gold.flatten(), reduction="sum")

    def memory():
        return dict(peak_alloc_mib=torch.cuda.max_memory_allocated()//MIB,
                    peak_reserved_mib=torch.cuda.max_memory_reserved()//MIB,
                    remaining_mib=torch.cuda.mem_get_info()[0]//MIB)

    ordered = sorted(rows, key=lambda r: len(r[0])+len(r[1]), reverse=True)
    probe = ordered[:MICRO]
    l = loss(probe)/sum(len(y) for _,y in probe)
    l.backward()
    norm = torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
    assert norm.item() > 0 and math.isfinite(l.item())
    log("longest_backward_ok", loss=l.item(), grad=norm.item(), **memory())
    opt.zero_grad(set_to_none=True)
    del l
    OUT.mkdir(exist_ok=False)
    step, start = 0, time.monotonic()
    for epoch in range(1, EPOCHS+1):
        random.shuffle(rows)
        epoch_loss = 0.
        for i in range(0, len(rows), EFFECTIVE):
            group = sorted(rows[i:i+EFFECTIVE], key=lambda r:len(r[0]))
            n = sum(len(y) for _,y in group)
            step += 1
            lr = 1e-4 * min(step/10, (steps-step+1)/(steps-10))
            opt.param_groups[0]["lr"] = lr
            value = 0.
            for j in range(0,len(group),MICRO):
                l = loss(group[j:j+MICRO])/n
                l.backward()
                value += l.detach().item()
            norm = torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
            if not math.isfinite(value):
                raise RuntimeError("Nonfinite loss")
            opt.step()
            opt.zero_grad(set_to_none=True)
            epoch_loss += value
            if step <= 3 or step % 5 == 0:
                log("update", epoch=epoch, rows=i+len(group), step=step, total=steps,
                    loss=round(value,5), grad=norm.item(), lr=lr, elapsed=round(time.monotonic()-start,2),
                    **memory())
        path = OUT / f"epoch_{epoch}"
        model.save_pretrained(path, safe_serialization=True, save_embedding_layers=False)
        assert (path/"adapter_model.safetensors").stat().st_size > 0
        log("saved", path=str(path), mean_train_loss=epoch_loss*EFFECTIVE/len(rows), **memory())
    log("complete", steps=step, **memory())


if __name__ == "__main__":
    main()
