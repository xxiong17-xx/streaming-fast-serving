"""VisionReward-Video score per video (THUDM/VisionReward, CogVLM2-Video, 29
checklist questions, linear weights) -- the metric SDVG used to separate 1.3B
from 14B.  Same logic as the official inference-video.py `score()`; the only
change is that the yes/no answer is compared case-insensitively (the official
script compares to lowercase 'yes'), and raw answers are kept.

Run inside the `vr` env from setup/install_eval.sh:
  python scripts/s2_eval_visionreward.py --root runs/step2 --prompts runs/prompts.json \
      --vr_repo third_party/VisionReward [--shard 0 --num_shards 2]
Writes <root>/metrics/visionreward[.k].jsonl (resumable).
"""
import argparse
import io
import json
from pathlib import Path

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/step2")
    ap.add_argument("--prompts", default="runs/prompts.json")
    ap.add_argument("--vr_repo", default="third_party/VisionReward")
    ap.add_argument("--model", default="THUDM/VisionReward-Video")
    ap.add_argument("--variants", nargs="*", default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    a = ap.parse_args()

    from decord import cpu, VideoReader, bridge
    from transformers import AutoModelForCausalLM, AutoTokenizer

    repo = Path(a.vr_repo)
    questions = open(repo / "VisionReward_Video" / "VisionReward_video_qa_select.txt").readlines()
    weight = np.array(json.load(open(repo / "VisionReward_Video" / "weight.json")))
    assert len(questions) == len(weight), (len(questions), len(weight))
    prompts = {p["id"]: p["text"] for p in json.load(open(a.prompts))["prompts"]}

    dtype = torch.bfloat16
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype, trust_remote_code=True).eval().to("cuda")

    def load_video(path, num_frames=24):
        bridge.set_bridge("torch")
        vr = VideoReader(io.BytesIO(open(path, "rb").read()), ctx=cpu(0))
        ts = [t[0] for t in vr.get_frame_timestamp(np.arange(len(vr)))]
        ids = []
        for second in range(round(max(ts)) + 1):
            closest = min(ts, key=lambda x: abs(x - second))
            ids.append(ts.index(closest))
            if len(ids) >= num_frames:
                break
        return vr.get_batch(ids).permute(3, 0, 1, 2)

    @torch.no_grad()
    def ask(video, query):
        inp = model.build_conversation_input_ids(tokenizer=tok, query=query, images=[video], history=[],
                                                 template_version="chat")
        inp = {"input_ids": inp["input_ids"].unsqueeze(0).to("cuda"),
               "token_type_ids": inp["token_type_ids"].unsqueeze(0).to("cuda"),
               "attention_mask": inp["attention_mask"].unsqueeze(0).to("cuda"),
               "images": [[inp["images"][0].to("cuda").to(dtype)]]}
        out = model.generate(**inp, max_new_tokens=2048, pad_token_id=128002, top_k=1, do_sample=False,
                             top_p=0.1, temperature=0.1)
        return tok.decode(out[:, inp["input_ids"].shape[1]][0])

    root = Path(a.root)
    outf = root / "metrics" / (f"visionreward.{a.shard}.jsonl" if a.num_shards > 1 else "visionreward.jsonl")
    outf.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    for f in (root / "metrics").glob("visionreward*.jsonl"):
        for l in f.read_text().splitlines():
            r = json.loads(l)
            done.add((r["variant"], r["prompt"]))
    vids = sorted((root / "videos").glob("*/*.mp4"))
    if a.variants:
        vids = [p for p in vids if p.parent.name in a.variants]
    vids = [p for k, p in enumerate(vids) if k % a.num_shards == a.shard]
    with open(outf, "a") as fo:
        for p in vids:
            key = (p.parent.name, int(p.stem))
            if key in done:
                continue
            prompt = prompts[int(p.stem)]
            video = load_video(p)
            answers = [ask(video, q.replace("[[prompt]]", prompt)) for q in questions]
            yes = np.array([1 if s.strip().lower().startswith("yes") else -1 for s in answers])
            odd = [s for s in answers if s.strip().lower() not in ("yes", "no")]
            score = float(np.mean(yes * weight))
            fo.write(json.dumps(dict(variant=key[0], prompt=key[1], score=score, answers=answers,
                                     non_yes_no=len(odd))) + "\n")
            fo.flush()
            print(f"{key[0]:24s} p{key[1]:03d} VisionReward={score:.4f}" + (f"  ({len(odd)} odd answers)" if odd else ""),
                  flush=True)


if __name__ == "__main__":
    main()
