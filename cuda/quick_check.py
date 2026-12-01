"""Quick check during development: engine logits for prompt 0 against transformers (computed on the spot)."""
import subprocess, sys, numpy as np, torch
sys.path.insert(0, __import__("os").path.dirname(__file__) + "/..")
import common as C
model, wfile, variant = sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "splitk"
tok = C.load_tokenizer(model)
ids = C.chat_ids(tok, C.prompts()[0])
open("/tmp/qc_tokens.txt", "w").write(" ".join(map(str, ids)) + "\n")
r = subprocess.run(["cuda/llm_engine", "--weights", wfile, "--mode", "logits", "--tokens", "/tmp/qc_tokens.txt",
                    "--gen", "4", "--out", "/tmp/qc_logits.bin", "--variant", variant], capture_output=True, text=True)
print(r.stdout, r.stderr[-2000:])
eng = np.fromfile("/tmp/qc_logits.bin", dtype=np.float32).reshape(4, -1)
from transformers import AutoModelForCausalLM
m = AutoModelForCausalLM.from_pretrained(C.hf_dir(model), dtype=torch.float16 if "llama" in model else torch.bfloat16, device_map="cuda").eval()
seq = list(ids)
with torch.inference_mode():
    for i in range(4):
        lg = m(input_ids=torch.tensor([seq], device="cuda")).logits[0, -1].float().cpu().numpy()
        e = eng[i]
        print(i, "hf top1", lg.argmax(), "eng top1", e.argmax(), "maxabs", float(np.abs(lg - e).max()), "hf max", float(lg.max()))
        seq.append(int(lg.argmax()))
