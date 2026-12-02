import json, sys, urllib.request, torch
from transformers import AutoModel, AutoTokenizer
M = sys.argv[1]
texts = ["task: search result | query: what is the default value of the Option for PCI-E power management?",
         "title: none | text: The NVIDIA Accelerated Linux Graphics Driver supports X11 and Wayland. It installs kernel modules.",
         "title: none | text: The secret code for the blue lighthouse is 4817.",
         "task: search result | query: what is the secret code for the blue lighthouse?",
         "title: none | text: " + open(sys.argv[2]).read()[:6000]]
tok = AutoTokenizer.from_pretrained(M); model = AutoModel.from_pretrained(M, dtype=torch.float32, use_kernels=False).eval()
ref = []
with torch.no_grad():
    for t in texts:
        b = tok(t, return_tensors="pt"); h = model(**b).last_hidden_state[0]
        v = h.mean(0); ref.append(torch.nn.functional.normalize(v, dim=0))
        print("tokens", b["input_ids"].shape[1])
req = urllib.request.Request("http://127.0.0.1:8081/v1/embeddings", json.dumps({"input": texts}).encode(), {"Content-Type": "application/json"})
got = [torch.tensor(d["embedding"]) for d in json.load(urllib.request.urlopen(req))["data"]]
for r, g in zip(ref, got):
    print(len(g), "1-cos %.3e" % (1 - torch.dot(r, g / g.norm()).item()), "norm %.4f" % g.norm())
print("q-vs-doc ref %.4f got %.4f" % (torch.dot(ref[3], ref[2]), torch.dot(got[3]/got[3].norm(), got[2]/got[2].norm())))
