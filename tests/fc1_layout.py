import json, sys
from pathlib import Path
import numpy as np, mlx.core as mx
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from h3ul import gguf as G
from h3ul.remote import BlockCache, RemoteFile, http_range
URL=("https://huggingface.co/ChrisColeTech/minimax-h3-turbo-GGUF/resolve/main/split/diffusion_models/minimax_h3_fl2va_turbo_Q3_K_M.gguf")
OFF="https://huggingface.co/MiniMaxAI/MiniMax-H3/resolve/12253298adb81e36757eabebb81d2ba1c0cc70cc/transformer/"
cache=BlockCache(Path("models/.blockcache"),1<<30); rf=RemoteFile(URL,cache=cache)
T=G.parse_header(G._BufferedReadFn(lambda o,n: rf.read(o,min(n,rf.size-o)),chunk=4<<20))["tensors"]
def gg(name):
    t=T[name]; return np.array(G.dequantize(mx.array(np.frombuffer(rf.read(t["offset"],t["nbytes"]),np.uint8)),t["type"],t["shape"],dtype=mx.float32))
off=json.load(open("tests/official_transformer_tensors.json"))
def orow(name,r):
    t=off[name]; a,_=t["data_offsets"]; w=t["shape"][1]; st=8+t["hl"]+a+r*w*2
    u=np.frombuffer(http_range(OFF+t["url"],st,st+w*2-1),np.uint16).astype(np.uint32)<<16; return u.view(np.float32)
fc1=gg("blocks.0.mlp.fc1.weight")
on="transformer_blocks.0.ff.net.0.proj.weight"
orows={r:orow(on,r) for r in (0,1,2,14336,14337,14338)}
cos=lambda a,b: float(a@b/np.linalg.norm(a)/np.linalg.norm(b))
for gr in (0,1,2,3,4,5,14336,14337,14338,28670,28671):
    best=max(orows,key=lambda r: abs(cos(fc1[gr],orows[r])))
    print(f"gguf row {gr:5d}: best official row {best:5d} cos={cos(fc1[gr],orows[best]):+.4f}  norm ratio={np.linalg.norm(fc1[gr])/np.linalg.norm(orows[best]):.3f}")
# norm ratio for qkv row 0 vs to_q
q=gg("blocks.0.attn.qkv_proj.weight")[0]; oq=orow("transformer_blocks.0.attn.to_q.weight",0)
print("qkv row0 norm ratio", np.linalg.norm(q)/np.linalg.norm(oq))
