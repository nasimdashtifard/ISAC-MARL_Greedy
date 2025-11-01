#!/usr/bin/env python3
import os, json, socket, struct, numpy as np, torch
import torch.nn as nn
import torch.nn.functional as F

N=4; HOST,PORT="127.0.0.1",5555
model_path="marl_ppo_isac_best.pt"

def recv_json(conn, timeout=60):
    conn.settimeout(timeout)
    hdr=conn.recv(4)
    if not hdr: return None
    (n,)=struct.unpack("!I",hdr)
    buf=b""
    while len(buf)<n:
        c=conn.recv(n-len(buf))
        if not c: return None
        buf+=c
    return json.loads(buf.decode())

def send_json(conn,obj):
    data=json.dumps(obj).encode()
    conn.sendall(struct.pack("!I",len(data))+data)

class Actor(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.fc1=nn.Linear(dim,128); self.fc2=nn.Linear(128,128)
        self.out_mask=nn.Linear(128,dim); self.out_alpha=nn.Linear(128,4)
    def forward(self,x):
        h=torch.relu(self.fc1(x)); h=torch.relu(self.fc2(h))
        return self.out_mask(h), self.out_alpha(h)

def normalize_rows(states):
    x=torch.tensor(states,dtype=torch.float32)
    m=x.mean(1,keepdim=True); s=x.std(1,keepdim=True)+1e-6
    return (x-m)/s

def topN_mask_from_logits(logits_row, topN):
    v=logits_row.detach().cpu().numpy()
    idx=np.argsort(-v)[:topN]
    return [1 if i in idx else 0 for i in range(len(v))]

def main():
    print("[eval] connecting to env...")
    with socket.create_connection((HOST,PORT),timeout=10) as sock:
        print("[eval] connected.")
        first=recv_json(sock)
        if not first or first.get("type")!="state":
            print("[eval] no initial state"); return
        states=first["states"]; L=len(states); DIM=len(states[0])
        print(f"[eval] L={L}, DIM={DIM}, N={N}")

        if not os.path.exists(model_path):
            print("[eval] missing", model_path); return
        ckpt=torch.load(model_path,map_location="cpu")
        actor=Actor(DIM); actor.load_state_dict(ckpt["actor"]); actor.eval()
        print(f"[eval] loaded {model_path}")

        with torch.no_grad():
            x=normalize_rows(states)
            mask_logits,alpha_logits=actor(x)
            actions=[]; alpha_idx=[]
            for l in range(L):
                actions.append(topN_mask_from_logits(mask_logits[l], N))
                a=int(torch.argmax(alpha_logits[l]).item()); alpha_idx.append(a)
        print("[eval] alpha histogram (first step):", {i:alpha_idx.count(i) for i in range(4)})
        send_json(sock, {"type":"action","actions":actions,"alpha_idx":alpha_idx})

        while True:
            m=recv_json(sock)
            if m is None: break
            t=m.get("type")
            if t=="state":
                states=m["states"]
                with torch.no_grad():
                    x=normalize_rows(states)
                    mask_logits,alpha_logits=actor(x)
                    actions=[]; alpha_idx=[]
                    for l in range(L):
                        actions.append(topN_mask_from_logits(mask_logits[l], N))
                        a=int(torch.argmax(alpha_logits[l]).item()); alpha_idx.append(a)
                send_json(sock, {"type":"action","actions":actions,"alpha_idx":alpha_idx})
            elif t=="episode_end":
                print("[eval] episode_end"); break
    print("[eval] done.")

if __name__=="__main__":
    main()

