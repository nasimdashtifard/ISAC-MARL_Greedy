#!/usr/bin/env python3
# PPO-ISAC (Independent) with strong warm-start + epsilon-imitation for fast convergence.

import os, time, json, socket, struct, subprocess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ======== key knobs (fast + stable) ========
N = 4                   # UEs per AP
episodes = 1500
gamma = 0.90
lam   = 0.95

actor_lr  = 3e-4
critic_lr = 1e-3
value_coef = 0.9
entropy_coef = 0.001     # crisper policy (lower than before)
ppo_epochs = 8           # more learning per episode
clip_eps   = 0.2
grad_clip  = 1.0

sigma_start = 0.01       # small exploration on mask logits
sigma_end   = 0.00
sigma_decay = 0.997

warm_start_eps = 300     # longer BC
bc_weight      = 0.10    # stronger BC
eps_imitation  = 0.50    # 50% of actions are greedy during warm-start

model_latest = "marl_ppo_isac_latest.pt"
model_best   = "marl_ppo_isac_best.pt"

# ======== wire (uint32 BE) ========
def recv_json(conn, timeout=60):
    conn.settimeout(timeout)
    hdr = conn.recv(4)
    if not hdr: return None
    (n,) = struct.unpack("!I", hdr)
    buf=b""
    while len(buf)<n:
        c=conn.recv(n-len(buf))
        if not c: return None
        buf+=c
    return json.loads(buf.decode())

def send_json(conn, obj):
    data=json.dumps(obj).encode()
    conn.sendall(struct.pack("!I", len(data)) + data)

# ======== models ========
class Actor(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1=nn.Linear(dim,128); self.fc2=nn.Linear(128,128)
        self.out_mask=nn.Linear(128,dim)   # logits over DIM candidates
        self.out_alpha=nn.Linear(128,4)    # logits over 4 alpha bins
    def forward(self,x):
        h=torch.relu(self.fc1(x)); h=torch.relu(self.fc2(h))
        return self.out_mask(h), self.out_alpha(h)

class Critic(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1=nn.Linear(dim,128); self.fc2=nn.Linear(128,128)
        self.v=nn.Linear(128,1)
    def forward(self,x):
        h=torch.relu(self.fc1(x)); h=torch.relu(self.fc2(h))
        return self.v(h).squeeze(-1)       # [L]

# ======== utils ========
def normalize_rows(states):
    x=torch.tensor(states,dtype=torch.float32)
    m=x.mean(1,keepdim=True); s=x.std(1,keepdim=True)+1e-6
    return (x-m)/s

def sample_mask_no_replace(logits_row, topN, sigma):
    dim=logits_row.shape[0]; avail=torch.ones(dim,dtype=torch.bool)
    chosen=[]; logp=torch.tensor(0.0); ent=torch.tensor(0.0)
    for _ in range(min(topN,dim)):
        masked=logits_row.clone(); masked[~avail]=-1e9
        noisy=masked + (sigma*torch.randn_like(masked) if sigma>0 else 0.0)
        probs=F.softmax(noisy,-1)
        m=torch.distributions.Categorical(probs)
        idx=int(m.sample())
        logp+=m.log_prob(torch.tensor(idx)); ent+=m.entropy()
        chosen.append(idx); avail[idx]=False
    return chosen, logp, ent

def logp_mask_given_logits(logits_row, chosen_idx_list):
    dim=logits_row.shape[0]; avail=torch.ones(dim,dtype=torch.bool)
    logp=torch.tensor(0.0)
    for idx in chosen_idx_list:
        masked=logits_row.clone(); masked[~avail]=-1e9
        probs=F.softmax(masked,-1)
        m=torch.distributions.Categorical(probs)
        logp+=m.log_prob(torch.tensor(idx))
        avail[idx]=False
    return logp

def indices_to_mask(indices, dim):
    m=[0]*dim
    for i in indices: m[i]=1
    return m

def compute_gae(R,V,gamma=0.99,lam=0.95,normalize=True):
    T,L=R.shape
    adv=torch.zeros_like(R); next_v=torch.zeros(L); next_adv=torch.zeros(L)
    for t in reversed(range(T)):
        delta=R[t]+gamma*next_v-V[t]
        next_adv=delta+gamma*lam*next_adv
        adv[t]=next_adv; next_v=V[t]
    ret=adv+V
    if normalize:
        a=adv.view(-1); adv=(adv-a.mean())/(a.std()+1e-8)
    return adv,ret

# ======== main ========
def main():
    sigma=sigma_start; best_score=-1e9
    actor=critic=optA=optC=None

    for ep in range(1, episodes+1):
        print(f"[ppo-isac] === episode {ep}/{episodes} ===")
        env=subprocess.Popen(["./cf_marl_env"]); time.sleep(0.6)
        try:
            sock=socket.create_connection(("127.0.0.1",5555),timeout=10)
        except Exception as e:
            print("[ppo-isac] connect failed:", e)
            env.terminate(); env.wait(); break

        first=recv_json(sock)
        if not first or first.get("type")!="state":
            print("[ppo-isac] no initial state"); sock.close(); env.terminate(); env.wait(); break

        states=first["states"]; L=len(states); DIM=len(states[0])

        if actor is None:
            actor=Actor(DIM); critic=Critic(DIM)
            if os.path.exists(model_latest):
                try:
                    ckpt=torch.load(model_latest,map_location="cpu")
                    actor.load_state_dict(ckpt["actor"]); critic.load_state_dict(ckpt["critic"])
                    print("[ppo-isac] loaded", model_latest)
                except Exception as e:
                    print("[ppo-isac] start fresh:", e)
            optA=torch.optim.Adam(actor.parameters(), lr=actor_lr)
            optC=torch.optim.Adam(critic.parameters(), lr=critic_lr)
            print(f"[ppo-isac] init: L={L}, DIM={DIM}, N={N}")

        X_list=[]; mask_idx_list=[]; alpha_idx_list=[]; old_logp_list=[]; V_list=[]; R_list=[]

        # ---------- first step ----------
        x=normalize_rows(states)

        # (A) behavior cloning with grads
        if ep <= warm_start_eps:
            Phi=min(10, DIM-2)           # 10 betas, last 2 sensing features
            targets_mask=[]; targets_alpha=[]
            for l in range(L):
                betas=np.array(states[l][:Phi],dtype=np.float32)
                idx=np.argsort(-betas)[:N]
                tm=torch.zeros(DIM); tm[idx]=1.0
                targets_mask.append(tm)
                # push α higher (0.8) for first 100 eps, then 0.6
                targets_alpha.append(3 if ep<=100 else 2)
            targets_mask=torch.stack(targets_mask)
            targets_alpha=torch.tensor(targets_alpha)

            pm,pa=actor(x)  # WITH grads
            loss_bc = bc_weight * (
                F.binary_cross_entropy_with_logits(pm, targets_mask) +
                F.cross_entropy(pa, targets_alpha)
            )
            optA.zero_grad(); loss_bc.backward()
            nn.utils.clip_grad_norm_(actor.parameters(),1.0)
            optA.step()

        # (B) sample actions WITHOUT grads
        with torch.no_grad():
            mask_logits, alpha_logits = actor(x)
            V_rows = critic(x)

        old_logp_rows=torch.zeros(L); mask_choices_all=[]; alpha_idx_all=[]
        # epsilon-imitation (half the time in warm-start, use greedy action directly)
        use_imitation = (ep <= warm_start_eps) and (np.random.rand() < eps_imitation)
        if use_imitation:
            Phi=min(10, DIM-2)
            for l in range(L):
                betas=np.array(states[l][:Phi],dtype=np.float32)
                idx=np.argsort(-betas)[:N]
                mask_choices_all.append(list(idx))
                alpha_idx_all.append(2)  # 0.6 fixed during imitation
                old_logp_rows[l]=0.0     # dummy; imitation isn't used in ratio
        else:
            for l in range(L):
                chosen, lp_mask, _ = sample_mask_no_replace(mask_logits[l], N, sigma)
                probs_alpha=F.softmax(alpha_logits[l],-1)
                m_alpha=torch.distributions.Categorical(probs_alpha)
                a_idx=int(m_alpha.sample())
                lp_alpha=m_alpha.log_prob(torch.tensor(a_idx))
                old_logp_rows[l]=(lp_mask+lp_alpha).detach()
                mask_choices_all.append(chosen); alpha_idx_all.append(a_idx)

        actions=[indices_to_mask(mask_choices_all[l], DIM) for l in range(L)]
        send_json(sock, {"type":"action","actions":actions,"alpha_idx":alpha_idx_all})
        X_list.append(x); mask_idx_list.append(mask_choices_all)
        alpha_idx_list.append(alpha_idx_all); old_logp_list.append(old_logp_rows)
        V_list.append(V_rows.detach())

        # ---------- step loop ----------
        steps=0
        while True:
            msg=recv_json(sock)
            if msg is None: break
            t=msg.get("type")

            if t=="feedback":
                r_vec=np.array(msg["rewards"],dtype=np.float32)
                R_list.append(torch.tensor(r_vec)); steps+=1
                if steps%10==0:
                    print(f"[ppo-isac] ep {ep} step {steps}, r_mean={r_vec.mean():.3f}")

            elif t=="state":
                states=msg["states"]; x=normalize_rows(states)

                # (A) BC with grads
                if ep <= warm_start_eps:
                    Phi=min(10, DIM-2)
                    targets_mask=[]; targets_alpha=[]
                    for l in range(L):
                        betas=np.array(states[l][:Phi],dtype=np.float32)
                        idx=np.argsort(-betas)[:N]
                        tm=torch.zeros(DIM); tm[idx]=1.0
                        targets_mask.append(tm)
                        targets_alpha.append(3 if ep<=100 else 2)
                    targets_mask=torch.stack(targets_mask)
                    targets_alpha=torch.tensor(targets_alpha)

                    pm,pa=actor(x)
                    loss_bc = bc_weight * (
                        F.binary_cross_entropy_with_logits(pm, targets_mask) +
                        F.cross_entropy(pa, targets_alpha)
                    )
                    optA.zero_grad(); loss_bc.backward()
                    nn.utils.clip_grad_norm_(actor.parameters(),1.0)
                    optA.step()

                # (B) sample WITHOUT grads
                with torch.no_grad():
                    mask_logits, alpha_logits = actor(x)
                    V_rows = critic(x)

                old_logp_rows=torch.zeros(L); mask_choices_all=[]; alpha_idx_all=[]
                use_imitation = (ep <= warm_start_eps) and (np.random.rand() < eps_imitation)
                if use_imitation:
                    Phi=min(10, DIM-2)
                    for l in range(L):
                        betas=np.array(states[l][:Phi],dtype=np.float32)
                        idx=np.argsort(-betas)[:N]
                        mask_choices_all.append(list(idx))
                        alpha_idx_all.append(2)
                        old_logp_rows[l]=0.0
                else:
                    for l in range(L):
                        chosen, lp_mask, _ = sample_mask_no_replace(mask_logits[l], N, sigma)
                        probs_alpha=F.softmax(alpha_logits[l],-1)
                        m_alpha=torch.distributions.Categorical(probs_alpha)
                        a_idx=int(m_alpha.sample())
                        lp_alpha=m_alpha.log_prob(torch.tensor(a_idx))
                        old_logp_rows[l]=(lp_mask+lp_alpha).detach()
                        mask_choices_all.append(chosen); alpha_idx_all.append(a_idx)

                actions=[indices_to_mask(mask_choices_all[l], DIM) for l in range(L)]
                send_json(sock, {"type":"action","actions":actions,"alpha_idx":alpha_idx_all})
                X_list.append(x); mask_idx_list.append(mask_choices_all)
                alpha_idx_list.append(alpha_idx_all); old_logp_list.append(old_logp_rows)
                V_list.append(V_rows.detach())

            elif t=="episode_end":
                break

        sock.close(); env.wait()
        if len(R_list)==0:
            print("[ppo-isac] empty episode; continue.")
            continue

        # ---------- PPO update ----------
        T=len(R_list)
        X=torch.stack(X_list[:T])           # [T,L,DIM]
        V_t=torch.stack(V_list[:T]).float() # [T,L]
        R_t=torch.stack(R_list)             # [T,L]
        old_lp=torch.stack(old_logp_list[:T]) # [T,L]
        mask_idx = mask_idx_list[:T]
        alpha_idx= alpha_idx_list[:T]

        adv,ret=compute_gae(R_t,V_t,gamma=gamma,lam=lam,normalize=True)

        for _ in range(ppo_epochs):
            new_lp=torch.zeros_like(old_lp); ent_mix=torch.tensor(0.0)
            for t in range(T):
                ml, al = actor(X[t])
                for l in range(L):
                    # skip ratio for imitation steps (old_logp=0 -> we still include, but effect is small)
                    lp_mask = logp_mask_given_logits(ml[l], mask_idx[t][l])
                    pa = F.softmax(al[l],-1); m = torch.distributions.Categorical(pa)
                    lp_alpha = m.log_prob(torch.tensor(alpha_idx[t][l]))
                    new_lp[t,l] = lp_mask + lp_alpha
                    ent_mix += torch.distributions.Categorical(F.softmax(ml[l],-1)).entropy()
                    ent_mix += m.entropy()
            ent_mix = ent_mix/(T*X.shape[1])

            ratio=torch.exp(new_lp - old_lp)
            pg1=ratio*adv; pg2=torch.clamp(ratio,1.0-clip_eps,1.0+clip_eps)*adv
            policy_loss = -torch.mean(torch.min(pg1,pg2))

            V_now=[]
            for t in range(T):
                V_now.append(critic(X[t]))
            V_now=torch.stack(V_now)
            value_loss=F.mse_loss(V_now, ret)

            loss = policy_loss + value_coef*value_loss - entropy_coef*ent_mix
            optA.zero_grad(); optC.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(list(actor.parameters())+list(critic.parameters()), grad_clip)
            optA.step(); optC.step()

        score=float(R_t[-10:].mean().item() if T>=10 else R_t.mean().item())
        print(f"[ppo-isac] ep {ep}: T={T}, score(last10)={score:.3f}")
        torch.save({"actor":actor.state_dict(),"critic":critic.state_dict()}, model_latest)
        if score>best_score:
            best_score=score
            torch.save({"actor":actor.state_dict(),"critic":critic.state_dict()}, model_best)
            print(f"[ppo-isac] NEW BEST -> {model_best} (score {best_score:.3f})")

        sigma=max(sigma_end, sigma*sigma_decay)

    print("[ppo-isac] training finished.")

if __name__=="__main__":
    main()

