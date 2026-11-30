"""
MSKT: Multi-head Sparse attention for Knowledge Tracing
Zhou et al., "Deep learning based knowledge tracing in intelligent tutoring
systems", Scientific Reports 15:21395 (2025).

Drop-in model for pykt-toolkit. It uses the same forward signature as pykt's
SAINT, (in_ex, in_cat, in_res, qtest=False), so pykt's training and
evaluation code can treat "mskt" exactly like "saint".

Components (mapped to the paper):
  * Encoder input  = question emb + category (concept) emb + positional emb (Fig. 3/6)
  * Sparse self-attention encoder: ProbSparse-style attention. In each head only
    the "active" queries (about u = factor * ln L of them, picked by the
    max-minus-mean score) get full attention; "lazy" queries get the mean of
    the values they may see (Fig. 5/6).
  * Distilling between encoder layers: causal Conv1d + ELU + MaxPool(stride 2),
    so the sequence goes L -> L/2 -> L/4 (Fig. 6).
  * Generative decoder: response emb + positional emb, sparse self-attention
    restricted to the last `decoder_window` steps (it "looks forward n steps",
    Fig. 7B), then multi-head cross-attention over the encoder output (Fig. 3).
  * Knowledge state = decoder output (x) encoder output (element-wise product),
    then a fully connected layer predicts correctness (Fig. 2, "Cognition module").

No future leakage: every attention mask, including attention onto the pooled
(distilled) encoder tokens, is built from the last original time step each
token has seen. The prediction at step t depends only on q_0..q_t and r_0..r_{t-1}.
Test with `leakage_check()` at the bottom of this file.

MSKT-DF extensions (our contribution; all default OFF, so the original MSKT is unchanged):
  use_rasch=1  : difficulty-aware embeddings. Encoder input = concept emb + mu_q * d_c
                 (a scalar difficulty per question times a concept "variation" vector, Rasch-style)
                 instead of a free embedding per question; decoder input = interaction emb of
                 (c_{t-1}, r_{t-1}) + mu_{q_{t-1}} * f_(c,r). Without question ids (ASSIST2015)
                 only the interaction-aware decoder input is used.
  use_forget=1 : forgetting-aware attention. Every attention score gets a learned per-head decay
                 -softplus(theta_h) * log(1 + gap), gap = minutes between the two steps when
                 timestamps exist (ASSIST2012/2017) else the number of steps. Lazy (non-selected)
                 ProbSparse queries use the decay-weighted average instead of a plain mean.
  use_gate=1   : gated knowledge-state fusion  ks = g * dec + (1 - g) * (dec * enc),
                 g = sigmoid(W [dec; enc]), instead of the fixed product dec * enc.

MSKT-DF+ extensions (borrowed from AKT / simpleKT; all default OFF, so MSKT and MSKT-DF are unchanged):
  use_retriever=1 : AKT-style knowledge retriever. An interaction stream y_j = emb(c_j, r_j)
                    (+ mu_{q_j} * f(c_j, r_j) when use_rasch, sharing the encoder difficulty) goes through
                    n_ret_blocks causal self-attention blocks (AKT's knowledge encoder). Then, at step t,
                    query = encoder question state at t, keys = encoder question states at j < t,
                    values = y_j (strictly past, so r_t is never seen). With use_forget the retriever uses the same
                    learned time/step decay as the rest of MSKT-DF (AKT's monotonic attention idea).
                    Its output is added to the knowledge state (or concatenated when use_mlp_head=1).
  use_mlp_head=1  : AKT's prediction head: MLP(512 -> 256 -> 1) on [knowledge state ; retrieved ; question state]
                    instead of a single linear layer.

Ablations (paper Table 6):
  MSKT        : use_sparse_attn=1, use_generative_decoder=1
  MSKT-GD     : use_generative_decoder=0
  MSKT-GD-SA  : use_generative_decoder=0, use_sparse_attn=0
"""
import math

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Dropout, Embedding, Linear

from .utils import transformer_FFN, pos_encode

device = "cpu" if not torch.cuda.is_available() else "cuda"


# --------------------------------------------------------------------------- #
# Masks                                                                        #
# --------------------------------------------------------------------------- #
def coverage_mask(q_last, k_last, window=None):
    """Boolean mask, True = blocked.

    q_last[i] / k_last[j] = last ORIGINAL time step that query i / key j has
    seen. A query may attend to a key only if the key has not seen anything
    after the query's own time step. With `window`, keys older than
    `window` steps are blocked as well (generative decoder).
    """
    q = q_last.view(-1, 1)
    k = k_last.view(1, -1)
    blocked = k > q
    if window is not None and window > 0:
        blocked = blocked | (k <= q - window)
    return blocked


def step_gap(q_last, k_last, times=None):
    """Gap between a query step and a key step, >= 0.
    times=None -> number of steps (1, Lq, Lk); else minutes from timestamps in ms (B, Lq, Lk)."""
    if times is None:
        return (q_last.view(1, -1, 1) - k_last.view(1, 1, -1)).abs().float()
    t0 = times[:, :1]
    tq = (times[:, q_last] - t0)             # int64 differences keep ms precision
    tk = (times[:, k_last] - t0)
    return (tq.unsqueeze(-1) - tk.unsqueeze(-2)).abs().float() / 60000.0


# --------------------------------------------------------------------------- #
# Multi-head (ProbSparse) attention                                            #
# --------------------------------------------------------------------------- #
class SparseMultiheadAttention(nn.Module):
    """Multi-head attention with optional ProbSparse query selection.

    sparse=False -> standard scaled dot-product attention (Eq. 1).
    sparse=True  -> for each head, compute the query sparsity measure
                    M(q_i) = max_j s_ij - mean_j s_ij over the keys the query
                    may see. About u = factor * ln Lq queries are "active" and
                    get full softmax attention; the "lazy" queries get the mean
                    of their visible values. The top-u choice is made causally
                    (see below), so it never depends on future steps.
    """

    def __init__(self, d_model, n_heads, dropout, sparse=True, factor=5, forget=False):
        super().__init__()
        self.forget = forget
        if forget:   # learned per-head forgetting rate, softplus(-2) ~ 0.13 at the start
            self.theta = nn.Parameter(torch.full((n_heads,), -2.0))
        assert d_model % n_heads == 0, "emb_size must be divisible by num_attn_heads"
        self.h = n_heads
        self.dk = d_model // n_heads
        self.sparse = sparse
        self.factor = factor
        self.wq = Linear(d_model, d_model)
        self.wk = Linear(d_model, d_model)
        self.wv = Linear(d_model, d_model)
        self.wo = Linear(d_model, d_model)
        self.attn_drop = Dropout(dropout)
        self.last_attn = None  # kept for visualising attention maps (Fig. 5)

    def forward(self, q, k, v, mask, gap=None):
        # q: (B, Lq, D), k/v: (B, Lk, D), mask: (Lq, Lk) bool, True = blocked
        B, Lq, _ = q.shape
        Lk = k.shape[1]
        Q = self.wq(q).view(B, Lq, self.h, self.dk).transpose(1, 2)  # B h Lq dk
        K = self.wk(k).view(B, Lk, self.h, self.dk).transpose(1, 2)
        V = self.wv(v).view(B, Lk, self.h, self.dk).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.dk)  # B h Lq Lk
        decay = None
        if self.forget and gap is not None:
            decay = -F.softplus(self.theta).view(1, -1, 1, 1) * torch.log1p(gap).unsqueeze(1)  # (B|1) h Lq Lk
            scores = scores + decay
        scores = scores.masked_fill(mask, float("-inf"))

        attn = torch.softmax(scores, dim=-1)
        self.last_attn = attn.detach()
        full = torch.matmul(self.attn_drop(attn), V)  # B h Lq dk
        u = min(Lq, int(math.ceil(self.factor * math.log(max(Lq, 2)))))
        if not self.sparse or u >= Lq:
            out = full
        else:
            visible = (~mask).float()  # Lq Lk
            n_vis = visible.sum(-1).clamp(min=1.0)  # Lq
            # query sparsity measurement (max - mean over visible keys)
            s_max = scores.max(dim=-1).values
            s_mean = scores.masked_fill(mask, 0.0).sum(-1) / n_vis
            M = s_max - s_mean  # B h Lq

            # Causal top-u selection. A plain topk over the whole sequence would
            # let FUTURE queries decide whether query i is active (a leak), so
            # query i is active when its M is in the top (u / Lq) fraction of
            # the M values of queries 0..i.
            frac = u / Lq
            earlier = torch.tril(torch.ones(Lq, Lq, dtype=torch.bool, device=M.device))
            higher = (M.unsqueeze(-2) > M.unsqueeze(-1)) & earlier  # [.., i, j]: j<=i and M_j > M_i
            rank = higher.sum(-1).float()  # how many earlier queries beat query i
            n_seen = torch.arange(1, Lq + 1, device=M.device).float()
            active = rank < torch.clamp(torch.ceil(frac * n_seen), min=1.0)  # B h Lq

            # lazy queries: mean of the values they are allowed to see
            if decay is None:
                lazy = torch.matmul(visible / n_vis.unsqueeze(-1), V)  # B h Lq dk
            else:     # forgetting-weighted mean (recent steps count more)
                w = torch.softmax(decay.masked_fill(mask, float("-inf")), dim=-1)
                lazy = torch.matmul(w, V)
            out = torch.where(active.unsqueeze(-1), full, lazy)

        out = out.transpose(1, 2).contiguous().view(B, Lq, self.h * self.dk)
        return self.wo(out)


# --------------------------------------------------------------------------- #
# Encoder                                                                      #
# --------------------------------------------------------------------------- #
class MSKT_Encoder_layer(nn.Module):
    """Pre-norm: x + Drop(SparseAttn(LN(x)));  x + Drop(FFN(LN(x)))"""

    def __init__(self, d_model, n_heads, dropout, sparse, factor, causal=True, forget=False):
        super().__init__()
        self.causal = causal
        self.attn = SparseMultiheadAttention(d_model, n_heads, dropout, sparse, factor, forget=forget)
        self.ffn = transformer_FFN(d_model, dropout)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.drop1 = Dropout(dropout)
        self.drop2 = Dropout(dropout)

    def forward(self, x, last, times=None):
        if self.causal:
            mask = coverage_mask(last, last)
        else:   # PAPER-LITERAL VARIANT: Informer-style encoder without a causal mask (sees FUTURE questions)
            mask = torch.zeros(len(last), len(last), dtype=torch.bool, device=x.device)
        h = self.ln1(x)
        gap = step_gap(last, last, times) if self.attn.forget else None
        x = x + self.drop1(self.attn(h, h, h, mask, gap))
        x = x + self.drop2(self.ffn(self.ln2(x)))
        return x


class CausalDistilLayer(nn.Module):
    """Self-attention distilling between encoder layers (Fig. 6), made causal.

    Conv1d(k=3) with LEFT padding only -> LayerNorm -> ELU -> MaxPool(2, stride 2).
    Pooled token j combines original steps up to last[2j+1]; we track that
    so later masks stay leak-free. (LayerNorm instead of BatchNorm, because
    batch statistics would mix in future time steps.)
    """

    def __init__(self, d_model, dropout):
        super().__init__()
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=3)
        self.norm = nn.LayerNorm(d_model)
        self.act = nn.ELU()
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2, ceil_mode=True)
        self.drop = Dropout(dropout)

    def forward(self, x, last):
        y = F.pad(x.transpose(1, 2), (2, 0))  # (B, D, L+2), causal left padding
        y = self.conv(y).transpose(1, 2)  # (B, L, D)
        y = self.drop(self.act(self.norm(y)))
        y = self.pool(y.transpose(1, 2)).transpose(1, 2)  # (B, ceil(L/2), D)
        new_last = self.pool(last.float().view(1, 1, -1)).view(-1).long()
        return y, new_last


class MSKT_Encoder(nn.Module):
    def __init__(self, d_model, n_heads, total_ex, total_cat, n_layers, dropout,
                 sparse, factor, use_distil, emb_path="", pretrain_dim=768, causal=True,
                 rasch=False, forget=False):
        super().__init__()
        self.total_ex, self.total_cat, self.emb_path = total_ex, total_cat, emb_path
        self.rasch = rasch and total_ex > 0 and total_cat > 0
        if self.rasch:   # mu_q (scalar difficulty) * d_c (concept variation), AKT/Rasch-style
            self.mu_q = Embedding(total_ex, 1)
            nn.init.zeros_(self.mu_q.weight)
            self.var_c = Embedding(total_cat, d_model)
        elif total_ex > 0:
            if emb_path == "":
                self.embd_ex = Embedding(total_ex, d_model)
            else:
                embs = pd.read_pickle(emb_path)
                self.exercise_embed = Embedding.from_pretrained(embs)
                self.linear = Linear(pretrain_dim, d_model)
        if total_cat > 0:
            self.emb_cat = Embedding(total_cat, d_model)
        self.layers = nn.ModuleList(
            [MSKT_Encoder_layer(d_model, n_heads, dropout, sparse, factor, causal, forget) for _ in range(n_layers)]
        )
        self.use_distil = use_distil
        if use_distil:
            self.distils = nn.ModuleList([CausalDistilLayer(d_model, dropout) for _ in range(n_layers - 1)])
        self.ln_out = nn.LayerNorm(d_model)
        self.drop = Dropout(dropout)

    def embed(self, in_ex, in_cat, in_pos):
        out = in_pos
        if self.rasch:
            return self.drop(out + self.emb_cat(in_cat) + self.mu_q(in_ex) * self.var_c(in_cat))
        if self.total_ex > 0:
            ex = self.embd_ex(in_ex) if self.emb_path == "" else self.linear(self.exercise_embed(in_ex))
            out = out + ex
        if self.total_cat > 0:
            out = out + self.emb_cat(in_cat)
        return self.drop(out)

    def forward(self, in_ex, in_cat, in_pos, times=None):
        L = in_pos.shape[1]
        x = self.embed(in_ex, in_cat, in_pos)
        last = torch.arange(L, device=x.device)
        mems, lasts = [], []
        full_res = None
        for i, layer in enumerate(self.layers):
            x = layer(x, last, times)
            if i == 0:
                full_res = x  # full-resolution encoder output (length L)
            if self.use_distil:
                mems.append(x)
                lasts.append(last)
                if i < len(self.layers) - 1:
                    x, last = self.distils[i](x, last)
        if self.use_distil:
            # multi-scale memory: outputs at L, L/2, L/4, ... (like Informer's
            # encoder stack). The full-resolution part lets the decoder at step t
            # always see the current question q_t.
            memory = self.ln_out(torch.cat(mems, dim=1))
            mem_last = torch.cat(lasts)
        else:
            memory = self.ln_out(x)
            mem_last = last
            full_res = x
        return memory, mem_last, self.ln_out(full_res)


# --------------------------------------------------------------------------- #
# Decoder                                                                      #
# --------------------------------------------------------------------------- #
class MSKT_Decoder_layer(nn.Module):
    """Sparse self-attention (windowed) -> multi-head cross-attention -> FFN."""

    def __init__(self, d_model, n_heads, dropout, sparse, factor, forget=False):
        super().__init__()
        self.self_attn = SparseMultiheadAttention(d_model, n_heads, dropout, sparse, factor, forget=forget)
        self.cross_attn = SparseMultiheadAttention(d_model, n_heads, dropout, sparse=False, forget=forget)
        self.ffn = transformer_FFN(d_model, dropout)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ln3 = nn.LayerNorm(d_model)
        self.drop1 = Dropout(dropout)
        self.drop2 = Dropout(dropout)
        self.drop3 = Dropout(dropout)

    def forward(self, x, memory, self_mask, cross_mask, self_gap=None, cross_gap=None):
        h = self.ln1(x)
        x = x + self.drop1(self.self_attn(h, h, h, self_mask, self_gap))
        h = self.ln2(x)
        x = x + self.drop2(self.cross_attn(h, memory, memory, cross_mask, cross_gap))
        x = x + self.drop3(self.ffn(self.ln3(x)))
        return x


# --------------------------------------------------------------------------- #
# MSKT-DF+: AKT-style knowledge encoder + knowledge retriever                  #
# --------------------------------------------------------------------------- #
class AttnBlock(nn.Module):
    """Pre-norm block: x + Drop(Attn(LN(q), LN(k), v));  x + Drop(FFN(LN(x)))."""

    def __init__(self, d_model, n_heads, dropout, forget=False):
        super().__init__()
        self.attn = SparseMultiheadAttention(d_model, n_heads, dropout, sparse=False, forget=forget)
        self.ffn = transformer_FFN(d_model, dropout)
        self.ln_q = nn.LayerNorm(d_model)
        self.ln_v = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.drop1 = Dropout(dropout)
        self.drop2 = Dropout(dropout)

    def forward(self, x, kq, v, mask, gap=None, row_keep=None):
        h = self.ln_q(kq)
        a = self.attn(h if x is kq else self.ln_q(x), h, self.ln_v(v), mask, gap)
        if row_keep is not None:      # rows that may see no key at all get no update
            a = a * row_keep
        x = x + self.drop1(a)
        x = x + self.drop2(self.ffn(self.ln2(x)))
        return x


class KnowledgeRetriever(nn.Module):
    """AKT/simpleKT idea: the prediction for question q_t retrieves past interactions (q_j, r_j), j < t,
    weighted by how similar q_j is to q_t (plus forgetting decay)."""

    def __init__(self, d_model, n_heads, dropout, n_blocks=1, forget=False):
        super().__init__()
        self.know_enc = nn.ModuleList([AttnBlock(d_model, n_heads, dropout, forget) for _ in range(n_blocks)])
        self.retr = AttnBlock(d_model, n_heads, dropout, forget)
        self.ln_out = nn.LayerNorm(d_model)

    def forward(self, q_state, inter, times=None):
        L = q_state.shape[1]
        t = torch.arange(L, device=q_state.device)
        gap = step_gap(t, t, times) if self.retr.attn.forget else None
        self_mask = coverage_mask(t, t)                 # interaction j sees interactions <= j
        y = inter
        for blk in self.know_enc:
            y = blk(y, y, y, self_mask, gap)
        # retriever: question t sees interactions j < t only. Row 0 has no visible key: give it key 0 to
        # keep softmax finite and zero its update (row_keep), so r_0 never reaches step 0.
        ret_mask = self_mask | torch.eye(L, dtype=torch.bool, device=q_state.device)
        ret_mask[0, 0] = False
        keep = (t > 0).float().view(1, L, 1)
        x = torch.zeros_like(q_state)
        h = self.retr.ln_q(q_state)
        a = self.retr.attn(h, h, self.retr.ln_v(y), ret_mask, gap) * keep
        x = x + self.retr.drop1(a)
        x = x + self.retr.drop2(self.retr.ffn(self.retr.ln2(x)))
        return self.ln_out(x)


# --------------------------------------------------------------------------- #
# MSKT                                                                         #
# --------------------------------------------------------------------------- #
class MSKT(nn.Module):
    def __init__(self, num_q, num_c, seq_len, emb_size, num_attn_heads, dropout,
                 n_enc_blocks=3, n_dec_blocks=2, emb_type="qid", emb_path="", pretrain_dim=768,
                 sparse_factor=5, decoder_window=20,
                 use_sparse_attn=1, use_generative_decoder=1, use_distil=1,
                 enc_causal=1, cross_causal=1, use_rasch=0, use_forget=0, use_gate=0, use_time=1,
                 use_retriever=0, use_mlp_head=0, n_ret_blocks=1, **kwargs):
        super().__init__()
        print(f"num_q: {num_q}, num_c: {num_c}")
        assert not (num_q == 0 and num_c == 0)
        self.num_q = num_q
        self.num_c = num_c
        self.model_name = "mskt"
        self.emb_type = emb_type
        self.seq_len = seq_len
        self.use_sparse_attn = bool(int(use_sparse_attn))
        self.use_generative_decoder = bool(int(use_generative_decoder))
        self.decoder_window = int(decoder_window) if self.use_generative_decoder else None
        use_distil = bool(int(use_distil))
        self.enc_causal = bool(int(enc_causal))
        self.cross_causal = bool(int(cross_causal))
        self.use_rasch = bool(int(use_rasch))
        self.use_forget = bool(int(use_forget))
        self.use_gate = bool(int(use_gate))
        self.use_time = bool(int(use_time))
        self._time_msg = False
        print(f"MSKT-DF flags: rasch={self.use_rasch} forget={self.use_forget} gate={self.use_gate} time={self.use_time}")

        self.embd_pos = Embedding(seq_len, emb_size)
        self.encoder = MSKT_Encoder(emb_size, num_attn_heads, num_q, num_c, int(n_enc_blocks), dropout,
                                    self.use_sparse_attn, sparse_factor, use_distil,
                                    emb_path=emb_path, pretrain_dim=pretrain_dim, causal=self.enc_causal,
                                    rasch=self.use_rasch, forget=self.use_forget)
        # response vocabulary: 0 = wrong, 1 = correct, 2 = start token
        self.embd_res = Embedding(3, emb_size)
        if self.use_rasch and num_c > 0:
            # interaction (c, r) of the PREVIOUS step; index 2 * num_c = start token
            self.embd_inter = Embedding(2 * num_c + 1, emb_size)
            if num_q > 0:
                self.mu_q_dec = Embedding(num_q, 1)
                nn.init.zeros_(self.mu_q_dec.weight)
                self.var_inter = Embedding(2 * num_c + 1, emb_size)
        self.decoder = nn.ModuleList(
            [MSKT_Decoder_layer(emb_size, num_attn_heads, dropout, self.use_sparse_attn, sparse_factor,
                                forget=self.use_forget)
             for _ in range(int(n_dec_blocks))]
        )
        if self.use_gate:
            self.gate = Linear(2 * emb_size, emb_size)
        self.ln_dec = nn.LayerNorm(emb_size)
        self.dropout = Dropout(dropout)
        self.out = Linear(emb_size, 1)  # fully connected prediction layer
        # ---- MSKT-DF+ (AKT / simpleKT features) ----
        self.use_retriever = bool(int(use_retriever))
        self.use_mlp_head = bool(int(use_mlp_head))
        print(f"MSKT-DF+ flags: retriever={self.use_retriever} (blocks={int(n_ret_blocks)}) mlp_head={self.use_mlp_head}")
        if self.use_retriever:
            n_tok = num_c if num_c > 0 else num_q
            self.ret_inter = Embedding(2 * n_tok + 1, emb_size)
            self.ret_rasch = self.use_rasch and num_q > 0 and num_c > 0 and getattr(self.encoder, "rasch", False)
            if self.ret_rasch:
                self.ret_var = Embedding(2 * n_tok + 1, emb_size)
            self.retriever = KnowledgeRetriever(emb_size, num_attn_heads, dropout, int(n_ret_blocks),
                                                forget=self.use_forget)
        if self.use_mlp_head:
            n_in = emb_size * (3 if self.use_retriever else 2)
            self.out = nn.Sequential(Linear(n_in, 512), nn.ReLU(), Dropout(dropout),
                                     Linear(512, 256), nn.ReLU(), Dropout(dropout), Linear(256, 1))

    def forward(self, in_ex, in_cat, in_res, qtest=False, times=None):
        """
        in_ex : (B, L)   question ids   q_0 .. q_{L-1}
        in_cat: (B, L)   concept ids    c_0 .. c_{L-1}
        in_res: (B, L-1) responses      r_0 .. r_{L-2}
        returns p: (B, L), p[:, t] = P(r_t = 1 | q_<=t, r_<t)
        (pykt drops column 0 and scores p[:, 1:] against r_1 .. r_{L-1})
        """
        L = in_ex.shape[1] if self.num_q > 0 else in_cat.shape[1]
        in_pos = self.embd_pos(pos_encode(L))

        if not (self.use_forget and self.use_time) or times is None or times.numel() == 0:
            times = None
        elif not self._time_msg:
            print("MSKT-DF: forgetting uses timestamps (minutes)"); self._time_msg = True
        memory, mem_last, enc_q = self.encoder(in_ex, in_cat, in_pos, times)

        start = torch.full((in_res.shape[0], 1), 2, dtype=in_res.dtype, device=in_res.device)
        r = torch.cat((start, in_res), dim=-1)  # (B, L): position t holds r_{t-1}
        x = self.embd_res(r) + in_pos
        if self.use_rasch and self.num_c > 0:
            start_i = torch.full_like(start, 2 * self.num_c)
            inter = torch.cat((start_i, in_cat[:, :-1].long() * 2 + in_res.long()), dim=-1)  # (c_{t-1}, r_{t-1})
            x = x + self.embd_inter(inter)
            if self.num_q > 0:
                q_prev = torch.cat((torch.zeros_like(start), in_ex[:, :-1].long()), dim=-1)
                mu = self.mu_q_dec(q_prev) * (inter != 2 * self.num_c).unsqueeze(-1).float()
                x = x + mu * self.var_inter(inter)
        x = self.dropout(x)

        t = torch.arange(L, device=x.device)
        self_mask = coverage_mask(t, t, window=self.decoder_window)
        if self.cross_causal:
            cross_mask = coverage_mask(t, mem_last)
        else:   # PAPER-LITERAL VARIANT: cross-attention to ALL encoder positions (future questions)
            cross_mask = torch.zeros(L, len(mem_last), dtype=torch.bool, device=x.device)
        self_gap = cross_gap = None
        if self.use_forget:
            self_gap = step_gap(t, t, times)
            cross_gap = step_gap(t, mem_last, times)
        for layer in self.decoder:
            x = layer(x, memory, self_mask, cross_mask, self_gap, cross_gap)
        dec = self.ln_dec(x)

        # knowledge state = product of decoder output and encoder output (Fig. 2)
        if self.use_gate:   # gated fusion (MSKT-DF)
            g = torch.sigmoid(self.gate(torch.cat((dec, enc_q), dim=-1)))
            ks = g * dec + (1 - g) * (dec * enc_q)
        else:
            ks = dec * enc_q
        if self.use_retriever:
            tok = in_cat if self.num_c > 0 else in_ex
            r_full = torch.cat((in_res.long(), torch.zeros_like(in_res[:, :1]).long()), dim=-1)  # r_{L-1} unknown -> 0 (never visible)
            inter_ids = tok.long() * 2 + r_full                                                # (c_j, r_j)
            inter = self.ret_inter(inter_ids) + in_pos
            if self.ret_rasch:
                inter = inter + self.encoder.mu_q(in_ex) * self.ret_var(inter_ids)
            retrieved = self.retriever(enc_q, self.dropout(inter), times)
        if self.use_mlp_head:
            parts = [ks, retrieved, enc_q] if self.use_retriever else [ks, enc_q]
            ks = torch.cat(parts, dim=-1)
        elif self.use_retriever:
            ks = ks + retrieved
        res = torch.sigmoid(self.out(self.dropout(ks))).squeeze(-1)
        if not qtest:
            return res
        return res, ks


# --------------------------------------------------------------------------- #
# Sanity check: changing the future must not change past predictions          #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def leakage_check(model=None, L=60, B=4, num_q=100, num_c=10, verbose=True, with_times=False, **flags):
    if model is None:
        model = MSKT(num_q, num_c, L, 64, 4, 0.0, n_enc_blocks=3, n_dec_blocks=2,
                     decoder_window=10, **flags).to(device)
    model.eval()
    q = torch.randint(0, num_q, (B, L), device=device)
    c = torch.randint(0, num_c, (B, L), device=device)
    r = torch.randint(0, 2, (B, L - 1), device=device)
    tm = None
    if with_times:
        tm = torch.cumsum(torch.randint(1000, 10 ** 7, (B, L), device=device), dim=1) + 1_300_000_000_000
    base = model(q, c, r, times=tm)
    worst = 0.0
    for t in range(1, L - 1):
        q2, c2, r2 = q.clone(), c.clone(), r.clone()
        q2[:, t + 1:] = torch.randint(0, num_q, (B, L - t - 1), device=device)
        c2[:, t + 1:] = torch.randint(0, num_c, (B, L - t - 1), device=device)
        r2[:, t:] = 1 - r2[:, t:]  # flip r_t .. (never visible at step <= t)
        tm2 = None
        if tm is not None:
            tm2 = tm.clone()
            tm2[:, t + 1:] += torch.randint(1, 10 ** 8, (B, 1), device=device)   # change future gaps
        p = model(q2, c2, r2, times=tm2)
        worst = max(worst, (p[:, : t + 1] - base[:, : t + 1]).abs().max().item())
    if verbose:
        print(f"max change in past predictions after editing the future: {worst:.2e}")
    return worst