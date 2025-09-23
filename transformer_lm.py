import math
import numpy as np
import torch
import torch.nn as nn
from torch import optim
from utils import Indexer


class LanguageModel(object):

    def get_next_char_log_probs(self, context) -> np.ndarray:
        """
        Returns a log probability distribution over the next characters given a context.
        The log should be base e

        NOTE: You should make sure you call model.eval() to determinize inference here (turns off dropout
        layers in TransformerEncoder).
        :param context: the string context that the LM conditions on
        :return: A numpy vector log P(y | context) where y ranges over the output vocabulary.
        """
        raise Exception("Only implemented in subclasses")


class UniformLanguageModel(LanguageModel):
    def __init__(self, voc_size):
        self.voc_size = voc_size

    def get_next_char_log_probs(self, context):
        return np.ones([self.voc_size]) * np.log(1.0/self.voc_size)


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model: int, max_len: int):
        super().__init__()
        self.pos = nn.Embedding(max_len, d_model)
    def forward(self, x):
        B, T, D = x.shape
        idx = torch.arange(T, device=x.device, dtype=torch.long)
        return x + self.pos(idx)[None, :, :]


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float, max_len: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.h = n_heads
        self.dk = d_model // n_heads
        self.scale = self.dk ** -0.5
        self.qkv = nn.Linear(d_model, 3*d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
        mask = torch.triu(torch.ones(max_len, max_len), diagonal=1).bool()
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x): 
        # x: [batch, time, d_model]
        B, T, D = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        def split(z):
            return z.view(B, T, self.h, self.dk).transpose(1, 2)
        q, k, v = map(split, (q, k, v))
        scores = (q @ k.transpose(-2, -1)) * self.scale
        scores = scores.masked_fill(self.causal_mask[:T, :T], float('-inf'))
        # Softmax over last dim (attention weights)
        attn = torch.softmax(scores, dim=-1)
        attn = self.drop(attn)
        z = attn @ v
        # Merge heads back: [batch, n_heads, time, d_head] -> [batch, time, d_model]
        z = z.transpose(1, 2).contiguous().view(B, T, D)
        return self.proj(z)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ff_mult: int, dropout: float, max_len: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, n_heads, dropout, max_len)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_mult*d_model),
            nn.ReLU(),
            nn.Linear(ff_mult*d_model, d_model),
            nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x): 
        x = x + self.drop(self.attn(self.ln1(x))) # MHSA + residual
        x = x + self.drop(self.ff(self.ln2(x))) # FFN + residual
        return x


class TransformerLM(nn.Module):
    def __init__(self, vocab_size: int, d_model=256, n_heads=4, n_layers=2, ff_mult=4, max_len=19, dropout=0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = PositionalEmbedding(d_model, max_len)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, ff_mult, dropout, max_len) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        x = self.tok(idx)
        x = self.pos(x)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x)
        logits = self.head(x)
        return logits
    

class NeuralLanguageModel(LanguageModel):
    """
    Exposes get_next_char_log_probs(context)->np.ndarray (size vocab).
    """
    def __init__(self, net: TransformerLM, vocab_index: Indexer, device: torch.device):
        self.net = net.to(device)
        self.net.eval()
        self.vocab_index = vocab_index
        self.V = len(vocab_index)
        self.device = device
        self.max_len = net.max_len
        self.pad_idx = vocab_index.index_of(' ')

    @torch.no_grad()
    def get_next_char_log_probs(self, context) -> np.ndarray:
        self.net.eval()

        # Convert context string to list of indices (truncate to max_len)
        ids = [self.vocab_index.index_of(c) for c in context[-self.max_len:]]
        
        if len(ids) < self.max_len:
            ids = [self.pad_idx] * (self.max_len - len(ids)) + ids
        
        x = torch.tensor(ids, dtype=torch.long, device=self.device)[None, :]
        logits = self.net(x)[:, -1, :] # next-char logits at last position
        logp = torch.log_softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        
        return logp.tolist()


def train_lm(args, train_text, dev_text, vocab_index):
    """
    :param args: command-line args, passed through here for your convenience
    :param train_text: train text as a sequence of characters
    :param dev_text: dev text as a sequence of characters
    :param vocab_index: an Indexer of the character vocabulary (27 characters)
    :return: a NeuralLanguageModel instance trained on the given data
    """
    torch.manual_seed(0); np.random.seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    V = len(vocab_index)
    T = 19 # lm.py queries contexts up to 19 chars: text[max(0,i-19):i]
    B = 256 # batch size
    EPOCHS = 2 # was 3
    LR = 2e-3

    net = TransformerLM(vocab_size=V, d_model=256, n_heads=4, n_layers=2, ff_mult=4, max_len=T, dropout=0.1).to(device)
    opt = optim.AdamW(net.parameters(), lr=LR)
    loss_f = nn.CrossEntropyLoss()

    space_idx = vocab_index.index_of(' ')
    ids = [vocab_index.index_of(c) for c in train_text if vocab_index.index_of(c) != -1]

    def make_batch_arrays(ids_list):
        # For each position, create a context window of length T (pad left with space if needed)
        X, Y = [], []
        for i in range(len(ids_list)):
            start = max(0, i - T)
            ctx = ids_list[start:i]
            if len(ctx) < T:
                ctx = [space_idx] * (T - len(ctx)) + ctx
            X.append(ctx)
            Y.append(ids_list[i])
        return np.array(X, dtype=np.int64), np.array(Y, dtype=np.int64)

    Xtr, Ytr = make_batch_arrays(ids)

    net.train()
    N = len(Xtr)
    order = np.arange(N)
    for ep in range(1, EPOCHS+1):
        np.random.shuffle(order)
        total = 0.0
        for s in range(0, N, B):
            idx = order[s:s+B]
            xb = torch.from_numpy(Xtr[idx]).to(device)
            yb = torch.from_numpy(Ytr[idx]).to(device)
            # Forward pass: get logits for all positions
            logits = net(xb)
            logits_last = logits[:, -1, :]
            # Compute cross-entropy loss
            loss = loss_f(logits_last, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            total += float(loss.item()) * len(idx)
        print(f"[LM] epoch {ep}/{EPOCHS} | avg CE loss: {total/N:.4f}")

    net.eval()
    return NeuralLanguageModel(net, vocab_index, device)
