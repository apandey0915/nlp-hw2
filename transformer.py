# transformer.py

import math
import torch
import torch.nn as nn
import numpy as np
import random
from torch import optim
import matplotlib.pyplot as plt
from typing import List
from utils import *


# Wraps an example: stores the raw input string (input), the indexed form of the string (input_indexed),
# a tensorized version of that (input_tensor), the raw outputs (output; a numpy array) and a tensorized version
# of it (output_tensor).
# Per the task definition, the outputs are 0, 1, or 2 based on whether the character occurs 0, 1, or 2 or more
# times previously in the input sequence (not counting the current occurrence).
class LetterCountingExample(object):
    def __init__(self, input: str, output: np.array, vocab_index: Indexer):
        self.input = input
        self.input_indexed = np.array([vocab_index.index_of(ci) for ci in input])
        self.input_tensor = torch.LongTensor(self.input_indexed)
        self.output = output
        self.output_tensor = torch.LongTensor(self.output)


# Should contain your overall Transformer implementation. You will want to use Transformer layer to implement
# a single layer of the Transformer; this Module will take the raw words as input and do all of the steps necessary
# to return distributions over the labels (0, 1, or 2).
class Transformer(nn.Module):
    def __init__(self, vocab_size, num_positions, d_model, d_internal, num_classes, num_layers, causal=False):
        """
        :param vocab_size: vocabulary size of the embedding layer
        :param num_positions: max sequence length that will be fed to the model; should be 20
        :param d_model: see TransformerLayer
        :param d_internal: see TransformerLayer
        :param num_classes: number of classes predicted at the output layer; should be 3
        :param num_layers: number of TransformerLayers to use; can be whatever you want
        """
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.pos = PositionalEncoding(d_model, num_positions=num_positions, batched=False)
        self.layers = nn.ModuleList([
            TransformerLayer(d_model, d_internal, causal=causal, dropout=0.1, num_positions=num_positions) 
            for _ in range(num_layers)
        ])
        self.classifier = nn.Linear(d_model, num_classes)  # per-position logits
        self.causal = causal

    def forward(self, indices):
        """
        :param indices: list of input indices
        :return: A tuple of the softmax log probabilities (should be a 20x3 matrix) and a list of the attention
        maps you use in your layers (can be variable length, but each should be a 20x20 matrix)
        """
        x = self.emb(indices)
        x = self.pos(x)
        
        attn_maps = []
        for layer in self.layers:
            x, attn = layer(x)
            attn_maps.append(attn)
            
        logits = self.classifier(x)
        log_probs = torch.log_softmax(logits, dim=-1)
        return log_probs, attn_maps


# Your implementation of the Transformer layer goes here. It should take vectors and return the same number of vectors
# of the same length, applying self-attention, the feedforward layer, etc.
class TransformerLayer(nn.Module):
    def __init__(self, d_model, d_internal, causal=False, dropout=0.1, num_positions=20):
        """
        :param d_model: The dimension of the inputs and outputs of the layer (note that the inputs and outputs
        have to be the same size for the residual connection to work)
        :param d_internal: The "internal" dimension used in the self-attention computation. Your keys and queries
        should both be of this length.
        """
        super().__init__()
        self.causal = causal
        self.scale = 1.0 / math.sqrt(d_internal)
        
        self.W_q = nn.Linear(d_model, d_internal, bias=False)
        self.W_k = nn.Linear(d_model, d_internal, bias=False)
        self.W_v = nn.Linear(d_model, d_internal, bias=False)
        self.W_o = nn.Linear(d_internal, d_model, bias=False)
        
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4*d_model),
            nn.ReLU(),
            nn.Linear(4*d_model, d_model),
        )
        
        # add norms and dropout 
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        
        mask = torch.triu(torch.ones(num_positions, num_positions), diagonal=1).bool()
        self.register_buffer("causal_mask_full", mask, persistent=False)

    def forward(self, input_vecs):
        x_norm = self.ln1(input_vecs)
        Q = self.W_q(x_norm)
        K = self.W_k(x_norm)
        V = self.W_v(x_norm)
        
        S = input_vecs.shape[0]
        scores = (Q @ K.transpose(0, 1)) / np.sqrt(K.shape[-1]) * self.scale
        
        if self.causal:
            scores = scores.masked_fill(self.causal_mask_full[:S, :S].to(scores.device), float('-inf'))
        
        attn = torch.softmax(scores, dim=-1)  # row-normalized; rows sum to 1
        out = self.W_o(attn @ V)
        x = input_vecs + self.drop(out)
        
        # pre-norm FFN
        ff = self.ffn(self.ln2(x))
        out = x + self.drop(ff)
        return out, attn


# Implementation of positional encoding that you can use in your network
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, num_positions: int=20, batched=False):
        """
        :param d_model: dimensionality of the embedding layer to your model; since the position encodings are being
        added to character encodings, these need to match (and will match the dimension of the subsequent Transformer
        layer inputs/outputs)
        :param num_positions: the number of positions that need to be encoded; the maximum sequence length this
        module will see
        :param batched: True if you are using batching, False otherwise
        """
        super().__init__()
        # Dict size
        self.emb = nn.Embedding(num_positions, d_model)
        self.batched = batched

    def forward(self, x):
        """
        :param x: If using batching, should be [batch size, seq len, embedding dim]. Otherwise, [seq len, embedding dim]
        :return: a tensor of the same size with positional embeddings added in
        """
        # Second-to-last dimension will always be sequence length
        input_size = x.shape[-2]
        indices_to_embed = torch.tensor(np.asarray(range(0, input_size))).type(torch.LongTensor)
        if self.batched:
            # Use unsqueeze to form a [1, seq len, embedding dim] tensor -- broadcasting will ensure that this
            # gets added correctly across the batch
            emb_unsq = self.emb(indices_to_embed).unsqueeze(0)
            return x + emb_unsq
        else:
            return x + self.emb(indices_to_embed)


def train_classifier(args, train, dev):
    # for reproducibility
    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    
    # hyperparams 
    d_model = 96
    d_internal = 64
    num_layers = 4  
    num_classes = 3
    num_positions = 20
    vocab_size = 27

    # The following code DOES WORK NOW :D (running on hopes and prayers)
    model = Transformer(vocab_size, num_positions, d_model, d_internal, num_classes, num_layers)
    model.causal = (getattr(args, "task", "BEFORE") == "BEFORE")
    
    for layer in model.layers:
        layer.causal = model.causal
        
    optimizer = optim.Adam(model.parameters(), lr=5e-4)
    loss_fcn = nn.NLLLoss()

    num_epochs = 10
    target_acc = 0.991 if getattr(args, "task", "BEFORE") == "BEFORE" else 0.981
    patience = 2
    best_loss = float('inf')
    no_improve = 0
    
    model.train()
    for t in range(num_epochs):
        loss_this_epoch = 0.0
        ex_idxs = list(range(len(train))) # cleaner line 
        random.shuffle(ex_idxs)
        
        for ex_idx in ex_idxs:
            ex = train[ex_idx]
            log_probs, _ = model(ex.input_tensor)
            loss = loss_fcn(log_probs, ex.output_tensor)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_this_epoch += loss.item()
        print(f"Epoch {t+1}/{num_epochs} - loss: {loss_this_epoch:.4f}")
        
        # Dev slice accuracy
        model.eval()
        with torch.no_grad():
            correct, total = 0, 0
            for ex in dev[:200]:
                lp, _ = model(ex.input_tensor)
                preds = torch.argmax(lp, dim=1)
                correct += int((preds == ex.output_tensor).sum().item())
                total += len(ex.output_tensor)
        acc = correct / max(total, 1)
        print(f"  Dev slice acc: {acc:.3f}")
        model.train()
        
        # stop if we already exceed the target (hopefully this makes it quicker)
        if acc >= target_acc:
            print(f"Early stop: reached target dev slice acc {target_acc:.3f}")
            break

        # or stop on loss plateau (safety)
        if loss_this_epoch < best_loss - 1e-3:
            best_loss = loss_this_epoch
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print("Early stop: loss plateau")
                break
        
    model.eval()
    return model


####################################
# DO NOT MODIFY IN YOUR SUBMISSION #
####################################
def decode(model: Transformer, dev_examples: List[LetterCountingExample], do_print=False, do_plot_attn=False, do_attention_normalization_test=False):
    """
    Decodes the given dataset, does plotting and printing of examples, and prints the final accuracy.
    :param model: your Transformer that returns log probabilities at each position in the input
    :param dev_examples: the list of LetterCountingExample
    :param do_print: True if you want to print the input/gold/predictions for the examples, false otherwise
    :param do_plot_attn: True if you want to write out plots for each example, false otherwise
    :return:
    """
    num_correct = 0
    num_total = 0
    if len(dev_examples) > 100:
        print("Decoding on a large number of examples (%i); not printing or plotting" % len(dev_examples))
        do_print = False
        do_plot_attn = False
        do_attention_normalization_test = False
    for i in range(0, len(dev_examples)):
        ex = dev_examples[i]
        (log_probs, attn_maps) = model.forward(ex.input_tensor)
        predictions = np.argmax(log_probs.detach().numpy(), axis=1)
        if do_print:
            print("INPUT %i: %s" % (i, ex.input))
            print("GOLD %i: %s" % (i, repr(ex.output.astype(dtype=int))))
            print("PRED %i: %s" % (i, repr(predictions)))
        if do_plot_attn:
            for j in range(0, len(attn_maps)):
                attn_map = attn_maps[j]
                fig, ax = plt.subplots()
                im = ax.imshow(attn_map.detach().numpy(), cmap='hot', interpolation='nearest')
                ax.set_xticks(np.arange(len(ex.input)), labels=ex.input)
                ax.set_yticks(np.arange(len(ex.input)), labels=ex.input)
                ax.xaxis.tick_top()
                # plt.show()
                plt.savefig("plots/%i_attns%i.png" % (i, j))
        if do_attention_normalization_test:
            normalizes = attention_normalization_test(attn_maps)
            print("%s normalization test on attention maps" % ("Passed" if normalizes else "Failed"))
        acc = sum([predictions[i] == ex.output[i] for i in range(0, len(predictions))])
        num_correct += acc
        num_total += len(predictions)
    print("Accuracy: %i / %i = %f" % (num_correct, num_total, float(num_correct) / num_total))


def attention_normalization_test(attn_maps):
    """
    Tests that the attention maps sum to one over rows
    :param attn_maps: the list of attention maps
    :return:
    """
    for attn_map in attn_maps:
        total_prob_over_rows = torch.sum(attn_map, dim=1)
        if torch.any(total_prob_over_rows < 0.99).item() or torch.any(total_prob_over_rows > 1.01).item():
            print("Failed normalization test: probabilities not sum to 1.0 over rows")
            print("Total probability over rows:", total_prob_over_rows)
            return False
    return True
