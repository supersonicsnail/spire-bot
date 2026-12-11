"""Check that PyTorch sees the GPU and time a small policy network on it.

The network is a stand-in for the real one: a 4-layer transformer over 48 state
tokens (d_model 192, about 2-3M parameters), with a 146-way action head, the
size planned for the Watcher bot.

Uses fp32: on this GTX 1660 Ti, fp16 autocast measured ~3x slower than fp32.
"""

import time

import torch
import torch.nn as nn

TOKENS, D, LAYERS, ACTIONS = 48, 192, 4, 146


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        layer = nn.TransformerEncoderLayer(D, 6, 4 * D, dropout=0.0, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, LAYERS)
        self.pi = nn.Linear(D, ACTIONS)
        self.v = nn.Linear(D, 1)

    def forward(self, x):
        h = self.body(x).mean(1)
        return self.pi(h), self.v(h)


def timed(fn, n):
    fn()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t) / n


def main():
    print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
    if not torch.cuda.is_available():
        return
    dev = torch.device("cuda")
    free, total = torch.cuda.mem_get_info()
    print(f"GPU: {torch.cuda.get_device_name()} | free {free / 2**30:.1f} of {total / 2**30:.1f} GiB")

    net = Policy().to(dev)
    print(f"params: {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M")
    opt = torch.optim.Adam(net.parameters(), 3e-4)

    net.eval()
    for batch in (256, 1024):
        x = torch.randn(batch, TOKENS, D, device=dev)
        with torch.inference_mode():
            s = timed(lambda: net(x), 20)
        print(f"inference fp32, batch {batch}: {batch / s:,.0f} states/s")

    net.train()
    x = torch.randn(256, TOKENS, D, device=dev)
    target = torch.randint(0, ACTIONS, (256,), device=dev)

    def train_step():
        logits, v = net(x)
        loss = nn.functional.cross_entropy(logits, target) + v.pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    s = timed(train_step, 20)
    print(f"training fp32, batch 256: {256 / s:,.0f} samples/s")
    print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
