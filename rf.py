import os
import torch
import numpy as np
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import make_grid
from tqdm import tqdm

from dit import DiT_Llama

class RF:
    def __init__(self, model, ln=True):
        self.model = model
        self.ln = ln # # ln=True 代表使用 Logit-Normal 分布来抽时间 t

    def forward(self, x, cond):
        b = x.size(0)
        if self.ln:
            nt = torch.randn((b,)).to(x.device) 
            t = torch.sigmoid(nt) # 1/(1+exp(-nt))，将 nt 转换为 (0, 1) 之间的 t
        else:
            t = torch.rand((b,)).to(x.device)
            
        texp = t.view([b, *([1] * len(x.shape[1:]))]) # 对齐 shape
        z1 = torch.randn_like(x) # z1 为纯噪分布
        zt = (1 - texp) * x + texp * z1 # zt 的表达式
        
        vtheta = self.model(zt, t, cond) # 推理得到的 速度v
        # 速度的 mse
        batchwise_mse = ((z1 - x - vtheta) ** 2).mean(dim=list(range(1, len(x.shape))))
        # 顺手存一下 损失
        tlist = batchwise_mse.detach().cpu().reshape(-1).tolist()
        ttloss = [(tv, tloss) for tv, tloss in zip(t, tlist)]
        return batchwise_mse.mean(), ttloss

    @torch.no_grad()
    def sample(self, z, cond, null_cond=None, sample_steps=50, cfg=2.0):
        b = z.size(0)
        dt = 1.0 / sample_steps
        dt = torch.tensor([dt] * b).to(z.device).view([b, *([1] * len(z.shape[1:]))])
        images = [z]
        # 推理采样了
        for i in range(sample_steps, 0, -1):
            t = i / sample_steps
            t = torch.tensor([t] * b).to(z.device)

            vc = self.model(z, t, cond)
            if null_cond is not None:
                vu = self.model(z, t, null_cond)
                vc = vu + cfg * (vc - vu)

            z = z - dt * vc
            images.append(z)
        return images
    
    @torch.no_grad()
    def sample_heun(self, z, cond, null_cond=None, sample_steps=50, cfg=2.0):
        b = z.size(0)
        dt_val = 1.0 / sample_steps
        dt = torch.tensor([dt_val] * b).to(z.device).view([b, *([1] * len(z.shape[1:]))]) #对齐 shape
        images = [z]

        def get_v(z_in, t_val):
            t_tensor = torch.tensor([t_val] * b, dtype=torch.float32).to(z.device)
            vc = self.model(z_in, t_tensor, cond)
            if null_cond is not None:
                vu = self.model(z_in, t_tensor, null_cond)
                vc = vu + cfg * (vc - vu)
            return vc

        for i in range(sample_steps, 0, -1):
            t_current = i / sample_steps
            t_next = (i - 1) / sample_steps # 下一步的时间点

            # 算当前斜率，假装走一步
            k1 = get_v(z, t_current)
            z_euler = z - dt * k1
            
            # 如果是最后一步 ，直接用 Euler 结果即可
            if i == 1:
                z = z_euler
            else:
                # 未来的斜率
                k2 = get_v(z_euler, t_next)
                # 取两次斜率的平均值，正式走一步
                z = z - dt * (k1 + k2) / 2.0
            images.append(z)
        return images
    
    @torch.no_grad()
    def sample_rk4(self, z, cond, null_cond=None, sample_steps=50, cfg=2.0):
        b = z.size(0)
        dt_val = 1.0 / sample_steps
        dt = torch.tensor([dt_val] * b).to(z.device).view([b, *([1] * len(z.shape[1:]))])
        images = [z]

        def get_v(z_in, t_val):
            t_tensor = torch.tensor([t_val] * b, dtype=torch.float32).to(z.device)
            vc = self.model(z_in, t_tensor, cond)
            if null_cond is not None:
                vu = self.model(z_in, t_tensor, null_cond)
                vc = vu + cfg * (vc - vu)
            return vc

        for i in range(sample_steps, 0, -1):
            t = i / sample_steps
            t_half = t - dt_val / 2.0  # 时间的中点
            t_next = t - dt_val        # 时间的终点
            k1 = get_v(z, t)
            k2 = get_v(z - (dt / 2.0) * k1, t_half)
            k3 = get_v(z - (dt / 2.0) * k2, t_half)
            k4 = get_v(z - dt * k3, t_next)
            z = z - (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            images.append(z)
            
        return images

if __name__ == "__main__":
    os.makedirs("contents", exist_ok=True)

    # CIFAR-10 configurations
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.RandomCrop(32),
            transforms.RandomHorizontalFlip(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )
    channels = 3
    
    # Init DiT Model for CIFAR (approx 13M params)
    model = DiT_Llama(
        channels, 32, dim=256, n_layers=10, n_heads=8, num_classes=10
    ).cuda()

    model_size = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Number of parameters: {model_size}, {model_size / 1e6:.2f}M")

    rf = RF(model)
    optimizer = optim.Adam(model.parameters(), lr=5e-4)

    # Load CIFAR-10 Dataset
    cifar_dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
    # Increased batch_size to 64 for faster training on single GPU
    dataloader = DataLoader(cifar_dataset, batch_size=4, shuffle=True, drop_last=True)

    # Training Loop
    for epoch in range(100):
        lossbin = {i: 0 for i in range(10)}
        losscnt = {i: 1e-6 for i in range(10)}
        
        for i, (x, c) in tqdm(enumerate(dataloader)):
            x, c = x.cuda(), c.cuda()
            optimizer.zero_grad()
            loss, blsct = rf.forward(x, c)
            loss.backward()
            optimizer.step()

            # Count based on t
            for t, l in blsct:
                lossbin[int(t * 10)] += l
                losscnt[int(t * 10)] += 1

        # Log
        for i in range(10):
            print(f"Epoch: {epoch}, {i} range loss: {lossbin[i] / losscnt[i]:.4f}")

        # Evaluation & Sampling
        rf.model.eval()
        with torch.no_grad():
            cond = torch.arange(0, 16).cuda() % 10
            uncond = torch.ones_like(cond) * 10

            init_noise = torch.randn(16, channels, 32, 32).cuda()
            images = rf.sample(init_noise, cond, uncond)
            
            # Sequence to GIF
            gif = []
            for image in images:
                image = image * 0.5 + 0.5 # unnormalize
                image = image.clamp(0, 1)
                x_as_image = make_grid(image.float(), nrow=4)
                img = x_as_image.permute(1, 2, 0).cpu().numpy()
                img = (img * 255).astype(np.uint8)
                gif.append(Image.fromarray(img))

            gif[0].save(
                f"contents/sample_{epoch}.gif",
                save_all=True,
                append_images=gif[1:],
                duration=100,
                loop=0,
            )
            last_img = gif[-1]
            last_img.save(f"contents/sample_{epoch}_last.png")

        rf.model.train()