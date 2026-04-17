import os
import torch
import numpy as np
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import make_grid
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter 

from dit_crossattn import DiT_Llama

class RF:
    def __init__(self, model, ln=True):
        self.model = model
        self.ln = ln

    def forward(self, x, cond):
        b = x.size(0)
        if self.ln:
            nt = torch.randn((b,)).to(x.device)
            t = torch.sigmoid(nt)
        else:
            t = torch.rand((b,)).to(x.device)
            
        texp = t.view([b, *([1] * len(x.shape[1:]))])
        z1 = torch.randn_like(x)
        zt = (1 - texp) * x + texp * z1
        vtheta = self.model(zt, t, cond)
        batchwise_mse = ((z1 - x - vtheta) ** 2).mean(dim=list(range(1, len(x.shape))))
        tlist = batchwise_mse.detach().cpu().reshape(-1).tolist()
        ttloss = [(tv, tloss) for tv, tloss in zip(t, tlist)]
        return batchwise_mse.mean(), ttloss

    @torch.no_grad()
    def sample(self, z, cond, null_cond=None, sample_steps=50, cfg=2.0):
        b = z.size(0)
        dt = 1.0 / sample_steps
        dt = torch.tensor([dt] * b).to(z.device).view([b, *([1] * len(z.shape[1:]))])
        images = [z]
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


if __name__ == "__main__":
    # 【新增】创建文件夹用于保存图片、日志和模型权重
    os.makedirs("contents", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    
    # 【新增】初始化 TensorBoard
    writer = SummaryWriter(log_dir="runs/cifar10_rf_experiment_v3")
    # CIFAR-10 configurations
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.RandomCrop(32),
        transforms.RandomHorizontalFlip(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    channels = 3
    
    # Init DiT Model
    model = DiT_Llama(
        channels, 32, dim=256, n_layers=10, n_heads=8, num_classes=10
    ).cuda()

    rf = RF(model)
    optimizer = optim.Adam(model.parameters(), lr=5e-4)

    cifar_dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
    dataloader = DataLoader(cifar_dataset, batch_size=16, shuffle=True, drop_last=True)

    global_step = 0 # 记录总步数，用于 TensorBoard 的 X 轴

    # Training Loop
    for epoch in range(100):
        lossbin = {i: 0 for i in range(10)}
        losscnt = {i: 1e-6 for i in range(10)}
        
        for i, (x, c) in tqdm(enumerate(dataloader), desc=f"Epoch {epoch}/100"):
            x, c = x.cuda(), c.cuda()
            optimizer.zero_grad()
            loss, blsct = rf.forward(x, c)
            loss.backward()
            optimizer.step()

            # 【新增】每步记录总体 Loss 到 TensorBoard
            writer.add_scalar("Training/Batch_Loss", loss.item(), global_step)
            global_step += 1

            for t, l in blsct:
                lossbin[int(t * 10)] += l
                losscnt[int(t * 10)] += 1

        # 【新增】每个 Epoch 结束，记录各个时间段 (t) 的平均 Loss
        for i in range(10):
            avg_bin_loss = lossbin[i] / losscnt[i]
            # print(f"Epoch: {epoch}, {i} range loss: {avg_bin_loss:.4f}")
            writer.add_scalar(f"Loss_by_Time_Range/t_0.{i}_to_0.{i+1}", avg_bin_loss, epoch)

        # 【新增】保存模型权重 (Checkpoint)
        latest_path = "checkpoints/rf_model_crossattn_latest.pth"
        torch.save(rf.model.state_dict(), latest_path)
        # 每逢 10 个 epoch 存一个永久备份，防止覆盖
        if (epoch + 1) % 10 == 0:
            torch.save(rf.model.state_dict(), f"checkpoints/rf_model_crossattn_epoch_{epoch+1}.pth")

        # Evaluation & Sampling
        rf.model.eval()
        with torch.no_grad():
            cond = torch.arange(0, 16).cuda() % 10
            uncond = torch.ones_like(cond) * 10

            init_noise = torch.randn(16, channels, 32, 32).cuda()
            images = rf.sample(init_noise, cond, uncond)
            
            gif = []
            for image in images:
                image = image * 0.5 + 0.5
                image = image.clamp(0, 1)
                x_as_image = make_grid(image.float(), nrow=4)
                img = x_as_image.permute(1, 2, 0).cpu().numpy()
                img = (img * 255).astype(np.uint8)
                gif.append(Image.fromarray(img))

            gif[0].save(f"contents/sample_crossattn_{epoch}.gif", save_all=True, append_images=gif[1:], duration=100, loop=0)
            last_img = gif[-1]
            last_img.save(f"contents/sample_crossattn_{epoch}_last.png")

        rf.model.train()

    writer.close() # 训练结束，关闭 TensorBoard 写入