import os
import torch
import torch.nn.functional as F
import numpy as np
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import make_grid, save_image
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter 

from dit_concat import DiT_Llama_EdgeConcat

def get_edge_map(x):
    gray = 0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3]

    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=x.device, dtype=x.dtype).view(1, 1, 3, 3)
    ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], device=x.device, dtype=x.dtype).view(1, 1, 3, 3)
    
    gx = F.conv2d(gray, kx, padding=1)
    gy = F.conv2d(gray, ky, padding=1)
    edges = torch.sqrt(gx**2 + gy**2 + 1e-6)
    
    b = edges.size(0)
    edges_view = edges.view(b, -1)
    edges_max = edges_view.max(dim=1, keepdim=True)[0].view(b, 1, 1, 1)
    edges = edges / (edges_max + 1e-6)  # 映射到 [0, 1]
    edges = edges * 2.0 - 1.0           # 映射到 [-1, 1]
    
    return edges


class RF:
    def __init__(self, model, ln=True):
        self.model = model
        self.ln = ln

    def forward(self, x, c_img, class_cond):
        b = x.size(0)
        if self.ln:
            nt = torch.randn((b,)).to(x.device)
            t = torch.sigmoid(nt)
        else:
            t = torch.rand((b,)).to(x.device)
            
        texp = t.view([b, *([1] * len(x.shape[1:]))])
        z1 = torch.randn_like(x)
        zt = (1 - texp) * x + texp * z1
        
        vtheta = self.model(zt, c_img, t, class_cond)
        
        batchwise_mse = ((z1 - x - vtheta) ** 2).mean(dim=list(range(1, len(x.shape))))
        tlist = batchwise_mse.detach().cpu().reshape(-1).tolist()
        ttloss = [(tv, tloss) for tv, tloss in zip(t, tlist)]
        return batchwise_mse.mean(), ttloss

    @torch.no_grad()
    def sample(self, z, c_img, cond, null_cond=None, sample_steps=50, cfg=2.0):
        b = z.size(0)
        dt = 1.0 / sample_steps
        dt = torch.tensor([dt] * b).to(z.device).view([b, *([1] * len(z.shape[1:]))])
        images = [z]
        for i in range(sample_steps, 0, -1):
            t = i / sample_steps
            t = torch.tensor([t] * b).to(z.device)

            vc = self.model(z, c_img, t, cond)
            if null_cond is not None:
                vu = self.model(z, c_img, t, null_cond)
                vc = vu + cfg * (vc - vu)

            z = z - dt * vc
            images.append(z)
        return images


if __name__ == "__main__":
    os.makedirs("contents", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    
    writer = SummaryWriter(log_dir="runs/cifar10_rf_edge_experiment")
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.RandomCrop(32), 
        transforms.RandomHorizontalFlip(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    model = DiT_Llama_EdgeConcat(
        in_channels=3, cond_channels=1, input_size=32, patch_size=2, 
        dim=256, n_layers=10, n_heads=8, num_classes=10
    ).cuda()

    rf = RF(model)
    optimizer = optim.Adam(model.parameters(), lr=5e-4)

    cifar_dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
    dataloader = DataLoader(cifar_dataset, batch_size=64, shuffle=True, drop_last=True) # 扩大了一点BatchSize

    global_step = 0
    
    fixed_x, fixed_c = next(iter(dataloader))
    fixed_x, fixed_c = fixed_x[:16].cuda(), fixed_c[:16].cuda()
    fixed_c_img = get_edge_map(fixed_x)
    
    # 保存真实图片和其对应的边缘图，供你参考
    save_image(fixed_x * 0.5 + 0.5, "contents/00_reference_real_images.png", nrow=4)
    save_image(fixed_c_img * 0.5 + 0.5, "contents/00_reference_edge_maps.png", nrow=4)

    # Training Loop
    for epoch in range(100):
        lossbin = {i: 0 for i in range(10)}
        losscnt = {i: 1e-6 for i in range(10)}
        
        for i, (x, c) in tqdm(enumerate(dataloader), desc=f"Epoch {epoch}/100"):
            x, c = x.cuda(), c.cuda()
            c_img = get_edge_map(x)
            optimizer.zero_grad()
            loss, blsct = rf.forward(x, c_img, c)
            loss.backward()
            optimizer.step()

            writer.add_scalar("Training/Batch_Loss", loss.item(), global_step)
            global_step += 1

            for t, l in blsct:
                lossbin[int(t * 10)] += l
                losscnt[int(t * 10)] += 1

        for i in range(10):
            avg_bin_loss = lossbin[i] / losscnt[i]
            writer.add_scalar(f"Loss_by_Time_Range/t_0.{i}_to_0.{i+1}", avg_bin_loss, epoch)

        latest_path = "checkpoints/rf_model_concat_latest.pth"
        torch.save(rf.model.state_dict(), latest_path)
        if (epoch + 1) % 10 == 0:
            torch.save(rf.model.state_dict(), f"checkpoints/rf_model_concat_epoch_{epoch+1}.pth")

        # Evaluation & Sampling
        rf.model.eval()
        with torch.no_grad():
            cond = fixed_c
            uncond = torch.ones_like(cond) * 10 # 10是之前代码里默认的 Null Class

            # 起始全是随机纯噪声
            init_noise = torch.randn(16, 3, 32, 32).cuda()
            
            # 送入固定的边缘图 fixed_c_img
            images = rf.sample(init_noise, fixed_c_img, cond, uncond, sample_steps=50, cfg=3.0)
            
            gif = []
            for image in images:
                image = image * 0.5 + 0.5
                image = image.clamp(0, 1)
                x_as_image = make_grid(image.float(), nrow=4)
                img = x_as_image.permute(1, 2, 0).cpu().numpy()
                img = (img * 255).astype(np.uint8)
                gif.append(Image.fromarray(img))

            gif[0].save(f"contents/sample_concat_{epoch}.gif", save_all=True, append_images=gif[1:], duration=100, loop=0)
            last_img = gif[-1]
            last_img.save(f"contents/sample_concat_{epoch}_last.png")

        rf.model.train()

    writer.close()