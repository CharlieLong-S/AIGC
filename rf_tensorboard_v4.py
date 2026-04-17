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

from transformers import CLIPTextModelWithProjection, CLIPTokenizer

# 导入我们在上一步写的纯正 CLIP_AdaLN 模型
from dit_clip import DiT_Llama_CLIP_AdaLN

# CIFAR-10 的标准英文类别名
CIFAR_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer", 
    "dog", "frog", "horse", "ship", "truck"
]

class RF:
    def __init__(self, model, ln=True):
        self.model = model
        self.ln = ln

    def forward(self, x, text_embeds):
        b = x.size(0)
        if self.ln:
            nt = torch.randn((b,)).to(x.device)
            t = torch.sigmoid(nt)
        else:
            t = torch.rand((b,)).to(x.device)
            
        texp = t.view([b, *([1] * len(x.shape[1:]))])
        z1 = torch.randn_like(x)
        zt = (1 - texp) * x + texp * z1
        
        # 传入文本特征
        vtheta = self.model(zt, t, text_embeds)
        
        batchwise_mse = ((z1 - x - vtheta) ** 2).mean(dim=list(range(1, len(x.shape))))
        tlist = batchwise_mse.detach().cpu().reshape(-1).tolist()
        ttloss = [(tv, tloss) for tv, tloss in zip(t, tlist)]
        return batchwise_mse.mean(), ttloss

    @torch.no_grad()
    def sample(self, z, cond_embeds, null_embeds=None, sample_steps=50, cfg=2.0):
        b = z.size(0)
        dt = 1.0 / sample_steps
        dt = torch.tensor([dt] * b).to(z.device).view([b, *([1] * len(z.shape[1:]))])
        images = [z]
        for i in range(sample_steps, 0, -1):
            t = i / sample_steps
            t = torch.tensor([t] * b).to(z.device)

            vc = self.model(z, t, cond_embeds)
            if null_embeds is not None:
                vu = self.model(z, t, null_embeds)
                vc = vu + cfg * (vc - vu)

            z = z - dt * vc
            images.append(z)
        return images


if __name__ == "__main__":
    os.makedirs("contents", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    
    writer = SummaryWriter(log_dir="runs/cifar10_rf_clip_experiment")
    
    print("正在加载 CLIP 模型...")
    # 使用 base-patch32，它的 text_embeds 输出维度刚好是 512
    text_encoder = CLIPTextModelWithProjection.from_pretrained("openai/clip-vit-base-patch32", use_safetensors=True).cuda()
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32", use_safetensors=True)
    # text_encoder = CLIPTextModelWithProjection.from_pretrained("openai/clip-vit-base-patch32").cuda()
    text_encoder.eval() # 冻结 CLIP，不参与训练
    for param in text_encoder.parameters():
        param.requires_grad = False

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.RandomCrop(32), 
        transforms.RandomHorizontalFlip(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    
    # context_dim=512
    model = DiT_Llama_CLIP_AdaLN(
        in_channels=3, input_size=32, patch_size=2, 
        dim=256, n_layers=10, n_heads=8, context_dim=512, class_dropout_prob=0.1
    ).cuda()

    rf = RF(model)
    optimizer = optim.Adam(model.parameters(), lr=5e-4)

    cifar_dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
    dataloader = DataLoader(cifar_dataset, batch_size=64, shuffle=True, drop_last=True) 

    global_step = 0
    
 
    fixed_x, fixed_c = next(iter(dataloader))
    fixed_x, fixed_c = fixed_x[:16].cuda(), fixed_c[:16].cuda()
    save_image(fixed_x * 0.5 + 0.5, "contents/00_reference_real_images.png", nrow=4)

    # 构造固定的测试文本，例如 "a photo of a cat"
    fixed_prompts = [f"a photo of a {CIFAR_CLASSES[label.item()]}" for label in fixed_c]
    print(f"测试集 Prompt 示例: {fixed_prompts[:2]}")
    
    with torch.no_grad():
        inputs = tokenizer(fixed_prompts, padding=True, return_tensors="pt").to("cuda")
        fixed_cond_embeds = text_encoder(**inputs).text_embeds
        
        null_inputs = tokenizer([""] * 16, padding=True, return_tensors="pt").to("cuda")
        fixed_null_embeds = text_encoder(**null_inputs).text_embeds


    for epoch in range(100):
        lossbin = {i: 0 for i in range(10)}
        losscnt = {i: 1e-6 for i in range(10)}
        
        for i, (x, labels) in tqdm(enumerate(dataloader), desc=f"Epoch {epoch}/100"):
            x = x.cuda()
            prompts = []
            for label in labels:
                if torch.rand(1).item() < 0.1:
                    prompts.append("")
                else:
                    prompts.append(f"a photo of a {CIFAR_CLASSES[label.item()]}")
            
            # 提取 CLIP 文本特征
            with torch.no_grad():
                inputs = tokenizer(prompts, padding=True, return_tensors="pt").to("cuda")
                text_embeds = text_encoder(**inputs).text_embeds
            
            optimizer.zero_grad()
            loss, blsct = rf.forward(x, text_embeds)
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

        latest_path = "checkpoints/rf_model_clip_latest.pth"
        torch.save(rf.model.state_dict(), latest_path)
        if (epoch + 1) % 10 == 0:
            torch.save(rf.model.state_dict(), f"checkpoints/rf_model_clip_epoch_{epoch+1}.pth")

        rf.model.eval()
        with torch.no_grad():
            init_noise = torch.randn(16, 3, 32, 32).cuda()
            # 传入之前固定提取好的 cond_embeds 和 null_embeds
            images = rf.sample(init_noise, fixed_cond_embeds, fixed_null_embeds, sample_steps=50, cfg=4.0)
            
            gif = []
            for image in images:
                image = image * 0.5 + 0.5
                image = image.clamp(0, 1)
                x_as_image = make_grid(image.float(), nrow=4)
                img = x_as_image.permute(1, 2, 0).cpu().numpy()
                img = (img * 255).astype(np.uint8)
                gif.append(Image.fromarray(img))

            gif[0].save(f"contents/sample_clip_{epoch}.gif", save_all=True, append_images=gif[1:], duration=100, loop=0)
            last_img = gif[-1]
            last_img.save(f"contents/sample_clip_{epoch}_last.png")

        rf.model.train()

    writer.close()