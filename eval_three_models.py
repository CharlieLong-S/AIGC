import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.inception import InceptionScore
from torchmetrics.image.kid import KernelInceptionDistance
from transformers import CLIPModel, CLIPProcessor, CLIPTokenizer, CLIPTextModelWithProjection


from dit import DiT_Llama as DiT_AdaLN
from dit_crossattn import DiT_Llama as DiT_CrossAttn
from dit_clip import DiT_Llama_CLIP_AdaLN as DiT_CLIP
from rf import RF

CIFAR_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer", 
    "dog", "frog", "horse", "ship", "truck"
]

class UnifiedEvaluator:
    def __init__(self, device="cuda"):
        self.device = device
        print("\n初始化评估器...")
        
        self.fid = FrechetInceptionDistance(feature=2048, normalize=True).to(device)
        self.kid = KernelInceptionDistance(subset_size=50, normalize=True).to(device)
        self.is_metric = InceptionScore(normalize=True).to(device)
        
        print("初始化 CLIP 分类器...")
        # 【保留之前的修复】：使用 safetensors 绕过安全警报
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", use_safetensors=True).to(device)
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self.clip_model.eval()
        
        prompts = [f"a photo of a {c}" for c in CIFAR_CLASSES]
        inputs = self.clip_processor(text=prompts, return_tensors="pt", padding=True).to(device)
        
        # 【保留之前的修复】：手动提取 CLIP 文本特征，避免 .norm() 报错
        with torch.no_grad():
            text_outputs = self.clip_model.text_model(**inputs)
            self.eval_text_embeds = self.clip_model.text_projection(text_outputs.pooler_output)
            self.eval_text_embeds /= self.eval_text_embeds.norm(p=2, dim=-1, keepdim=True)

        self.reset_accuracy_stats()

    def reset_accuracy_stats(self):
        self.correct_preds = 0
        self.total_preds = 0

    def load_real_distribution(self, dataloader, num_images):
        print(f"\n提取真实 CIFAR-10 数据分布 ({num_images} 张)...")
        count = 0
        for x, _ in tqdm(dataloader, desc="Real Data"):
            if count >= num_images: break
            x = x.to(self.device)
            x_norm = (x.clamp(-1, 1) + 1) / 2.0  
            
            self.fid.update(x_norm, real=True)
            self.kid.update(x_norm, real=True)
            count += x.size(0)

    @torch.no_grad()
    def evaluate_batch(self, generated_images, target_labels):
        images_norm = (generated_images.clamp(-1, 1) + 1) / 2.0
        
        self.fid.update(images_norm, real=False)
        self.kid.update(images_norm, real=False)
        self.is_metric.update(images_norm)
        
        # CLIP 分类
        clip_images = F.interpolate(images_norm, size=(224, 224), mode='bicubic', align_corners=False)
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1,3,1,1).to(self.device)
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1,3,1,1).to(self.device)
        clip_inputs = (clip_images - mean) / std
        
        # 【保留之前的修复】：手动提取 CLIP 图像特征，避免 .norm() 报错
        vision_outputs = self.clip_model.vision_model(pixel_values=clip_inputs)
        image_embeds = self.clip_model.visual_projection(vision_outputs.pooler_output)
        image_embeds /= image_embeds.norm(p=2, dim=-1, keepdim=True)
        
        logits = 100.0 * image_embeds @ self.eval_text_embeds.T
        predictions = logits.argmax(dim=1)
        
        self.correct_preds += (predictions == target_labels).sum().item()
        self.total_preds += target_labels.size(0)

    def print_and_reset(self, model_name):
        print(f"\n{'='*20} 🏆 【{model_name}】 最终报告 {'='*20}")
        fid_val = self.fid.compute().item()
        kid_mean, kid_std = self.kid.compute()
        is_mean, is_std = self.is_metric.compute()
        acc = (self.correct_preds / self.total_preds) * 100

        print(f"1. FID (越低越好): {fid_val:.2f}")
        print(f"2. KID (越低越好): {kid_mean.item():.4f} ± {kid_std.item():.4f}")
        print(f"3. IS  (越高越好): {is_mean.item():.2f} ± {is_std.item():.2f}")
        print(f"4. 类控制准确率 : {acc:.2f}% (CLIP 盲测评判)")
        print("="*60 + "\n")
        
        self.fid.reset()
        self.kid.reset()
        self.is_metric.reset()
        self.reset_accuracy_stats()

def run_model_eval(rf_model, model_type, evaluator, num_eval_images, batch_size):
    print(f"⚙️ 正在评估模型: {model_type} (总计生成 {num_eval_images} 张)")
    num_batches = num_eval_images // batch_size
    
    if model_type == "CLIP_AdaLN":
        tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
        text_encoder = CLIPTextModelWithProjection.from_pretrained("openai/clip-vit-base-patch32", use_safetensors=True).cuda()
        text_encoder.eval()

    for _ in tqdm(range(num_batches), desc=f"Generating ({model_type})"):
        labels = torch.randint(0, 10, (batch_size,)).to(evaluator.device)
        noise = torch.randn(batch_size, 3, 32, 32).to(evaluator.device)
        
        with torch.no_grad():
            # 【核心修正】：AdaLN 和 CrossAttn 现在完全共享同样的采样逻辑，不再传边缘图！
            if model_type in ["AdaLN", "CrossAttn"]:
                cond = labels
                uncond = torch.full_like(cond, 10) # null class
                images = rf_model.sample(noise, cond, uncond, sample_steps=50, cfg=4.0)

            elif model_type == "CLIP_AdaLN":
                prompts = [f"a photo of a {CIFAR_CLASSES[l.item()]}" for l in labels]
                cond_inputs = tokenizer(prompts, padding=True, return_tensors="pt").to(evaluator.device)
                cond_embeds = text_encoder(**cond_inputs).text_embeds
                
                uncond_inputs = tokenizer([""] * batch_size, padding=True, return_tensors="pt").to(evaluator.device)
                uncond_embeds = text_encoder(**uncond_inputs).text_embeds
                
                images = rf_model.sample(noise, cond_embeds, uncond_embeds, sample_steps=50, cfg=4.0)

        final_images = images[-1]
        evaluator.evaluate_batch(final_images, labels)


if __name__ == "__main__":
    NUM_EVAL = 5000  
    BATCH_SIZE = 50  
    
    os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    dataset = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    evaluator = UnifiedEvaluator()

    # ------------------ 模型 1: 原味 AdaLN ------------------
    # (已经跑出结果了，我们把它注释掉，节省时间)
    print("\n" + "*"*50)
    evaluator.load_real_distribution(dataloader, num_images=NUM_EVAL)
    model1 = DiT_AdaLN(in_channels=3, input_size=32, dim=256, n_layers=10, n_heads=8, num_classes=10).cuda()
    model1.load_state_dict(torch.load("checkpoints/rf_model_latest.pth")) 
    model1.eval()
    rf1 = RF(model1)
    run_model_eval(rf1, "AdaLN", evaluator, NUM_EVAL, BATCH_SIZE)
    evaluator.print_and_reset("Model 1: AdaLN")
    del model1, rf1
    

    # ------------------ 模型 2: 序列交叉 CrossAttn ------------------
    print("\n" + "*"*50)
    evaluator.load_real_distribution(dataloader, num_images=NUM_EVAL)
    
    model2 = DiT_CrossAttn(in_channels=3, input_size=32, dim=256, n_layers=10, n_heads=8, num_classes=10).cuda()
    model2.load_state_dict(torch.load("checkpoints/rf_model_crossattn_latest.pth")) 
    model2.eval()
    rf2 = RF(model2)
    run_model_eval(rf2, "CrossAttn", evaluator, NUM_EVAL, BATCH_SIZE)
    evaluator.print_and_reset("Model 2: CrossAttn")
    del model2, rf2

    # ------------------ 模型 3: 全局 CLIP 文本 ------------------
    print("\n" + "*"*50)
    evaluator.load_real_distribution(dataloader, num_images=NUM_EVAL)
    
    model3 = DiT_CLIP(in_channels=3, input_size=32, dim=256, n_layers=10, n_heads=8, context_dim=512).cuda()
    model3.load_state_dict(torch.load("checkpoints/rf_model_clip_latest.pth")) 
    model3.eval()
    rf3 = RF(model3)
    run_model_eval(rf3, "CLIP_AdaLN", evaluator, NUM_EVAL, BATCH_SIZE)
    evaluator.print_and_reset("Model 3: CLIP_AdaLN")