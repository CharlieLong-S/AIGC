import os
import time
import torch
import torch.quantization
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.inception import InceptionScore
from torchmetrics.image.kid import KernelInceptionDistance
from transformers import CLIPModel, CLIPProcessor

from dit import DiT_Llama
from rf import RF

CIFAR_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer", 
    "dog", "frog", "horse", "ship", "truck"
]

class QuantEvaluator:
    def __init__(self, device="cuda"):
        self.device = device
        print("\n🚀 初始化量化评估器...")
        
        self.fid = FrechetInceptionDistance(feature=2048, normalize=True).to(device)
        self.kid = KernelInceptionDistance(subset_size=50, normalize=True).to(device)
        self.is_metric = InceptionScore(normalize=True).to(device)
        
        print("🧠 初始化 CLIP 分类器...")
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", use_safetensors=True).to(device)
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self.clip_model.eval()
        
        prompts = [f"a photo of a {c}" for c in CIFAR_CLASSES]
        inputs = self.clip_processor(text=prompts, return_tensors="pt", padding=True).to(device)
        
        with torch.no_grad():
            text_outputs = self.clip_model.text_model(**inputs)
            self.eval_text_embeds = self.clip_model.text_projection(text_outputs.pooler_output)
            self.eval_text_embeds /= self.eval_text_embeds.norm(p=2, dim=-1, keepdim=True)

        self.correct_preds = 0
        self.total_preds = 0

    def load_real_distribution(self, dataloader, num_images):
        print(f"\n📥 提取真实 CIFAR-10 数据分布 ({num_images} 张)...")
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
        generated_images = generated_images.to(self.device)
        target_labels = target_labels.to(self.device)
        
        images_norm = (generated_images.clamp(-1, 1) + 1) / 2.0
        self.fid.update(images_norm, real=False)
        self.kid.update(images_norm, real=False)
        self.is_metric.update(images_norm)
        
        # CLIP 分类
        clip_images = F.interpolate(images_norm, size=(224, 224), mode='bicubic', align_corners=False)
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1,3,1,1).to(self.device)
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1,3,1,1).to(self.device)
        clip_inputs = (clip_images - mean) / std
        
        vision_outputs = self.clip_model.vision_model(pixel_values=clip_inputs)
        image_embeds = self.clip_model.visual_projection(vision_outputs.pooler_output)
        image_embeds /= image_embeds.norm(p=2, dim=-1, keepdim=True)
        
        logits = 100.0 * image_embeds @ self.eval_text_embeds.T
        predictions = logits.argmax(dim=1)
        
        self.correct_preds += (predictions == target_labels).sum().item()
        self.total_preds += target_labels.size(0)

    def print_and_reset(self, model_name, generation_time):
        print(f"\n{'='*20} 🏆 【{model_name}】 最终报告 {'='*20}")
        fid_val = self.fid.compute().item()
        kid_mean, kid_std = self.kid.compute()
        is_mean, is_std = self.is_metric.compute()
        acc = (self.correct_preds / self.total_preds) * 100

        print(f"1. FID (越低越好): {fid_val:.2f}")
        print(f"2. KID (越低越好): {kid_mean.item():.4f} ± {kid_std.item():.4f}")
        print(f"3. IS  (越高越好): {is_mean.item():.2f} ± {is_std.item():.2f}")
        print(f"4. 类别准确率   : {acc:.2f}% (CLIP 盲测评判)")
        print(f"5. 总生成耗时   : {generation_time:.2f} 秒")
        print("="*60 + "\n")
        
        self.fid.reset()
        self.kid.reset()
        self.is_metric.reset()
        self.correct_preds = 0
        self.total_preds = 0

def run_generation(rf_model, evaluator, num_eval_images, batch_size, execution_device):
    """通用的生成调度器，支持动态指定生成所在的硬件"""
    print(f"⚙️ 正在生成 {num_eval_images} 张图像 (运行在 {execution_device} 上)...")
    num_batches = num_eval_images // batch_size
    
    start_time = time.time()
    
    for _ in tqdm(range(num_batches), desc="Generating"):
        labels = torch.randint(0, 10, (batch_size,)).to(execution_device)
        noise = torch.randn(batch_size, 3, 32, 32).to(execution_device)
        
        with torch.no_grad():
            cond = labels
            uncond = torch.full_like(cond, 10)
            images = rf_model.sample(noise, cond, uncond, sample_steps=50, cfg=4.0)

        final_images = images[-1]
        evaluator.evaluate_batch(final_images, labels)
        
    total_time = time.time() - start_time
    return total_time


if __name__ == "__main__":
    NUM_EVAL = 500 # 建议使用 2000-5000 张进行对比
    BATCH_SIZE = 50  
    
    os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

    # 数据集准备
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    dataset = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    evaluator = QuantEvaluator(device="cuda")

    FP32_DEVICE = "cpu" 
    
    print("\n" + "*"*50)
    print(f"开始测试 原始 FP32 模型...")
    evaluator.load_real_distribution(dataloader, num_images=NUM_EVAL)
    
    model_fp32 = DiT_Llama(in_channels=3, input_size=32, dim=256, n_layers=10, n_heads=8, num_classes=10).to(FP32_DEVICE)
    model_fp32.load_state_dict(torch.load("checkpoints/rf_model_latest.pth", map_location=FP32_DEVICE))
    model_fp32.eval()
    rf_fp32 = RF(model_fp32)
    
    time_fp32 = run_generation(rf_fp32, evaluator, NUM_EVAL, BATCH_SIZE, FP32_DEVICE)
    evaluator.print_and_reset("FP32 原始模型 (CUDA)", time_fp32)
    del model_fp32, rf_fp32

    # ==========================================================
    # 对比 2: 动态量化 INT8 模型 (必须跑在 CPU 上)
    # ==========================================================
    INT8_DEVICE = "cuda"
    
    print("\n" + "*"*50)
    print(f"开始测试 INT8 动态量化模型...")
    evaluator.load_real_distribution(dataloader, num_images=NUM_EVAL)
    
    # 三步走加载量化模型：建壳 -> 量化 -> 读权重
    model_empty = DiT_Llama(in_channels=3, input_size=32, dim=256, n_layers=10, n_heads=8, num_classes=10).to(INT8_DEVICE)
    model_empty.eval()
    model_int8 = torch.quantization.quantize_dynamic(model_empty, {torch.nn.Linear}, dtype=torch.qint8)
    # 【注意替换你的 INT8 模型路径】
    model_int8.load_state_dict(torch.load("checkpoints/rf_model_int8_dynamic.pth", map_location=INT8_DEVICE))
    
    rf_int8 = RF(model_int8)
    
    time_int8 = run_generation(rf_int8, evaluator, NUM_EVAL, BATCH_SIZE, INT8_DEVICE)
    evaluator.print_and_reset("INT8 量化模型 (纯 CPU)", time_int8)