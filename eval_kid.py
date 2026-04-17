import os
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
from torchvision import datasets
import torch_fidelity 

from dit import DiT_Llama
from rf import RF

def prepare_real_images(save_dir, num_images=1024):
    """提取少量真实图片用于 KID 对比"""
    if os.path.exists(save_dir) and len(os.listdir(save_dir)) >= num_images:
        print(f"✅ 真实图片已就绪 ({save_dir})")
        return

    print("📥 正在导出真实 CIFAR-10 图片...")
    os.makedirs(save_dir, exist_ok=True)
    dataset = datasets.CIFAR10(root="./data", train=True, download=True)
    
    for i in tqdm(range(min(num_images, len(dataset))), desc="保存真图"):
        img, _ = dataset[i]
        img.save(os.path.join(save_dir, f"real_{i:05d}.png"))

def generate_fake_images(model_path, save_dir, num_images=1024, batch_size=128, sample_steps=10):
    """【极速生成】使用极少步数生成假图"""
    if os.path.exists(save_dir) and len(os.listdir(save_dir)) >= num_images:
        print(f"✅ 假图片已就绪 ({save_dir})")
        return

    print(f"🚀 正在加载模型并极速生成 {num_images} 张假图 (仅需 {sample_steps} 步/图)...")
    os.makedirs(save_dir, exist_ok=True)

    model = DiT_Llama(
        in_channels=3, input_size=32, dim=256, 
        n_layers=10, n_heads=8, num_classes=10
    ).cuda()
    model.load_state_dict(torch.load(model_path))
    model.eval()
    rf = RF(model)

    num_batches = int(np.ceil(num_images / batch_size))
    img_count = 0

    with torch.no_grad():
        for i in tqdm(range(num_batches), desc="生成假图"):
            current_batch_size = min(batch_size, num_images - img_count)
            
            cond = torch.randint(0, 10, (current_batch_size,)).cuda()
            uncond = torch.full((current_batch_size,), 10, dtype=torch.long).cuda()
            init_noise = torch.randn(current_batch_size, 3, 32, 32).cuda()

            # CFG 设为 x，采样步数极简
            # trajectory = rf.sample(init_noise, cond, uncond, sample_steps=sample_steps, cfg=1.0)
            # trajectory = rf.sample_heun(init_noise, cond, uncond, sample_steps=sample_steps, cfg=1.0)
            trajectory = rf.sample_rk4(init_noise, cond, uncond, sample_steps=sample_steps, cfg=1.0)
            
            final_images = trajectory[-1]
            
            final_images = final_images * 0.5 + 0.5
            final_images = final_images.clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()
            final_images = (final_images * 255).astype(np.uint8)

            for j in range(current_batch_size):
                img = Image.fromarray(final_images[j])
                img.save(os.path.join(save_dir, f"fake_{img_count:05d}.png"))
                img_count += 1

if __name__ == "__main__":
    # ==== ⚙️ 极速评测设置 ====
    MODEL_PATH = "checkpoints/rf_model_latest.pth"
    REAL_DIR = "kid_eval/real_images"
    FAKE_DIR = "kid_eval/fake_images"
    
    NUM_EVAL_IMAGES = 1024  # 1000 左右即可得到极其准确的 KID！
    BATCH_SIZE = 8        
    SAMPLING_STEPS = 50     
    # ========================

    prepare_real_images(REAL_DIR, num_images=NUM_EVAL_IMAGES)
    generate_fake_images(MODEL_PATH, FAKE_DIR, num_images=NUM_EVAL_IMAGES, batch_size=BATCH_SIZE, sample_steps=SAMPLING_STEPS)

    print("\n🧠 正在计算 KID 分数 (Kernel Inception Distance)...")
    
    # 调用 torch-fidelity 直接计算 KID
    metrics_dict = torch_fidelity.calculate_metrics(
        input1=REAL_DIR,
        input2=FAKE_DIR,
        cuda=True,
        kid=True,                 # 开启 KID 计算
        fid=False,                # 关闭 FID（因为样本太少 FID 会虚高）
        kid_subset_size=1000,     # KID 算法的核心：每次抽 1000 张图对比
        verbose=False
    )

    kid_mean = metrics_dict['kernel_inception_distance_mean']
    kid_std = metrics_dict['kernel_inception_distance_std']

    print("\n=============================================")
    print(f"🎉 评测完成！")
    print(f"📊 KID 分数: {kid_mean:.6f} ± {kid_std:.6f}")