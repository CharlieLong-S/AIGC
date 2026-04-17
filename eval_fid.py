import os
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
from torchvision import datasets
from pytorch_fid.fid_score import calculate_fid_given_paths

# 导入你写好的模型结构
from dit import DiT_Llama
from rf import RF

def prepare_real_images(save_dir, num_images=10000):
    if os.path.exists(save_dir) and len(os.listdir(save_dir)) >= num_images:
        print(f"真实图片已存在于 {save_dir}，跳过导出。")
        return

    print("正在导出真实 CIFAR-10 图片作为参考基准...")
    os.makedirs(save_dir, exist_ok=True)
    dataset = datasets.CIFAR10(root="./data", train=True, download=True)
    
    for i in tqdm(range(min(num_images, len(dataset))), desc="保存真图"):
        img, _ = dataset[i]
        img.save(os.path.join(save_dir, f"real_{i:05d}.png"))

def generate_fake_images(model_path, save_dir, num_images=10000, batch_size=64, sample_steps=50):
    if os.path.exists(save_dir) and len(os.listdir(save_dir)) >= num_images:
        print(f"假图片已存在于 {save_dir}，跳过生成。")
        return

    print(f"正在加载模型并生成 {num_images} 张假图...")
    os.makedirs(save_dir, exist_ok=True)

    # 1. 初始化并加载模型
    model = DiT_Llama(
        in_channels=3, input_size=32, dim=256, 
        n_layers=10, n_heads=8, num_classes=10
    ).cuda()
    model.load_state_dict(torch.load(model_path))
    model.eval()
    rf = RF(model)

    # 2. 分批生成
    num_batches = int(np.ceil(num_images / batch_size))
    img_count = 0

    with torch.no_grad():
        for i in tqdm(range(num_batches), desc="生成假图 (Euler采样)"):
            current_batch_size = min(batch_size, num_images - img_count)
            
            # 随机生成条件标签 (0-9 随机)
            cond = torch.randint(0, 10, (current_batch_size,)).cuda()
            uncond = torch.full((current_batch_size,), 10, dtype=torch.long).cuda()
            init_noise = torch.randn(current_batch_size, 3, 32, 32).cuda()

            # 生成图片 (这里 cfg_scale 设为 1.5 比较适合刷 FID，太高的 cfg 会导致多样性下降，FID反而变差)
            trajectory = rf.sample(init_noise, cond, uncond, sample_steps=sample_steps, cfg=1.5)
            final_images = trajectory[-1]
            
            # 反归一化并转成 numpy
            final_images = final_images * 0.5 + 0.5
            final_images = final_images.clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()
            final_images = (final_images * 255).astype(np.uint8)

            # 保存单张图片
            for j in range(current_batch_size):
                img = Image.fromarray(final_images[j])
                img.save(os.path.join(save_dir, f"fake_{img_count:05d}.png"))
                img_count += 1

if __name__ == "__main__":
    MODEL_PATH = "checkpoints/rf_model_latest.pth"
    REAL_DIR = "fid_eval/real_images"
    FAKE_DIR = "fid_eval/fake_images"
    
    
    NUM_EVAL_IMAGES = 10000  # 评测数量
    BATCH_SIZE = 8 
    SAMPLING_STEPS = 50 # 采样步数
 
    prepare_real_images(REAL_DIR, num_images=NUM_EVAL_IMAGES)
    generate_fake_images(MODEL_PATH, FAKE_DIR, num_images=NUM_EVAL_IMAGES, batch_size=BATCH_SIZE, sample_steps=SAMPLING_STEPS)

    # 2. 调用 pytorch-fid 库计算分数
    print("\n🧠 正在将图片输入 Inception V3 网络提取特征并计算 FID (这需要几分钟)...")
    
    # 这里的 device='cuda:0' 确保特征提取过程在显卡上跑，否则 CPU 会非常慢
    fid_value = calculate_fid_given_paths(
        paths=[REAL_DIR, FAKE_DIR],
        batch_size=128,
        device=torch.device('cuda:0'),
        dims=2048 # Inception 网络的特征层维度，默认 2048
    )

    print("\n=============================================")
    print(f"当前模型的 FID 分数为: {fid_value:.4f}")