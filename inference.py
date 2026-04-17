import os
import random
import numpy as np
import torch
from torchvision.utils import save_image
from dit import DiT_Llama
from rf import RF 

CIFAR_CLASSES = {
    0: "飞机 (Airplane)", 1: "汽车 (Automobile)", 2: "鸟 (Bird)",
    3: "猫 (Cat)",        4: "鹿 (Deer)",       5: "狗 (Dog)",
    6: "青蛙 (Frog)",     7: "马 (Horse)",      8: "船 (Ship)",
    9: "卡车 (Truck)"
}

# 【新增】定义一个固定所有随机种子的函数
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def generate_images(model_path, target_class=3, num_samples=16, sample_steps=50, cfg_scale=4.0, seed=42):
    print(f"正在加载模型: {model_path} ...")
    set_seed(seed)
    print(f"已固定随机种子: {seed}，确保结果可复现。")

    model = DiT_Llama(
        in_channels=3, input_size=32, dim=256, 
        n_layers=10, n_heads=8, num_classes=10
    ).cuda()

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"找不到模型文件: {model_path}，请先运行 rf.py 训练模型！")
    
    model.load_state_dict(torch.load(model_path))
    model.eval() 
    rf = RF(model)

    with torch.no_grad():
        cond = torch.full((num_samples,), target_class, dtype=torch.long).cuda()
        uncond = torch.full((num_samples,), 10, dtype=torch.long).cuda()
        init_noise = torch.randn(num_samples, 3, 32, 32).cuda()

        # 执行采样 (Euler法)
        trajectory = rf.sample(init_noise, cond, uncond, sample_steps=sample_steps, cfg=cfg_scale)

        final_images = trajectory[-1]

        final_images = final_images * 0.5 + 0.5
        final_images = final_images.clamp(0, 1)
        os.makedirs("outputs", exist_ok=True)
        
        save_path = f"outputs/generated_{target_class}_cfg{cfg_scale}_steps{sample_steps}_seed{seed}.png"
        
        save_image(final_images, save_path, nrow=int(num_samples**0.5))
        print(f"图像已保存至: {save_path}")

if __name__ == "__main__":
    CHECKPOINT_PATH = "checkpoints/rf_model_latest.pth" 
    CLASS_TO_GENERATE = 3  
    STEPS = 50 
    SEED = 42 
    
    generate_images(
        model_path=CHECKPOINT_PATH, 
        target_class=CLASS_TO_GENERATE,
        num_samples=16, 
        sample_steps=STEPS, 
        cfg_scale=4.0,
        seed=SEED
    )