import os
import time
import random
import numpy as np
import torch
import torch.quantization
from torchvision.utils import save_image
from dit import DiT_Llama
from rf import RF

CIFAR_CLASSES = {
    0: "飞机 (Airplane)", 1: "汽车 (Automobile)", 2: "鸟 (Bird)",
    3: "猫 (Cat)",        4: "鹿 (Deer)",       5: "狗 (Dog)",
    6: "青蛙 (Frog)",     7: "马 (Horse)",      8: "船 (Ship)",
    9: "卡车 (Truck)"
}

def set_seed(seed=42):
    """固定所有随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def get_base_model(device):
    """实例化一个空白的基础 DiT 模型"""
    model = DiT_Llama(
        in_channels=3, input_size=32, patch_size=2, 
        dim=256, n_layers=10, n_heads=8, num_classes=10
    ).to(device)
    model.eval()
    return model

def run_inference(model, rf, init_noise_cpu, cond_cpu, uncond_cpu, sample_steps, cfg_scale):
    """执行采样并返回最终的图像与耗时"""
    device = next(model.parameters()).device
    target_dtype = next(model.parameters()).dtype
    
    start_time = time.time()
    with torch.no_grad():
        noise_input = init_noise_cpu.to(device=device, dtype=target_dtype)
        cond_input = cond_cpu.to(device)
        uncond_input = uncond_cpu.to(device)
        
        use_autocast = target_dtype in [torch.float16, torch.bfloat16]
        if use_autocast:
            with torch.autocast(device_type=device.type, dtype=target_dtype):
                trajectory = rf.sample(noise_input, cond_input, uncond_input, sample_steps=sample_steps, cfg=cfg_scale)
        else:
            trajectory = rf.sample(noise_input, cond_input, uncond_input, sample_steps=sample_steps, cfg=cfg_scale)
            
        final_images = trajectory[-1]
        
        final_images = final_images.float().cpu()
        final_images = final_images * 0.5 + 0.5
        final_images = final_images.clamp(0, 1)
        
    end_time = time.time()
    generation_time = end_time - start_time
    
    return final_images, generation_time

def generate_comparison(target_class=3, num_samples=16, sample_steps=50, cfg_scale=4.0, seed=42):
    
    os.makedirs("outputs", exist_ok=True)
    
    set_seed(seed)
    global_noise_cpu = torch.randn(num_samples, 3, 32, 32)
    global_cond_cpu = torch.full((num_samples,), target_class, dtype=torch.long)
    global_uncond_cpu = torch.full((num_samples,), 10, dtype=torch.long)

    speed_results = {}
    has_gpu = torch.cuda.is_available()

    # 路径定义
    fp32_path = "checkpoints/rf_model_latest.pth"
    fp16_path = "checkpoints/rf_model_fp16.pth"
    bf16_path = "checkpoints/rf_model_bf16.pth"
    int8_path = "checkpoints/rf_model_int8_dynamic.pth"

    if has_gpu:
        device_gpu = torch.device('cuda')
        
        # 1. GPU - FP32
        if os.path.exists(fp32_path):
            print("▶ [1/7] GPU 测试: FP32 原模型...")
            model = get_base_model(device_gpu)
            model.load_state_dict(torch.load(fp32_path, map_location=device_gpu))
            imgs, t_cost = run_inference(model, RF(model), global_noise_cpu, global_cond_cpu, global_uncond_cpu, sample_steps, cfg_scale)
            speed_results["GPU_FP32"] = t_cost
            save_image(imgs, f"outputs/compare_1_gpu_fp32_seed{seed}.png", nrow=int(num_samples**0.5))
            print(f"  ✅ 耗时: {t_cost:.2f} 秒\n")
            
        # 2. GPU - FP16
        if os.path.exists(fp16_path):
            print("▶ [2/7] GPU 测试: FP16 模型...")
            model = get_base_model(device_gpu).half()
            model.load_state_dict(torch.load(fp16_path, map_location=device_gpu))
            imgs, t_cost = run_inference(model, RF(model), global_noise_cpu, global_cond_cpu, global_uncond_cpu, sample_steps, cfg_scale)
            speed_results["GPU_FP16"] = t_cost
            save_image(imgs, f"outputs/compare_2_gpu_fp16_seed{seed}.png", nrow=int(num_samples**0.5))
            print(f"  ✅ 耗时: {t_cost:.2f} 秒\n")

        # 3. GPU - BF16
        if os.path.exists(bf16_path):
            print("▶ [3/7] GPU 测试: BF16 模型...")
            model = get_base_model(device_gpu).bfloat16()
            model.load_state_dict(torch.load(bf16_path, map_location=device_gpu))
            imgs, t_cost = run_inference(model, RF(model), global_noise_cpu, global_cond_cpu, global_uncond_cpu, sample_steps, cfg_scale)
            speed_results["GPU_BF16"] = t_cost
            save_image(imgs, f"outputs/compare_3_gpu_bf16_seed{seed}.png", nrow=int(num_samples**0.5))
            print(f"  ✅ 耗时: {t_cost:.2f} 秒\n")
    else:
        print("⚠️ 未检测到 CUDA 环境，跳过 GPU 的 3 组测试。\n")

    device_cpu = torch.device('cpu')
    print("====== 💻 CPU 测试阶段 ======")

    # 4. CPU - FP32
    if os.path.exists(fp32_path):
        print("▶ [4/7] CPU 测试: FP32 原模型...")
        model = get_base_model(device_cpu)
        model.load_state_dict(torch.load(fp32_path, map_location=device_cpu))
        imgs, t_cost = run_inference(model, RF(model), global_noise_cpu, global_cond_cpu, global_uncond_cpu, sample_steps, cfg_scale)
        speed_results["CPU_FP32"] = t_cost
        save_image(imgs, f"outputs/compare_4_cpu_fp32_seed{seed}.png", nrow=int(num_samples**0.5))
        print(f"  ✅ 耗时: {t_cost:.2f} 秒\n")

    # 5. CPU - FP16
    # if os.path.exists(fp16_path):
    #     print("▶ [5/7] CPU 测试: FP16 模型...")
    #     try:
    #         model = get_base_model(device_cpu).half()
    #         model.load_state_dict(torch.load(fp16_path, map_location=device_cpu))
    #         imgs, t_cost = run_inference(model, RF(model), global_noise_cpu, global_cond_cpu, global_uncond_cpu, sample_steps, cfg_scale)
    #         speed_results["CPU_FP16"] = t_cost
    #         save_image(imgs, f"outputs/compare_5_cpu_fp16_seed{seed}.png", nrow=int(num_samples**0.5))
    #         print(f"  ✅ 耗时: {t_cost:.2f} 秒\n")
    #     except Exception as e:
    #         print(f"  ❌ CPU 不支持或运行 FP16 报错: {str(e)[:80]}...\n")

    # 6. CPU - BF16
    if os.path.exists(bf16_path):
        print("▶ [6/7] CPU 测试: BF16 模型...")
        try:
            model = get_base_model(device_cpu).bfloat16()
            model.load_state_dict(torch.load(bf16_path, map_location=device_cpu))
            imgs, t_cost = run_inference(model, RF(model), global_noise_cpu, global_cond_cpu, global_uncond_cpu, sample_steps, cfg_scale)
            speed_results["CPU_BF16"] = t_cost
            save_image(imgs, f"outputs/compare_6_cpu_bf16_seed{seed}.png", nrow=int(num_samples**0.5))
            print(f"  ✅ 耗时: {t_cost:.2f} 秒\n")
        except Exception as e:
            print(f"  ❌ CPU 不支持或运行 BF16 报错: {str(e)[:80]}...\n")

    # 7. CPU - INT8 Dynamic
    if os.path.exists(int8_path):
        print("▶ [7/7] CPU 测试: INT8 动态量化模型...")
        # 量化模型必须套一个 fp32 的壳子进行转换
        model_fp32_shell = get_base_model(device_cpu)
        model_int8 = torch.quantization.quantize_dynamic(
            model_fp32_shell, {torch.nn.Linear}, dtype=torch.qint8
        )
        model_int8.load_state_dict(torch.load(int8_path, map_location=device_cpu))
        imgs, t_cost = run_inference(model_int8, RF(model_int8), global_noise_cpu, global_cond_cpu, global_uncond_cpu, sample_steps, cfg_scale)
        speed_results["CPU_INT8"] = t_cost
        save_image(imgs, f"outputs/compare_7_cpu_int8_seed{seed}.png", nrow=int(num_samples**0.5))
        print(f"  ✅ 耗时: {t_cost:.2f} 秒\n")
    else:
        print(f"  ⏭ 跳过 INT8 测试 (未找到 {int8_path})\n")

    print(f"{'='*40}")
    print(" 📊 跨设备推理耗时最终报告 (秒)")
    print(f"{'='*40}")
    for model_name, t in speed_results.items():
        print(f" - {model_name:<10}: {t:>8.2f} 秒")
    print(f"{'='*40}")
    print("🎉 测试完毕！请到 outputs 文件夹查看生成的对比图像。")

if __name__ == "__main__":
    generate_comparison(
        target_class=3,     # 猫 (Cat)
        num_samples=16,     # 一次出 16 张图 (4x4网格)
        sample_steps=50,    # 采样步数
        cfg_scale=4.0,      # 分类器引导尺度
        seed=1024           # 锁定全局共享的随机噪声种子
    )