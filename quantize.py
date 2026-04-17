import os
import torch
import torch.quantization

from dit import DiT_Llama

def load_base_model(model_path):
    model = DiT_Llama(
        in_channels=3, input_size=32, patch_size=2, 
        dim=256, n_layers=10, n_heads=8, num_classes=10
    )
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"找不到权重文件 {model_path}，请先完成训练。")
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()
    return model

def print_size(path, name):
    print(f"[{name}] 模型大小: {os.path.getsize(path) / 1e6:.2f} MB")

def compare_quantization_methods():
    base_path = "checkpoints/rf_model_latest.pth"
    os.makedirs("checkpoints", exist_ok=True)
    
    # 0. 原始 FP32 模型
    if os.path.exists(base_path):
        print_size(base_path, "FP32 原模型")
    else:
        print("请先准备 FP32 原模型权重。")
        return
    
    model_fp16 = load_base_model(base_path)
    model_fp16 = model_fp16.half() # 核心转换代码
    fp16_path = "checkpoints/rf_model_fp16.pth"
    torch.save(model_fp16.state_dict(), fp16_path)
    print_size(fp16_path, "FP16 半精度")

    model_bf16 = load_base_model(base_path)
    model_bf16 = model_bf16.bfloat16() # 核心转换代码
    bf16_path = "checkpoints/rf_model_bf16.pth"
    torch.save(model_bf16.state_dict(), bf16_path)
    print_size(bf16_path, "BF16 半精度")

    model_dynamic = load_base_model(base_path)
    quantized_dynamic = torch.quantization.quantize_dynamic(
        model_dynamic, {torch.nn.Linear}, dtype=torch.qint8
    )
    int8_dynamic_path = "checkpoints/rf_model_int8_dynamic.pth"
    torch.save(quantized_dynamic.state_dict(), int8_dynamic_path)
    print_size(int8_dynamic_path, "INT8 动态量化")


if __name__ == "__main__":
    compare_quantization_methods()