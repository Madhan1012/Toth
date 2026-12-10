import time
import torch

def main():

    assert torch.cuda.is_available(), "CUDA is NOT available"
    device = torch.device("cuda")

    print("= " * 60)

    print(f"PyTorch version : {torch.__version__}")
    print(f"GPU detected    : {torch.cuda.get_device_name(0)}")
    print(f"BF16 supported  : {torch.cuda.is_bf16_supported()}")

    print("= " * 60)
    print("\n")

# Reset the VRAM history to tract the use of tensor
    
    torch.cuda.reset_peak_memory_stats(device) 

# Allocate the tensors on GPU in BF16
# x : Batch = 4, SequenceLength = 256, d_model = 512
# w = d_model = 512, SqiGLU hidden_dimentions = 1376
    
    x = torch.randn(4, 256, 512, device=device, dtype=torch.bfloat16)
    w = torch.randn(512, 1376, device=device, dtype=torch.bfloat16)

# Test run the GPU once
    
    _ = x @ w # NOTE : '@' is the matrix multiplication
    torch.cuda.synchronize()

# Measure the actual BF16 matrix multiplication time

    start = time.perf_counter()
    y = x @ w
    torch.cuda.synchronize() # wait till GPU completes
    elapsed_ms = (time.perf_counter() - start) * 1000

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    print ("= " * 60)

    print(f"Input Shape     : {tuple(x.shape)} ({x.dtype})")
    print(f"Weight Shape    : {tuple(w.shape)} ({w.dtype})")
    print(f"Output Shape    : {tuple(y.shape)} ({y.dtype})")
    print(f"Mat.Mul latency : {elapsed_ms:.3f} ms")
    print(f"Peak VRAM use   : {peak_mb} MB")

    print("= " * 60)

    print("\n")
    x_fp32 = x.to(torch.float32)
    print(f"Size of x in BF16 : {x.element_size() * x.numel() / (1024 ** 2):.2f} MB")
    print(f"Size of x in FP32 : {x_fp32.element_size() * x_fp32.numel() / (1024 ** 2):.2f} MB")

if __name__ == "__main__":
    main()