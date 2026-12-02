import torch
from ncut_pytorch import Ncut
from tabulate import tabulate

TEST_SEED = 42
N_DIM = 768
N_EIG = 10  # Fixed number of eigenvectors

def create_sample_data(n_points: int, n_dim: int = N_DIM, seed: int = TEST_SEED):
    torch.manual_seed(seed)
    return torch.rand(n_points, n_dim)

def test_gpu_memory(n_points):
    """Peak GPU memory (MB) allocated while running Ncut on n_points data points"""
    data = create_sample_data(n_points, N_DIM)  # stays on CPU, Ncut moves chunks to GPU
    model = Ncut(n_eig=N_EIG, device='cuda')

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    initial_mem = torch.cuda.memory_allocated()

    model.fit_transform(data)

    # max_memory_allocated is the high-water mark since the reset above;
    # memory_allocated() after the call would only report what is still held
    peak_mem = torch.cuda.max_memory_allocated()

    del model
    torch.cuda.empty_cache()

    return (peak_mem - initial_mem) / 1024 / 1024

def test_memory_scaling():
    """Test memory scaling with different data sizes"""
    if not torch.cuda.is_available():
        print("GPU not available!")
        return
        
    # Test configurations
    data_sizes = [1000, 10000, 100000, 1000000]
    
    # Run tests and collect results
    results = []
    for n_points in data_sizes:
        gpu_mem = test_gpu_memory(n_points)
        results.append([f"{n_points:,}", f"{gpu_mem:.2f}"])
    
    # Print results as a table
    headers = ["Data Points", "Peak GPU Memory (MB)"]
    print("\nGPU Memory Usage Summary")
    print("=======================")
    print(tabulate(results, headers=headers, tablefmt="grid"))

if __name__ == "__main__":
    test_memory_scaling()
