import torch
import time


def measure_op(op, tensor, device):
    """Замеряет время выполнения операции в мс."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError()
    t = tensor.to(device)
    if device == 'cuda':
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        op(t)
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end)
    else:
        start = time.perf_counter()
        op(t)
        return (time.perf_counter() - start) * 1000


def benchmark():
    """Сравнивает скорость работы CPU и GPU."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Тест запущен на: {device.upper()}\n")

    shapes = [(64, 1024, 1024), (128, 512, 512), (256, 256, 256)]
    ops = {
        "Matmul": lambda x: torch.matmul(x, x),
        "Add": lambda x: x + x,
        "Mul": lambda x: x * x,
        "Transpose": lambda x: x.transpose(1, 2),
        "Sum": lambda x: x.sum()
    }

    print(f"{'Операция':12} | {'CPU (мс)':10} | {'GPU (мс)':10} | {'Ускорение'}")
    print("-" * 50)

    for shape in shapes:
        print(f"Размер: {shape}")
        tensor = torch.rand(shape)
        for name, op in ops.items():
            try:
                t_cpu = measure_op(op, tensor, 'cpu')
                t_gpu = measure_op(op, tensor, 'cuda') if device == 'cuda' else 0
                speedup = t_cpu / t_gpu if t_gpu > 0 else 0
                print(f"{name:12} | {t_cpu:10.2f} | {t_gpu:10.2f} | {speedup:.1f}x")
            except Exception as e:
                print(f"{name:12} | Ошибка: {e}")
        print()


# 1. Операции которые можно производить параллельно на многих ядрах GPU
# 2. Если операцию нельзя распараллелить CPU может быть быстрее
# 3. Чем больше матрица, тем выгоднее GPU
# 4. Передача данных между CPU и GPU занимает больше времени чем вычисления


if __name__ == "__main__":
    benchmark()
