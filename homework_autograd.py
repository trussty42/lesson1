import torch


def function_gradients():
    """Считает градиенты для сложной функции."""
    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = torch.tensor([4.0, 5.0, 6.0], requires_grad=True)
    z = torch.tensor([7.0, 8.0, 9.0], requires_grad=True)
    f = x**2 + y**2 + z**2 + 2*x*y*z
    f.sum().backward()
    print("Градиенты функции:")
    print(f'x: {x.grad}')
    print(f'y: {y.grad}')
    print(f'z: {z.grad}\n')
# Аналитическое подтверждение:
# f'(x) = 2*x + 2*y*z подставляем значения 2*[1, 2, 3] + 2*[4, 5, 6]*[7, 8, 9] = [58, 84, 114]
# f'(y) = 2*y + 2*x*z подставляем значения 2*[4, 5, 6] + 2*[1, 2, 3]*[7, 8, 9] = [22, 42, 66]
# f'(z) = 2*z + 2*x*y подставляем значения 2*[7, 8, 9] + 2*[1, 2, 3]*[4, 5, 6] = [22, 36, 54]


def mse_gradients():
    """Считает градиенты для весов модели через MSE."""
    w = torch.randn(1, requires_grad=True)
    b = torch.randn(1, requires_grad=True)
    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    y_true = torch.tensor([4.0, 5.0, 6.0], requires_grad=True)
    if x.shape != y_true.shape:
        raise ValueError()
    y_pred = w * x + b
    mse = (1 / len(x)) * torch.sum((y_pred - y_true)**2)
    mse.backward()
    print("Градиенты MSE:")
    print(f'w: {w.grad}')
    print(f'b: {b.grad}\n')


def chain_rule():
    """Считает градиент составной функции."""
    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    func = torch.sin(x**2 + 1)
    grad = torch.autograd.grad(func, x, grad_outputs=torch.ones_like(func))
    print("Градиент цепочки:")
    print(f'x: {grad}')


def main():
    try:
        function_gradients()
        mse_gradients()
        chain_rule()
    except Exception as e:
        print(f"Ошибка: {e}")


if __name__ == "__main__":
    main()
