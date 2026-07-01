import torch


def create_tensors():
    """Создает и выводит базовые типы тензоров."""
    print("Базовые тензоры:")
    print(f'3x4 rand:\n{torch.rand(3, 4)}\n')
    print(f'2x3x4 zeros:\n{torch.zeros(2, 3, 4)}\n')
    print(f'5x5 ones:\n{torch.ones(5, 5)}\n')
    print(f'4x4 arange:\n{torch.arange(0, 16).reshape(4, 4)}\n')


def matrix_operations():
    """Выполняет операции с матрицами A и B."""
    A = torch.rand(3, 4)
    B = torch.rand(4, 3)
    print("Матричные операции:")
    print(f'A transpose:\n{A.transpose(0, 1)}')
    print(f'A @ B:\n{A @ B}')
    print(f'A * B.T (поэлементно):\n{A * B.transpose(0, 1)}')
    print(f'Сумма A: {A.sum()}\n')


def slicing():
    """Демонстрирует работу со срезами 3D-тензора."""
    C = torch.rand(5, 5, 5)
    print("Срезы тензора C:")
    print(f'Первая строка: {C[0, 0]}')
    print(f'Последний столбец: {C[-1, :, -1]}')
    print(f'Центр 2x2: {C[2, 2:4, 2:4]}')
    print(f'Четные индексы:\n{C[::2, ::2, ::2]}\n')


def reshaping():
    """Демонстрирует изменение формы тензора."""
    D = torch.arange(24)
    print(f'2x12 \n{D.reshape(2, 12)}')
    print(f'3x8 \n{D.reshape(3, 8)}')
    print(f'4x6 \n{D.reshape(4, 6)}')
    print(f'2x3x4 \n{D.reshape(2, 3, 4)}')
    print(f'2x2x2x3 \n{D.reshape(2, 2, 2, 3)}')


def main():
    try:
        create_tensors()
        matrix_operations()
        slicing()
        reshaping()
    except Exception as e:
        print(f"Ошибка при выполнении: {e}")


if __name__ == "__main__":
    main()
