import numpy as np


class Perceptron:
    """
    eta : float # Скорость обучения
    n_iter : int # Количество итераций/проходов/эпох
    random_state : int # Опорное значение генератора случайных чисел для инициализации весов
    """

    # Конструктор
    def __init__(self, eta=0.01, n_iter=50, random_state=1):
        self.eta = eta  # Скорость обучения
        self.n_iter = n_iter  # Количество итераций
        self.random_state = random_state  # Сид

    def fit(self, X, y):
        rgen = np.random.RandomState(
            self.random_state
        )  # random_state нужен для воспроизводимости
        self.w_ = rgen.normal(
            loc=0.0, scale=0.1, size=X.shape[1]
        )  # Инициализируем случайные веса
        self.b_ = np.float32(0.0)
        self.errors_ = []  # Пустой лист

        # Сам процесс поиска ошибок и обновления весов и сдвига
        for _ in range(self.n_iter):
            errors = 0
            for xi, target in zip(X, y):
                update = self.eta * (
                    target - self.predict(xi)
                )  # Вычисляем разницу между предсказанным и реальным значением
                self.w_ += (
                    update * xi
                )  # Домножаем на xi чтобы веса больших признаков сильнее изменялись
                self.b_ += update
                errors += int(update != 0.0)
            self.errors_.append(errors)
        return self

    def net_input(self, X):
        return (
            np.dot(X, self.w_) + self.b_
        )  # Взвешенная сумма признаков (w1x1 + w2x2+ w3x3 + ... + b)

    def predict(
        self, X
    ):  # В качестве функции активации используем функцию единичного скачка
        return np.where(self.net_input(X) >= 0.0, 1, 0)
        # Если результат net_input больше или равен 0.0, метод возвращает 1, если нет то 0


"""
    Я не знаю как правильно запустить  нейронку и не особо хочу выдумывать и подбирать значения вручную,
    так что оставлю просто алгоритм чтобы если что можно было к нему вернуться и на наглядном примере
    посмотреть как работает самый базовый перцептрон
"""
