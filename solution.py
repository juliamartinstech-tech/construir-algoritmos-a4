import pandas as pd
import numpy as np


def calcular_regressao(arquivo):
    """
    Lê um arquivo CSV de imóveis e retorna os coeficientes
    [beta_0, beta_1, beta_2] da regressão linear múltipla.

    O modelo é:
    Preco = beta_0 + beta_1 * Area + beta_2 * Quartos
    """
    df = pd.read_csv(arquivo)

    # Monta a matriz X: coluna de 1s (intercepto), área e quartos.
    # A coluna id_imovel não é utilizada na modelagem.
    X = np.column_stack((
        np.ones(len(df)),
        df["area_util_m2"].to_numpy(),
        df["quantidade_quartos"].to_numpy()
    ))

    # Vetor com os preços de venda (variável dependente).
    y = df["preco_venda"].to_numpy()

    # Equação normal dos mínimos quadrados:
    # beta = (X.T @ X)^(-1) @ X.T @ y
    beta = np.linalg.inv(X.T @ X) @ X.T @ y

    return beta.tolist()
if __name__ == "__main__":
    resultado = calcular_regressao("imoveis_lar_perfeito.csv")
    print(resultado)
