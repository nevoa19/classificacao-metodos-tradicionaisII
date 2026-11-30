import json
import time
import numpy as np
from dados import SEMENTE, ler_cdc, ler_estudantes, dividir
from modelos import MODELOS, NOMES, criar_com_parametros
from metricas import calcular_metricas

NIVEIS = [0.05, 0.1, 0.2, 0.5]


def colunas_inteiras(X):
    inteiras = []
    for c in X.columns:
        if (X[c] % 1 == 0).all():
            inteiras.append(c)
    return inteiras


def com_ruido(X, desvios, nivel, gerador, inteiras, arredondar):
    novo = X.copy()
    for c in X.columns:
        novo[c] = X[c] + gerador.normal(0, nivel * desvios[c], len(X))
        if arredondar and c in inteiras:
            novo[c] = novo[c].round()
    return novo


def testar_base(tag, X, y, original):
    print(f"\n=== {original[tag]['titulo']}")
    Xtr, Xte, ytr, yte = dividir(X, y)
    desvios = Xtr.std()
    inteiras = colunas_inteiras(X)
    print(f"atributos inteiros: {len(inteiras)} de {len(X.columns)}")

    testar_modelos(tag, Xtr, ytr, Xte, yte, desvios, inteiras, False, original)
    testar_modelos(tag, Xtr, ytr, Xte, yte, desvios, inteiras, True, original)


def testar_modelos(tag, Xtr, ytr, Xte, yte, desvios, inteiras, arredondar, original):
    if arredondar:
        print("\nruido com os atributos inteiros arredondados")
    else:
        print("\nruido em todos os atributos")
    cabecalho = f"{'':20s} {'sem ruido':>9s}"
    for nivel in NIVEIS:
        cabecalho = cabecalho + f" {str(nivel) + ' dp':>9s}"
    print(cabecalho)

    for m in MODELOS:
        t0 = time.time()
        modelo = criar_com_parametros(m, original[tag]["modelos"][m]["parametros"], ytr)
        modelo.fit(Xtr, ytr)

        linha = f"{NOMES[m]:20s} {calcular_metricas(yte, modelo.predict(Xte))['f1']:9.3f}"
        gerador = np.random.default_rng(SEMENTE)
        i = 0
        while i < len(NIVEIS):
            Xr = com_ruido(Xte, desvios, NIVEIS[i], gerador, inteiras, arredondar)
            linha = linha + f" {calcular_metricas(yte, modelo.predict(Xr))['f1']:9.3f}"
            i += 1
        print(linha + f" | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    arq = open("resultados/resultados.json", encoding="utf-8")
    original = json.load(arq)
    arq.close()

    X, y = ler_estudantes()
    testar_base("estudantes", X, y, original)

    X, y = ler_cdc()
    testar_base("cdc", X, y, original)
